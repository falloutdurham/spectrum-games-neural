"""Gymnasium environment for Jetpac (ZX Spectrum, Ultimate 1983).

Start sequence: any key -> GAME SELECTION menu -> 1 (1P) -> 3 (keyboard) -> 5 (start).
Controls (Ultimate alternating scheme): left=Z, right=X, thrust/up=Q, fire=A.
Jetpac needs simultaneous keys, so the action space includes fly+shoot combos.

Memory (found empirically): score = 3-byte packed BCD (big-endian) at
0x5CF4/0x5CF5/0x5CF6 (e.g. 00 00 25 -> displayed "000025"); lives at 0x5DF1.
The earlier "2-byte LE" reading was wrong -- BCD decoded as a plain int gave
garbage, which is why score never worked before.
"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import cv2
from typing import Optional, Tuple, Dict, Any
from dataclasses import dataclass

ROM_DEFAULT = "roms/Jetpac_1983_Ultimate_Play_The_Game_16K.z80"

# key ids in zx._keyboard.KEYS
K_LEFT, K_RIGHT, K_THRUST, K_FIRE = "Z", "X", "Q", "A"
# action -> set of held keys
ACTION_KEYS = {
    0: [],                       # noop
    1: [K_LEFT],                 # walk/fly left
    2: [K_RIGHT],                # walk/fly right
    3: [K_THRUST],               # thrust up
    4: [K_THRUST, K_LEFT],       # up-left
    5: [K_THRUST, K_RIGHT],      # up-right
    6: [K_FIRE],                 # fire
    7: [K_THRUST, K_FIRE],       # thrust + fire
    8: [K_LEFT, K_FIRE],         # left + fire
    9: [K_RIGHT, K_FIRE],        # right + fire
}

# Addresses from the Jetpac disassembly (github.com/mrcook/jetpac-disassembly),
# initial values verified against a live RAM trace.
#   score  = 3-byte packed BCD big-endian at 0x5CF4/5/6
#   0x5D04 = jetman state; bit1 = CARRYING an item (rocket part / fuel pod)
#   0x5D35 = fuel pods delivered (0..6)
#   0x5DD3 = rocket modules remaining to attach (4 initial -> decreases as attached)
#   0x5DF0 = current level (0 = level 1); increments on a successful LAUNCH
#   0x5DF1 = lives
MEM = {"score_b0": 0x5CF4, "score_b1": 0x5CF5, "score_b2": 0x5CF6,
       "jetman": 0x5D04, "fuel": 0x5D35, "modules": 0x5DD3, "level": 0x5DF0,
       "lives": 0x5DF1,
       # positions for proximity shaping (jetman + collectibles + rocket base)
       "jx": 0x5D01, "jy": 0x5D02, "rocket_x": 0x5D31, "rocket_y": 0x5D32}
# collectible object tables: [type, X, Y, colour, state, ...]; state 3 = collected
OBJ_MODULE = 0x5D38
OBJ_ITEM = 0x5D40


@dataclass
class JetpacConfig:
    frame_height: int = 84
    frame_width: int = 84
    frame_skip: int = 4
    # Reward shaped for the ACTUAL objective -- build & launch the rocket. Build
    # signals dominate; a tiny survival term + shooting credit keep it alive long
    # enough to build. A full build+launch is worth far more than hovering or
    # shooting, so the agent is pushed to collect parts and fuel, not farm aliens.
    survival_reward: float = 0.02
    death_penalty: float = -10.0
    pickup_bonus: float = 8.0        # rising edge of the carry bit = grabbed a part/pod
    carry_hold_reward: float = 0.02  # per-step while carrying, to bridge pickup->deliver
    # NOTE: the "fuel 18 / launch 250" rebalance (jp_build4) HURT fuel discovery
    # vs these proven values (jp_build2) -- reverted. Rocket assembly is solved
    # here; the full 6-pod fuel phase + launch is a harder long-horizon problem.
    fuel_bonus: float = 8.0          # per fuel pod delivered (0x5D35 +1)
    module_bonus: float = 15.0       # per rocket module attached (0x5DD3 -1)
    level_bonus: float = 100.0       # per level cleared (rocket launched!)
    shoot_score_scale: float = 0.003  # tiny credit for score gains (clear blocking aliens)
    max_score_jump: int = 20000      # reject absurd BCD deltas
    # potential-based proximity shaping: reward closing distance to the nearest
    # available collectible (or the rocket base while carrying). The dense
    # gradient that lets the agent DISCOVER the first pickup -- without it a
    # survival policy just avoids every sprite and never touches a part.
    proximity_scale: float = 0.03    # reward per pixel of distance closed
    proximity_clip: float = 1.5      # max |shaping| per step
    max_steps: int = 6000
    terminal_on_life_loss: bool = False  # use all lives: more time to build per episode
    random_start_frames: int = 20
    # fuel curriculum: start some episodes from captured "rocket-built" states so
    # the agent practises the hard fuel phase constantly instead of only after a
    # full assembly. None/0 = normal fresh starts only.
    curriculum_states: Optional[str] = None   # path to a pickled list of captured states
    curriculum_prob: float = 0.0              # P(start an episode from a captured state)
    curriculum_fuel_weight: float = 0.0       # backward curriculum: weight state sampling by
    #                                           (1 + w*fuel) so pre-launch states are seeded more
    #                                           often (needs tagged states: [{'state':..,'fuel':..}])


class JetpacEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 15}

    def __init__(self, rom_path: str = ROM_DEFAULT,
                 config: Optional[JetpacConfig] = None,
                 render_mode: Optional[str] = None):
        super().__init__()
        self.config = config or JetpacConfig()
        self.rom_path = rom_path
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(len(ACTION_KEYS))
        self.observation_space = spaces.Box(
            0, 255, (self.config.frame_height, self.config.frame_width, 1), np.uint8)
        self._emu = None
        self._KeyStroke = None
        self._KEYS = None
        self._held = set()
        self._step_count = 0
        self._last_score = 0
        self._last_lives = 0
        self._curriculum = None
        self._curr_w = None

    def _init_emu(self):
        import zx
        from zx._file import parse_file
        from zx._device import KeyStroke
        from zx._keyboard import KEYS
        self._KeyStroke, self._KEYS = KeyStroke, KEYS
        # IMPORTANT: reuse a single Spectrum instance -- creating a new one per
        # reset corrupts memory (returns 0xCC / lives 0). Re-install the ROM
        # snapshot into the same instance and re-navigate the menu each reset.
        if self._emu is None:
            self._emu = zx.Spectrum()
            self._snapshot = parse_file(self.rom_path)
        else:
            # release any keys still held from the previous episode, else they
            # block the menu navigation and the game fails to (re)start.
            for k in list(self._held):
                self._emu.devices.notify(self._KeyStroke(self._KEYS[k].ID, pressed=False))
        self._held = set()

        # fuel curriculum: start from a captured rocket-built state?
        if self._maybe_curriculum_start():
            return

        self._emu.install_snapshot(self._snapshot)
        for _ in range(250):
            self._emu.run(duration=0.02, fast_forward=True)
        # navigate menu: 1 player, keyboard, start
        for k in ["1", "3", "5"]:
            self._emu.generate_key_strokes(k)
            for _ in range(20):
                self._emu.run(duration=0.02, fast_forward=True)
        for _ in range(40):
            self._emu.run(duration=0.02, fast_forward=True)
        # no-op start jitter to decorrelate episodes
        rsf = self.config.random_start_frames
        if rsf > 0:
            rng = getattr(self, "np_random", None)
            n = int(rng.integers(0, rsf)) if rng is not None else np.random.randint(0, rsf)
            for _ in range(n):
                self._emu.run(duration=0.02, fast_forward=True)

    def _maybe_curriculum_start(self):
        """With prob curriculum_prob, restore a random captured fuel-phase state
        (skipping the fresh boot + menu nav). Returns True if it did."""
        cfg = self.config
        if not cfg.curriculum_states or cfg.curriculum_prob <= 0:
            return False
        if self._curriculum is None:
            import pickle
            with open(cfg.curriculum_states, "rb") as f:
                data = pickle.load(f) or []
            # accept raw states, or tagged dicts {'state':..,'fuel':..} (RZX demo library)
            tagged = bool(data) and isinstance(data[0], dict) and "state" in data[0]
            self._curriculum = [d["state"] for d in data] if tagged else data
            if tagged and cfg.curriculum_fuel_weight > 0:
                w = np.array([1.0 + cfg.curriculum_fuel_weight * float(d.get("fuel", 0)) for d in data])
                self._curr_w = w / w.sum()
        if not self._curriculum:
            return False
        rng = getattr(self, "np_random", None)
        roll = (rng.random() if rng is not None else np.random.random())
        if roll >= cfg.curriculum_prob:
            return False
        if self._curr_w is not None:                       # backward curriculum: favour high fuel
            r = rng if rng is not None else np.random
            idx = int(r.choice(len(self._curriculum), p=self._curr_w))
        else:
            idx = int(rng.integers(0, len(self._curriculum))) if rng is not None \
                else np.random.randint(0, len(self._curriculum))
        self.restore_state(self._curriculum[idx])
        # brief no-op jitter so identical states don't produce identical episodes
        n = (int(rng.integers(0, 8)) if rng is not None else np.random.randint(0, 8))
        for _ in range(n):
            self._emu.run(duration=0.02, fast_forward=True)
        return True

    # Full Z80 state we snapshot for the fuel curriculum (wz/memptr omitted --
    # not exposed and irrelevant to gameplay). RAM is grabbed separately.
    _STATE_REGS = ("af", "bc", "de", "hl", "ix", "iy", "pc", "sp", "ir",
                   "alt_af", "alt_bc", "alt_de", "alt_hl", "iff1", "iff2",
                   "int_mode", "iregp_kind", "ticks_since_int", "border_colour")

    def capture_state(self):
        """Snapshot the live machine (registers + 0x4000-0xFFFF RAM). The built-in
        to_snapshot/install_snapshot round-trip is broken here (memory-length
        assert), so we roll our own."""
        st = {r: getattr(self._emu, r) for r in self._STATE_REGS}
        st["ram"] = bytes(self._emu.read(0x4000, 0xC000))
        return st

    def restore_state(self, st):
        """Restore a captured state into the current emulator. RAM is written in
        two chunks because 0xC000+ needs an explicit ram_page."""
        for r in self._STATE_REGS:
            setattr(self._emu, r, st[r])
        self._emu.write(0x4000, st["ram"][:0x8000])                 # 0x4000-0xBFFF
        self._emu.write(0xC000, st["ram"][0x8000:], ram_page=0)     # 0xC000-0xFFFF

    def _read8(self, a):
        return self._emu.read8(a)

    @staticmethod
    def _bcd(b):
        hi, lo = b >> 4, b & 0xF
        if hi > 9 or lo > 9:
            return None                 # not valid BCD (e.g. 0xCC uninitialised)
        return hi * 10 + lo

    def _score(self):
        d0 = self._bcd(self._read8(MEM["score_b0"]))
        d1 = self._bcd(self._read8(MEM["score_b1"]))
        d2 = self._bcd(self._read8(MEM["score_b2"]))
        if d0 is None or d1 is None or d2 is None:
            return self._last_score     # garbage frame -> keep last good score
        return d0 * 10000 + d1 * 100 + d2

    def _lives(self):
        v = self._read8(MEM["lives"])
        return v if 0 <= v <= 9 else self._last_lives

    def _build_state(self):
        """(carrying bit, fuel pods, modules-remaining, level)."""
        carry = (self._read8(MEM["jetman"]) >> 1) & 1
        fuel = self._read8(MEM["fuel"])
        modules = self._read8(MEM["modules"])
        level = self._read8(MEM["level"])
        return carry, fuel, modules, level

    def _shaping_target(self, carry):
        """Return (distance_to_target, target_id) for proximity shaping, or
        (None, None) if there's nothing to home in on. While carrying, the
        target is the rocket base (deliver); otherwise the nearest available
        collectible (module/item object with a non-zero type not yet collected)."""
        jx, jy = self._read8(MEM["jx"]), self._read8(MEM["jy"])
        if carry:
            tx, ty = self._read8(MEM["rocket_x"]), self._read8(MEM["rocket_y"])
            return abs(jx - tx) + abs(jy - ty), "rocket"
        best = None
        for base, tid in ((OBJ_MODULE, "mod"), (OBJ_ITEM, "item")):
            typ, state = self._read8(base), self._read8(base + 4)
            if typ != 0 and state != 3:               # exists and not yet collected
                tx, ty = self._read8(base + 1), self._read8(base + 2)
                d = abs(jx - tx) + abs(jy - ty)
                if best is None or d < best[0]:
                    best = (d, tid)
        return best if best is not None else (None, None)

    def _frame(self):
        self._emu.render_screen()
        raw = np.frombuffer(bytes(self._emu.get_frame_pixels()), np.uint8).reshape(280, 352, 4)
        gray = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_RGB2GRAY)
        r = cv2.resize(gray, (self.config.frame_width, self.config.frame_height),
                       interpolation=cv2.INTER_AREA)
        return r[:, :, None]

    def _set_keys(self, keys):
        desired = {k for k in keys}
        for k in self._held - desired:
            self._emu.devices.notify(self._KeyStroke(self._KEYS[k].ID, pressed=False))
        for k in desired - self._held:
            self._emu.devices.notify(self._KeyStroke(self._KEYS[k].ID, pressed=True))
        self._held = desired

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self._init_emu()
        self._step_count = 0
        self._last_score = 0            # so an invalid-BCD first read falls back to 0, not a stale score
        self._last_lives = self._lives()
        self._last_score = self._score()
        self._last_carry, self._last_fuel, self._last_modules, self._last_level = self._build_state()
        self._last_dist, self._last_tid = self._shaping_target(self._last_carry)
        return self._frame(), {"score": self._last_score, "lives": self._last_lives,
                               "fuel": self._last_fuel, "modules": self._last_modules,
                               "level": self._last_level}

    def step(self, action):
        assert self.action_space.contains(action)
        self._set_keys(ACTION_KEYS[action])
        self._emu.run(duration=0.02 * self.config.frame_skip, fast_forward=True)
        self._step_count += 1

        score = self._score()
        lives = self._lives()
        carry, fuel, modules, level = self._build_state()
        c = self.config

        reward = c.survival_reward
        # --- build the rocket (the real objective) ---
        if carry and not self._last_carry:          # grabbed a part / fuel pod
            reward += c.pickup_bonus
        if carry:
            reward += c.carry_hold_reward            # keep holding -> go deliver
        dfuel = fuel - self._last_fuel
        if 0 < dfuel <= 6:                           # delivered fuel pod(s)
            reward += c.fuel_bonus * dfuel
        dmod = self._last_modules - modules          # module attached => count drops
        if 0 < dmod <= 4:
            reward += c.module_bonus * dmod
        dlevel = level - self._last_level
        if 0 < dlevel <= 10:                         # launched -> next level!
            reward += c.level_bonus * dlevel
        # --- proximity shaping: dense pull toward the part (or rocket) ---
        dist, tid = self._shaping_target(carry)
        if dist is not None and tid == self._last_tid and self._last_dist is not None:
            shp = c.proximity_scale * (self._last_dist - dist)
            reward += max(-c.proximity_clip, min(c.proximity_clip, shp))
        self._last_dist, self._last_tid = dist, tid
        # --- small credit for clearing aliens (shooting scores points) ---
        ds = score - self._last_score
        if 0 < ds <= c.max_score_jump:
            reward += c.shoot_score_scale * ds

        crashed = lives < self._last_lives
        if crashed:
            reward += c.death_penalty
        terminated = bool((c.terminal_on_life_loss and crashed) or lives <= 0)
        truncated = self._step_count >= c.max_steps

        self._last_score, self._last_lives = score, lives
        self._last_carry, self._last_fuel = carry, fuel
        self._last_modules, self._last_level = modules, level
        info = {"score": score, "lives": lives, "fuel": fuel, "modules": modules,
                "level": level, "carry": carry, "step": self._step_count}
        return self._frame(), reward, terminated, truncated, info

    def render(self):
        if self._emu is None:
            return None
        self._emu.render_screen()
        raw = np.frombuffer(bytes(self._emu.get_frame_pixels()), np.uint8).reshape(280, 352, 4)
        return raw[:, :, :3]

    def close(self):
        self._emu = None


def make_jetpac_env(rom_path: str = ROM_DEFAULT, render_mode: Optional[str] = None,
                    config: Optional[JetpacConfig] = None) -> gym.Env:
    return JetpacEnv(rom_path=rom_path, render_mode=render_mode, config=config)
