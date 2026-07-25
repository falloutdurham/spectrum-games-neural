"""Run a trained world-model agent on a ZX Spectrum game and save a clip.

    python play.py --game jetpac    --out jetpac.mp4  --audio
    python play.py --game deathchase --out ride.mp4   --audio --minutes 1

Loads a DreamerV3 checkpoint, drives the real ZX Spectrum emulator (via the
`zx` package), plays greedily, and writes a GIF or an MP4 (optionally with the
Spectrum's beeper audio). No training data required -- inference only.

You must supply the game ROMs yourself (see roms/README.md); they are not
distributed here.
"""
import sys, os, pathlib, argparse, wave
import numpy as np
import torch, cv2, gym
import ruamel.yaml as yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tools
from dreamer import Dreamer

OUT_HZ = 44100
SPF = OUT_HZ // 50            # 882 audio samples per emulator frame (50 Hz)

GAMES = {
    "deathchase": dict(actions=5, rom="roms/deathchase.z80",
                       ckpt="checkpoints/deathchase_dreamer.pt", cfg="deathchase"),
    "jetpac":     dict(actions=10, rom="roms/Jetpac_1983_Ultimate_Play_The_Game_16K.z80",
                       ckpt="checkpoints/jetpac_stitch.pt", cfg="jetpac"),
}


def load_config(game_cfg, device):
    y = yaml.YAML(typ="safe", pure=True)
    cfgs = y.load((pathlib.Path(__file__).parent / "configs.yaml").read_text())
    merged = {}
    def rec(base, upd):
        for k, v in upd.items():
            if isinstance(v, dict) and k in base:
                rec(base[k], v)
            else:
                base[k] = v
    for name in ["defaults", game_cfg]:
        rec(merged, cfgs[name])
    p = argparse.ArgumentParser()
    for k, v in sorted(merged.items()):
        p.add_argument(f"--{k}", type=tools.args_type(v), default=tools.args_type(v)(v))
    cfg = p.parse_args([]); cfg.device = device
    return cfg


def to_img(frame_2d_or_3d, size=(64, 64)):
    x = frame_2d_or_3d[:, :, 0] if frame_2d_or_3d.ndim == 3 else frame_2d_or_3d
    return cv2.resize(x, size, interpolation=cv2.INTER_AREA)[:, :, None].astype(np.uint8)


def gen_samples(pulses):
    """Render one beeper sound frame to SPF samples (zx._sound math)."""
    levels = np.asarray(pulses.levels, dtype=np.float64)
    ticks = np.asarray(pulses.ticks, dtype=np.float64)
    N = 10
    idx = (ticks * (OUT_HZ * N / pulses.rate) + 0.5).astype(np.int64)
    counts = np.diff(idx)
    if counts.sum() <= 0:
        return np.full(SPF, levels[-1], dtype=np.float32)
    s = np.repeat(levels[:-1], counts)
    pad = (-len(s)) % N
    if pad:
        s = np.append(s, np.repeat(s[-1:], pad))
    s = s.reshape(-1, N).mean(axis=1).astype(np.float32)
    if len(s) < SPF:
        s = np.append(s, np.full(SPF - len(s), s[-1] if len(s) else 0, np.float32))
    return s[:SPF]


def build_agent(game, ckpt, device):
    import tempfile
    cfg = load_config(game["cfg"], device)
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="sgn_"))
    cfg.logdir = str(tmp); cfg.num_actions = game["actions"]
    logger = tools.Logger(tmp, 0)          # throwaway; keeps the user's cwd clean
    obs_space = gym.spaces.Dict({"image": gym.spaces.Box(0, 255, (64, 64, 1), np.uint8)})
    act_space = gym.spaces.Discrete(game["actions"]); act_space.discrete = True

    def dummy_dataset():                       # never consumed at inference
        while True:
            yield None
    agent = Dreamer(obs_space, act_space, cfg, logger, dummy_dataset()).to(device)
    sd = torch.load(ckpt, map_location=device)["agent_state_dict"]
    agent.load_state_dict(sd)
    agent.eval(); agent._should_pretrain._once = False
    return agent


def make_driver(game_name, rom, seed):
    """Return (env, emu, set_keys, obs_frame, read_state, frame_skip)."""
    if game_name == "deathchase":
        from deathchase_env import make_deathchase_env, DeathchaseConfig
        env = make_deathchase_env(rom, frame_stack=1, render_mode="rgb_array",
                                  config=DeathchaseConfig(reward_forward_motion=True,
                                                          terminal_on_life_loss=False))
        obs, _ = env.reset(seed=seed)
        emu = env._emulator
        set_keys = lambda a: env._set_held_keys(env._action_to_keys[a])
        obs_frame = lambda: to_img(env._get_frame())
        def read_state():
            st = env._get_game_state(); return dict(score=st["score"], lives=st["lives"])
    else:
        from jetpac_env import JetpacEnv, JetpacConfig, ACTION_KEYS, MEM
        env = JetpacEnv(rom_path=rom, config=JetpacConfig(), render_mode="rgb_array")
        obs, _ = env.reset(seed=seed)
        emu = env._emu
        set_keys = lambda a: env._set_keys(ACTION_KEYS[a])
        obs_frame = lambda: to_img(env._frame())
        def read_state():
            return dict(score=env._score(), lives=env._lives(),
                        fuel=env._read8(MEM["fuel"]), level=env._read8(MEM["level"]),
                        modules_attached=4 - env._read8(MEM["modules"]))
    return env, obs, emu, set_keys, obs_frame, read_state, env.config.frame_skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", choices=list(GAMES), required=True)
    ap.add_argument("--checkpoint", default=None, help="default: checkpoints/<game>...")
    ap.add_argument("--rom", default=None, help="default: roms/<game rom> (you supply it)")
    ap.add_argument("--out", default=None, help="output .mp4 or .gif")
    ap.add_argument("--minutes", type=float, default=None, help="cap by time")
    ap.add_argument("--max-steps", type=int, default=1500, help="cap by agent steps (if no --minutes)")
    ap.add_argument("--audio", action="store_true", help="capture the beeper (mp4 only)")
    ap.add_argument("--scale", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    A = ap.parse_args()
    game = GAMES[A.game]
    dev = A.device if torch.cuda.is_available() else "cpu"
    ckpt = A.checkpoint or game["ckpt"]
    rom = A.rom or game["rom"]
    out = A.out or f"{A.game}.mp4"
    if not pathlib.Path(rom).exists():
        sys.exit(f"ROM not found: {rom}\nYou must supply the game ROM yourself -- see roms/README.md")

    agent = build_agent(game, ckpt, dev)
    env, obs, emu, set_keys, obs_frame, read_state, fs = make_driver(A.game, rom, A.seed)

    want_audio = A.audio and out.endswith(".mp4")
    audio_frames, cur = [], []
    if want_audio:
        from zx._device import NewSoundFrame, OutputFrame
        orig = emu.devices.notify
        def notify(event, **kw):
            if isinstance(event, NewSoundFrame):
                cur.append(gen_samples(event.pulses))
            elif isinstance(event, OutputFrame):
                audio_frames.append(np.mean(cur, axis=0).astype(np.float32) if cur
                                    else np.zeros(SPF, np.float32))
                cur.clear()
            return orig(event, **kw)
        emu.devices.notify = notify

    is_mp4 = out.endswith(".mp4")
    max_steps = int(A.minutes * 60 * 50 / fs) if A.minutes else A.max_steps
    img = obs if isinstance(obs, np.ndarray) and obs.shape[:2] == (64, 64) else to_img(
        obs["image"] if isinstance(obs, dict) else obs)
    state = None; first = True; frames = []
    if want_audio:
        audio_frames.clear()
    print(f"playing {A.game} ({max_steps} steps){' + audio' if want_audio else ''}...", flush=True)

    for t in range(max_steps):
        ob = {"image": np.stack([img]), "is_first": np.stack([np.array(first)]),
              "is_terminal": np.stack([np.array(False)])}
        with torch.no_grad():
            out_a, state = agent(ob, np.array([first]), state, training=False)
        a = int(np.asarray(out_a["action"][0].detach().cpu()).argmax())
        set_keys(a)
        for _ in range(fs):
            emu.run(duration=0.02, fast_forward=True)
            if is_mp4:                                   # 50 fps
                frames.append(env.render())
        if not is_mp4 and t % 2 == 0:                    # gif: ~25 fps
            frames.append(env.render())
        img = obs_frame(); first = False
        st = read_state()
        if st["lives"] <= 0:
            break
    stat = " ".join(f"{k}={v}" for k, v in st.items())
    print(f"done: {t+1} steps, {stat}", flush=True)

    if not frames:
        sys.exit("no frames captured")
    if not is_mp4:
        import imageio
        imageio.mimsave(out, [cv2.cvtColor(cv2.resize(f, None, fx=A.scale, fy=A.scale,
                        interpolation=cv2.INTER_NEAREST), cv2.COLOR_BGR2RGB) if False else
                        cv2.resize(f, None, fx=A.scale, fy=A.scale, interpolation=cv2.INTER_NEAREST)
                        for f in frames], fps=25)
        print(f"saved {out} ({len(frames)} frames)", flush=True)
        return

    h, w = frames[0].shape[:2]; W, Hh = w * A.scale, h * A.scale
    tmp_v = out.replace(".mp4", "_v.mp4")
    vw = cv2.VideoWriter(tmp_v, cv2.VideoWriter_fourcc(*"mp4v"), 50.0, (W, Hh))
    for f in frames:
        vw.write(cv2.cvtColor(cv2.resize(f, (W, Hh), interpolation=cv2.INTER_NEAREST),
                              cv2.COLOR_RGB2BGR))
    vw.release()

    if want_audio and audio_frames:
        audio = np.concatenate(audio_frames[:len(frames)])
        audio = audio - audio.mean()
        peak = np.max(np.abs(audio)) or 1.0
        pcm16 = (np.clip(audio / peak * 0.8, -1, 1) * 32767).astype(np.int16)
        tmp_a = out.replace(".mp4", "_a.wav")
        with wave.open(tmp_a, "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(OUT_HZ)
            wf.writeframes(pcm16.tobytes())
        import imageio_ffmpeg, subprocess
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run([ff, "-y", "-i", tmp_v, "-i", tmp_a, "-c:v", "libx264", "-crf", "20",
                        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
                        "-movflags", "+faststart", "-shortest", out], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        pathlib.Path(tmp_v).unlink(missing_ok=True); pathlib.Path(tmp_a).unlink(missing_ok=True)
    else:
        import imageio_ffmpeg, subprocess
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run([ff, "-y", "-i", tmp_v, "-c:v", "libx264", "-crf", "20",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        pathlib.Path(tmp_v).unlink(missing_ok=True)
    print(f"saved {out} ({len(frames)} frames, 50fps{', with audio' if want_audio and audio_frames else ''})",
          flush=True)


if __name__ == "__main__":
    main()
