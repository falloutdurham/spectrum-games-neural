"""
Gymnasium Environment for 3D Deathchase (ZX Spectrum)

This wraps the `zx` Python emulator to provide a standard Gymnasium interface
for the classic 1983 game 3D Deathchase by Mervyn Estcourt.

Usage:
    env = DeathchaseEnv(rom_path="deathchase.z80")
    obs, info = env.reset()
    
    for _ in range(1000):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated:
            obs, info = env.reset()

Requirements:
    pip install zx gymnasium numpy opencv-python

Getting the game:
    3D Deathchase is widely available from World of Spectrum and similar
    preservation sites. Look for .z80 or .sna snapshot files.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import cv2
from typing import Optional, Tuple, Dict, Any
from dataclasses import dataclass


@dataclass
class DeathchaseConfig:
    """Configuration for the Deathchase environment."""
    
    # Display settings
    frame_height: int = 84
    frame_width: int = 84
    frame_skip: int = 4  # Number of frames to skip per step
    
    # Reward settings
    kill_reward: float = 100.0
    wave_clear_reward: float = 500.0
    survival_reward: float = 1.0
    crash_penalty: float = -100.0
    # Anti-stall shaping: reward forward motion, punish a parked bike. The old
    # flat survival bonus let the agent "park and fire" forever for free reward;
    # with these, standing still (moving flag == 0) is net-negative.
    reward_forward_motion: bool = False   # opt-in; keeps old behaviour by default
    move_bonus: float = 0.2               # per step while the bike is moving
    stall_penalty: float = 2.0            # per step while the bike is parked
    
    # Episode settings
    max_steps: int = 10000  # ~3 minutes at 60fps with frame_skip=4
    # Treat each lost life as an episode end (dense death signal, short
    # sequences). If False, only a full game-over (lives==0) terminates.
    terminal_on_life_loss: bool = True
    
    # Emulator settings
    render_scale: int = 2  # Scale for human rendering
    # Random no-op frames after game start, to decorrelate episodes (the
    # emulator is otherwise deterministic across resets, giving identical runs).
    random_start_frames: int = 20


# Memory addresses for 3D Deathchase
# Source: Ritchie Swann's disassembly at https://ritchie333.github.io/deathchase/
# Specifically: https://ritchie333.github.io/deathchase/asm/26035.html
#
# CONFIRMED FROM DISASSEMBLY:
#   Score buffer: 0x6BCD (27597) - 6 ASCII digits ("0" = 0x30)
#   Lives display: 0x6987 (27015) - ASCII digit ("3" = 0x33)
#   Game status buffer: 0x5DC0 (24000) - 48 bytes of game state
#
MEMORY_ADDRESSES = {
    # Score - 6 ASCII digit characters at 0x6BCD-0x6BD2
    'score_digit_0': 0x6BCD,  # 27597 - Hundred thousands (leftmost)
    'score_digit_1': 0x6BCE,  # 27598
    'score_digit_2': 0x6BCF,  # 27599
    'score_digit_3': 0x6BD0,  # 27600
    'score_digit_4': 0x6BD1,  # 27601
    'score_digit_5': 0x6BD2,  # 27602 - Ones (rightmost)
    
    # Lives - ASCII character for display
    'lives': 0x6987,          # 27015 - ASCII "3" = 0x33 for 3 lives
    
    # Game status buffer at 0x5DC0 (48 bytes)
    'status_buffer': 0x5DC0,  # 24000 - Start of status flags
    'enemy_bike_1_pos': 0x5DC6,  # 24006
    'enemy_bike_2_pos': 0x5DC7,  # 24007
    'sector': 0x5DD1,         # 24017 - Current sector/wave (1-8)
    'day_night': 0x5DD3,      # 24019 - 0x55 = day, other = night
    'enemies_remaining': 0x5DC8,  # Both bikes running flag
    'player_speed': 0x5DEC,   # 24044 - Current speed
    'bike_moving': 0x5DE8,    # 24040 - Movement flag
    
    # Infinite lives POKE target (may be different from display)
    'lives_counter': 0x675F,  # 26463 - POKE 26463,0 for infinite lives
}

# Keyboard mappings for ZX Spectrum.
# VERIFIED against roms/deathchase.z80: Left=1, Right=0, Accelerate=9,
# Fire/Brake = a bottom-row key (SPACE). The old O/P/Q/SPACE mapping did
# nothing in-game, which is why early data was a frozen menu.
KEY_MAPPINGS = {
    'left': '1',
    'right': '0',
    'accelerate': '9',
    'fire': 'SPACE',
}

# Menu key that selects keyboard controls AND starts the game.
START_KEY = '1'


class DeathchaseEnv(gym.Env):
    """
    Gymnasium environment for 3D Deathchase on ZX Spectrum.
    
    Action Space:
        Discrete(5):
        0 - No-op
        1 - Left
        2 - Right
        3 - Accelerate
        4 - Fire
        
    Observation Space:
        Box(0, 255, (84, 84, 1), uint8) - Grayscale game frame
        
    Rewards:
        +100 for killing an enemy bike
        +500 for clearing a wave
        +1 for each survival step
        -100 and episode end for crashing
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 15}
    
    def __init__(
        self,
        rom_path: str,
        config: Optional[DeathchaseConfig] = None,
        render_mode: Optional[str] = None,
    ):
        """
        Initialize the Deathchase environment.
        
        Args:
            rom_path: Path to .z80 or .sna snapshot file
            config: Environment configuration
            render_mode: "human" for display, "rgb_array" for pixel data
        """
        super().__init__()
        
        self.config = config or DeathchaseConfig()
        self.rom_path = rom_path
        self.render_mode = render_mode
        
        # Define action and observation spaces
        self.action_space = spaces.Discrete(5)
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(self.config.frame_height, self.config.frame_width, 1),
            dtype=np.uint8
        )
        
        # State tracking
        self._emulator = None
        self._step_count = 0
        self._last_score = 0
        self._last_lives = 3
        self._last_enemies = 2

        # zx key event helpers (populated in _init_emulator)
        self._KeyStroke = None
        self._KEYS = None
        self._held_keys = set()  # currently pressed-down zx key ids
        
        # Action mapping
        self._action_to_keys = {
            0: [],                    # No-op
            1: ['left'],              # Left
            2: ['right'],             # Right
            3: ['accelerate'],        # Accelerate
            4: ['fire'],              # Fire
        }
        
    def _init_emulator(self):
        """Initialize the ZX Spectrum emulator and start a fresh game."""
        try:
            import zx
            from zx._file import parse_file
            from zx._device import KeyStroke
            from zx._keyboard import KEYS
        except ImportError:
            raise ImportError(
                "ZX Spectrum emulator not found. Install with: pip install zx"
            )

        self._KeyStroke = KeyStroke
        self._KEYS = KEYS
        self._held_keys = set()

        # Create emulator instance
        self._emulator = zx.Spectrum()

        # Load and install the game snapshot
        snapshot = parse_file(self.rom_path)
        self._emulator.install_snapshot(snapshot)

        # Run a few frames to let the game reach the control-select menu.
        for _ in range(100):
            self._emulator.run(duration=0.02, fast_forward=True)

        # Select keyboard controls, which also starts the game.
        self._emulator.generate_key_strokes(START_KEY)
        for _ in range(30):
            self._emulator.run(duration=0.02, fast_forward=True)

        # No-op start: advance a random number of idle frames so each episode
        # begins at a different game phase (enemy/tree layout), decorrelating
        # otherwise-identical deterministic resets.
        rsf = self.config.random_start_frames
        if rsf > 0:
            rng = getattr(self, 'np_random', None)
            n = int(rng.integers(0, rsf)) if rng is not None else np.random.randint(0, rsf)
            for _ in range(n):
                self._emulator.run(duration=0.02, fast_forward=True)
            
    def _get_frame(self) -> np.ndarray:
        """Get the current frame from the emulator."""
        # Render and get raw frame (280x352 RGBA format)
        self._emulator.render_screen()
        pixels = self._emulator.get_frame_pixels()

        # Convert to numpy array (280x352x4 RGBA)
        raw_frame = np.frombuffer(bytes(pixels), dtype=np.uint8).reshape(280, 352, 4)

        # Extract RGB (drop alpha channel)
        rgb_frame = raw_frame[:, :, :3]

        # Convert to grayscale
        gray = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)

        # Resize to target dimensions
        resized = cv2.resize(
            gray,
            (self.config.frame_width, self.config.frame_height),
            interpolation=cv2.INTER_AREA
        )

        # Add channel dimension
        return resized[:, :, np.newaxis]
    
    def _read_memory(self, address: int) -> int:
        """Read a byte from emulator memory."""
        return self._emulator.read8(address)
    
    def _get_game_state(self) -> Dict[str, Any]:
        """Extract game state from memory.
        
        Addresses confirmed from Ritchie Swann's disassembly:
        - Score: 6 ASCII digits at 0x6BCD-0x6BD2
        - Lives: ASCII digit at 0x6987
        - Sector: 0x5DD1
        - Day/Night: 0x5DD3 (0x55 = day)
        """
        try:
            # Read score - 6 ASCII digits (0x30="0" to 0x39="9")
            score = 0
            for i in range(6):
                digit_addr = MEMORY_ADDRESSES['score_digit_0'] + i
                ascii_val = self._read_memory(digit_addr)
                digit = ascii_val - 0x30  # Convert ASCII to number
                if 0 <= digit <= 9:
                    score = score * 10 + digit
            
            # Read lives - ASCII character
            lives_ascii = self._read_memory(MEMORY_ADDRESSES['lives'])
            lives = lives_ascii - 0x30  # Convert ASCII "3" (0x33) to 3
            if lives < 0 or lives > 9:
                lives = 3  # Fallback
            
            # Read sector/wave (1-8)
            sector = self._read_memory(MEMORY_ADDRESSES['sector'])
            
            # Day/night flag (0x55 = day)
            day_night_val = self._read_memory(MEMORY_ADDRESSES['day_night'])
            is_day = (day_night_val == 0x55)
            
            # Speed
            speed = self._read_memory(MEMORY_ADDRESSES['player_speed'])

            # Movement flag (0x5DE8): 1 while the bike is riding, 0 when parked
            # (e.g. between waves). Key signal for anti-stall reward shaping.
            moving = self._read_memory(MEMORY_ADDRESSES['bike_moving'])

            # Enemy positions
            enemy1_pos = self._read_memory(MEMORY_ADDRESSES['enemy_bike_1_pos'])
            enemy2_pos = self._read_memory(MEMORY_ADDRESSES['enemy_bike_2_pos'])

            return {
                'score': score,
                'lives': lives,
                'wave': sector,
                'day_night': 'day' if is_day else 'night',
                'speed': speed,
                'moving': moving,
                'enemy1_pos': enemy1_pos,
                'enemy2_pos': enemy2_pos,
                'enemies_remaining': 2,  # TODO: track kills
            }
        except Exception:
            # Fallback if memory reading fails
            return {
                'score': 0,
                'lives': 3,
                'wave': 1,
                'day_night': 'day',
                'speed': 0,
                'moving': 1,
                'enemy1_pos': 0,
                'enemy2_pos': 32,
                'enemies_remaining': 2,
            }
    
    def _set_held_keys(self, keys: list):
        """Hold exactly the given action keys down; release everything else.

        Deathchase needs keys held (not tapped) for sustained motion, so we
        track pressed keys across steps and only toggle the delta.
        """
        desired = {KEY_MAPPINGS[k] for k in keys if k in KEY_MAPPINGS}

        # Release keys no longer wanted.
        for key_id in self._held_keys - desired:
            self._emulator.devices.notify(
                self._KeyStroke(self._KEYS[key_id].ID, pressed=False)
            )
        # Press newly wanted keys.
        for key_id in desired - self._held_keys:
            self._emulator.devices.notify(
                self._KeyStroke(self._KEYS[key_id].ID, pressed=True)
            )
        self._held_keys = desired
                
    def _calculate_reward(self, prev_state: Dict, curr_state: Dict) -> Tuple[float, bool]:
        """
        Calculate reward and check for termination.
        
        Reward structure:
        - +1 per timestep (survival)
        - +100 for killing enemy bike (score jump of ~1000)
        - +500 for completing wave (sector increases)
        - -100 for crashing (lives decrease)
        
        Returns:
            reward: The reward for this step
            terminated: Whether the episode has ended
        """
        terminated = False

        # Score is a continuous distance/survival counter (+1 every ~2 steps),
        # and jumps more on a kill. Use the delta directly as a dense reward.
        # Guard against spurious decreases (e.g. transient mid-render reads).
        score_diff = curr_state['score'] - prev_state['score']
        reward = float(score_diff) if 0 <= score_diff < 100000 else 0.0

        if self.config.reward_forward_motion:
            # Pay for riding, not merely existing: a parked bike (moving flag
            # == 0) is net-negative, so "park and fire forever" stops being a
            # winning policy.
            if curr_state.get('moving', 1) != 0:
                reward += self.config.move_bonus
            else:
                reward -= self.config.stall_penalty
        else:
            # Legacy: small constant so pure survival is slightly positive.
            reward += self.config.survival_reward

        # Wave/sector clear bonus (sector increments, or wraps 8 -> 1).
        if curr_state['wave'] > prev_state['wave'] or (
            curr_state['wave'] == 1 and prev_state['wave'] == 8
        ):
            reward += self.config.wave_clear_reward

        # Crash: the lives digit dropped (also fires as the HUD digit blanks
        # during the explosion, which is exactly the death moment we want).
        crashed = curr_state['lives'] < prev_state['lives']
        if crashed:
            reward += self.config.crash_penalty

        # Terminate on life loss (default) or only at full game-over.
        if (self.config.terminal_on_life_loss and crashed) or curr_state['lives'] <= 0:
            terminated = True

        return reward, terminated
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset the environment to initial state.
        
        Args:
            seed: Random seed for reproducibility
            options: Additional options (unused)
            
        Returns:
            observation: Initial game frame
            info: Additional information
        """
        super().reset(seed=seed)
        
        # Reinitialize emulator with fresh game state
        self._init_emulator()
        
        # Reset tracking variables
        self._step_count = 0
        game_state = self._get_game_state()
        self._last_score = game_state['score']
        self._last_lives = game_state['lives']
        self._last_enemies = game_state['enemies_remaining']
        
        # Get initial observation
        observation = self._get_frame()
        
        info = {
            'score': game_state['score'],
            'lives': game_state['lives'],
            'wave': game_state['wave'],
        }
        
        return observation, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one step in the environment.
        
        Args:
            action: The action to take (0-4)
            
        Returns:
            observation: New game frame
            reward: Reward for this step
            terminated: True if episode ended (crash, game over)
            truncated: True if max steps reached
            info: Additional information
        """
        assert self.action_space.contains(action), f"Invalid action: {action}"
        
        # Get state before action
        prev_state = self._get_game_state()
        
        # Convert action to keys and hold them down for this step.
        keys = self._action_to_keys[action]
        self._set_held_keys(keys)

        # Execute action for frame_skip frames (each frame ~0.02s at 50 fps).
        frame_duration = 0.02 * self.config.frame_skip
        self._emulator.run(duration=frame_duration, fast_forward=True)
            
        self._step_count += 1
        
        # Get state after action
        curr_state = self._get_game_state()
        
        # Calculate reward and termination
        reward, terminated = self._calculate_reward(prev_state, curr_state)
        
        # Check for truncation
        truncated = self._step_count >= self.config.max_steps
        
        # Get observation
        observation = self._get_frame()
        
        # Build info dict
        info = {
            'score': curr_state['score'],
            'lives': curr_state['lives'],
            'wave': curr_state['wave'],
            'enemies_remaining': curr_state['enemies_remaining'],
            'step_count': self._step_count,
        }
        
        return observation, reward, terminated, truncated, info
    
    def render(self) -> Optional[np.ndarray]:
        """
        Render the current frame.

        Returns:
            RGB array if render_mode is "rgb_array", None otherwise
        """
        if self._emulator is None:
            return None

        # Get raw frame (280x352 RGBA)
        self._emulator.render_screen()
        pixels = self._emulator.get_frame_pixels()
        raw_frame = np.frombuffer(bytes(pixels), dtype=np.uint8).reshape(280, 352, 4)
        rgb_frame = raw_frame[:, :, :3]

        if self.render_mode == "rgb_array":
            return rgb_frame
        elif self.render_mode == "human":
            # Display using OpenCV
            scaled = cv2.resize(
                rgb_frame,
                None,
                fx=self.config.render_scale,
                fy=self.config.render_scale,
                interpolation=cv2.INTER_NEAREST
            )
            cv2.imshow("3D Deathchase", cv2.cvtColor(scaled, cv2.COLOR_RGB2BGR))
            cv2.waitKey(1)

        return None
    
    def close(self):
        """Clean up resources."""
        if self._emulator is not None:
            self._emulator = None
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            # Ignore errors in headless environments
            pass


class DeathchaseEnvFrameStack(gym.Wrapper):
    """
    Wrapper that stacks the last N frames.
    
    This helps the agent perceive motion/velocity, which is critical
    for the pseudo-3D depth perception in Deathchase.
    """
    
    def __init__(self, env: DeathchaseEnv, num_frames: int = 4):
        super().__init__(env)
        self.num_frames = num_frames
        
        # Update observation space for stacked frames
        low = np.repeat(env.observation_space.low, num_frames, axis=-1)
        high = np.repeat(env.observation_space.high, num_frames, axis=-1)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.uint8)
        
        self._frames = None
        
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        
        # Initialize frame stack with copies of first frame
        self._frames = np.repeat(obs, self.num_frames, axis=-1)
        
        return self._frames.copy(), info
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Shift frames and add new one
        self._frames = np.roll(self._frames, -1, axis=-1)
        self._frames[:, :, -1:] = obs
        
        return self._frames.copy(), reward, terminated, truncated, info


def make_deathchase_env(
    rom_path: str,
    frame_stack: int = 4,
    render_mode: Optional[str] = None,
    config: Optional[DeathchaseConfig] = None,
) -> gym.Env:
    """
    Factory function to create a properly configured Deathchase environment.

    Args:
        rom_path: Path to game snapshot
        frame_stack: Number of frames to stack (0 for no stacking)
        render_mode: Rendering mode
        config: Optional DeathchaseConfig (e.g. to enable anti-stall reward)

    Returns:
        Configured Gymnasium environment
    """
    env = DeathchaseEnv(rom_path=rom_path, render_mode=render_mode, config=config)

    if frame_stack > 1:
        env = DeathchaseEnvFrameStack(env, num_frames=frame_stack)

    return env


# =============================================================================
# Testing / Demo
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test 3D Deathchase environment")
    parser.add_argument("rom_path", help="Path to .z80 or .sna snapshot")
    parser.add_argument("--episodes", type=int, default=3, help="Number of episodes to run")
    parser.add_argument("--render", action="store_true", help="Enable rendering")
    args = parser.parse_args()
    
    # Create environment
    render_mode = "human" if args.render else None
    env = make_deathchase_env(args.rom_path, frame_stack=4, render_mode=render_mode)
    
    print(f"Action space: {env.action_space}")
    print(f"Observation space: {env.observation_space}")
    
    for episode in range(args.episodes):
        obs, info = env.reset()
        total_reward = 0
        step = 0
        
        while True:
            # Random action for testing
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step += 1
            
            if args.render:
                env.render()
            
            if terminated or truncated:
                break
                
        print(f"Episode {episode + 1}: steps={step}, reward={total_reward:.1f}, "
              f"score={info['score']}, wave={info['wave']}")
    
    env.close()
    print("Done!")
