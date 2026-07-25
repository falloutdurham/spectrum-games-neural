# spectrum-games-neural

World-model reinforcement-learning agents that play **1983 ZX Spectrum games** — *3D Deathchase* and *Jetpac* — by looking at the screen, trained almost entirely inside a learned "dream" of the game. This repo has the trained models and everything needed to run inference against the real ZX Spectrum emulator.

<p align="center">
  <img src="assets/deathchase.gif" width="46%" alt="DreamerV3 riding 3D Deathchase">
  &nbsp;
  <img src="assets/jetpac_launch.gif" width="46%" alt="Jetpac: build, fuel, launch from a cold start">
</p>

<p align="center"><em>Left: an agent riding 3D Deathchase. Right: a Jetpac agent completing build → fuel → <strong>launch</strong> from a cold start.</em></p>

---

## What this is

Both agents are [DreamerV3](https://github.com/danijar/dreamerv3) world models: they learn a compact latent model of the game from pixels, then train an actor-critic almost entirely *in imagination* (rolling the learned model forward), and act greedily from 64×64 grayscale frames. The environment is the real ZX Spectrum, driven through the [`zx`](https://github.com/kosarev/zx) emulator — same machine, same games, same beeper.

Two results worth calling out:

- **3D Deathchase** — the agent rides continuously through the day/night cycle; in a 5-minute real-time run it never crashed and kept all three lives.
- **Jetpac** — the hard part of Jetpac is *fuelling* the rocket (a long-horizon, sparse-reward problem behind an exploration wall that shaping, Go-Explore, MCTS and diffusion world models all failed to cross). It was cracked with a **demonstration-seeded curriculum**, and then made to compose from a **cold start** by seeding the curriculum from the agent's *own* stall point rather than the expert's. The agent now reliably assembles the rocket, usually begins fuelling, and reproducibly completes the whole **build → fuel → launch** chain from a fresh boot. (Full launches are ~5% of games — cracked, not fully solved. See the [write-up](#the-jetpac-story).)

## Quickstart

Requires Python 3.10+ and [`uv`](https://github.com/astral-sh/uv). A CUDA GPU is optional (inference runs fine on CPU; pass `--device cpu`).

```bash
git clone <this repo> && cd spectrum-games-neural
uv sync                                   # installs torch, opencv, the zx emulator, etc.

# You must supply the game ROMs yourself — see roms/README.md
#   roms/deathchase.z80
#   roms/Jetpac_1983_Ultimate_Play_The_Game_16K.z80

# Play and save a clip (MP4 with the ZX beeper, or a GIF):
uv run python play.py --game deathchase --out ride.mp4   --audio --minutes 1
uv run python play.py --game jetpac     --out jetpac.gif  --max-steps 800
```

`play.py` loads the checkpoint, drives the emulator greedily, prints the game state it reached (score, and for Jetpac fuel/level/modules), and writes a 50 fps MP4 (optionally with beeper audio) or a GIF. It needs **no training data** — inference only.

### Options
| flag | meaning |
|------|---------|
| `--game` | `deathchase` or `jetpac` |
| `--out` | output path; `.mp4` (50 fps) or `.gif` (~25 fps) |
| `--audio` | capture the Spectrum beeper (MP4 only) |
| `--minutes` / `--max-steps` | length cap by time or agent steps |
| `--seed` | RNG seed for the start jitter (Jetpac launches are rare — vary the seed) |
| `--device` | `cuda:0` (default) or `cpu` |
| `--checkpoint` / `--rom` | override the defaults |

## Models

Inference-only checkpoints (optimizer state stripped), ~72 MB each, in `checkpoints/`:

| game | file | notes |
|------|------|-------|
| 3D Deathchase | `checkpoints/deathchase_dreamer.pt` | continuous rider, ~307k steps |
| Jetpac | `checkpoints/jetpac_stitch.pt` | cold-start build→fuel→launch (stitch-curriculum, 368k steps) |

Both are standard DreamerV3 agents (~18M parameters): RSSM world model + actor + critic.

## The Jetpac story

The short version: a single 18-minute human playthrough (an `.rzx` input recording) was replayed in the emulator to capture 360 fuel-phase snapshots, used as a **backward curriculum** — starting training episodes partway into the fuel phase, where the reward is reachable. That cracked the *skill*. But it wouldn't transfer to the agent's own cold-start games: the expert's snapshots sit at the expert's positions, off the distribution the agent actually reaches. The fix was to capture the states where **the agent itself** stalls (right after it builds the rocket) and seed the curriculum from *those*. That single change moved cold-start composition from impossible to reproducible.

**Takeaway:** to stitch a demonstration-learned skill onto an agent's own trajectory, seed from the agent's own frontier — the exact states where *it* gets stuck — not the demonstrator's.

## How it works

- **World model** — DreamerV3 (RSSM): encodes 64×64 grayscale frames into a latent, predicts forward, and trains the policy in imagined rollouts.
- **Environment** — the real ZX Spectrum via `zx`. Game state (score, lives, fuel, level, …) is read from known RAM addresses; the emulator is stepped 4 frames per agent decision.
- **Audio** — the beeper's per-frame sound events are captured straight off the emulator's device dispatcher and rendered to 44.1 kHz, mixed per frame, and muxed onto the video — one sound frame per video frame, so it stays in sync.
- **Curriculum** — machine states are snapshotted (registers + RAM) and restored to start episodes deep in the game, enabling the backward / demonstration-seeded curricula described above.

## Repo layout

```
play.py               inference entrypoint (both games)
checkpoints/          trained DreamerV3 weights (inference-only)
deathchase_env.py     3D Deathchase gym env over the zx emulator
jetpac_env.py         Jetpac gym env (RAM map, state capture/restore)
dreamer.py models.py networks.py tools.py exploration.py parallel.py   DreamerV3 (subset for inference)
envs/wrappers.py      wrappers imported by dreamer
configs.yaml          model / game configs
roms/                 you supply the ROMs here (not distributed)
assets/               README clips
```

## ROMs

Not included — *3D Deathchase* and *Jetpac* are copyrighted. You must source your own `.z80` / `.sna` snapshots (e.g. from preservation sites like World of Spectrum) and place them in `roms/` with the names above. See `roms/README.md`.

## Credits

- DreamerV3 — Hafner et al.; PyTorch implementation adapted from [NM512/dreamerv3-torch](https://github.com/NM512/dreamerv3-torch).
- ZX Spectrum emulator — [`zx`](https://github.com/kosarev/zx) by Ivan Kosarev.
- *3D Deathchase* (Mikro-Gen, 1983) and *Jetpac* (Ultimate Play the Game, 1983) — original games © their rights holders.

## License

Code and trained weights: MIT (see `LICENSE`). This does **not** cover the games or their ROMs.
