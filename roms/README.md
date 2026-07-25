# ROMs

The games are copyrighted and are **not** distributed with this project. You
must supply your own ZX Spectrum snapshots and place them here:

| game | expected filename |
|------|-------------------|
| 3D Deathchase | `deathchase.z80` |
| Jetpac | `Jetpac_1983_Ultimate_Play_The_Game_16K.z80` |

`.z80` and `.sna` snapshot formats work. Both titles are widely available from
ZX Spectrum preservation sites (e.g. World of Spectrum). If your snapshot has a
different name, pass it explicitly:

```bash
uv run python play.py --game jetpac --rom roms/your_jetpac_snapshot.z80
```

Note: the RAM addresses used to read game state (score, fuel, level, …) were
verified against specific versions of these games. A very different release may
need those addresses adjusted in `deathchase_env.py` / `jetpac_env.py`.
