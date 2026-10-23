# PokemonRedRLModel

From-scratch reinforcement learning agent for Pokémon Red, built against PyBoy + Gymnasium +
Stable-Baselines3 and sized for a 6-core desktop. The full implementation plan, phase gates, and design
decisions live in [docs/plan.md](docs/plan.md).

## Layout

Source lives in this repo (OneDrive-synced, git-tracked). Heavy artifacts live outside OneDrive:

```
C:\ml\pokered\
  .venv\               Python 3.12 virtualenv
  roms\PokemonRed.gb   supplied by the developer, never committed
  runs\                checkpoints
  tb\                  TensorBoard logs
```

## Setup

**Always use the venv's explicit interpreter path.** Bare `python` on this machine resolves to 3.14,
which has no wheels for the compiled dependencies.

To rebuild the environment exactly, use the lockfile:

```
py -3.12 -m venv C:\ml\pokered\.venv
C:\ml\pokered\.venv\Scripts\python.exe -m pip install --upgrade pip
C:\ml\pokered\.venv\Scripts\pip.exe install -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cu126
```

For a fresh (unpinned) install, everything goes in **one** command with the CUDA index as an extra:

```
C:\ml\pokered\.venv\Scripts\pip.exe install pyboy gymnasium "stable-baselines3[extra]" numpy scikit-image einops pytest tensorboard torch --extra-index-url https://download.pytorch.org/whl/cu126
```

Do **not** install torch first and the rest afterwards. That was tried: SB3's resolver required a newer
torch and silently replaced the CUDA build with the CPU-only PyPI wheel (imports fine, trains on CPU).
A single resolution pass with `--extra-index-url` picks the `+cu126` wheel because its local version
outranks the plain one. Verify with the Gate 0 check in docs/plan.md, which asserts Python 3.12 and
`torch.cuda.is_available()`.

ROM: place your legally obtained copy at `C:\ml\pokered\roms\PokemonRed.gb`. Required sha1:
`ea9bcae617fdf159b045185467ae58b2e4a48b9a`.

## Training

Run these from the `PokemonRedRLModel` directory.

```
C:\ml\pokered\.venv\Scripts\python.exe train.py --smoke
C:\ml\pokered\.venv\Scripts\python.exe train.py
```

`--smoke` runs two PPO updates from `has_pokedex_nballs.state` (~1–2 min) and **exits non-zero if
the policy weights did not move**. That is the check that training is actually updating the net,
not just stepping the emulator. A passing smoke writes `C:\ml\pokered\runs\poke\smoke_report.json`.

Stop a run cleanly by creating the `STOP` file in its run directory. It saves and exits at the next
rollout boundary, so nothing since the last checkpoint is lost:

```
New-Item -ItemType File C:\ml\pokered\runs\poke\STOP
```

Resume the next night. `--timesteps` means *additional* steps, and the TensorBoard curve stays continuous:

```
C:\ml\pokered\.venv\Scripts\python.exe train.py --resume C:\ml\pokered\runs\poke\poke_stopped_123456
```

Headline metric is `progress/median_map`, not reward (reward rises from tile farming). Go/no-go is
a fleet median of 5 (Viridian Forest); success is 7 (Pewter Gym, first badge).

```
tensorboard --logdir C:\ml\pokered\tb
Get-Content C:\ml\pokered\runs\poke\metrics.jsonl -Tail 20
```

`train/explained_variance` climbing toward positive and `env/event_max` / `progress/best_map`
rising are the signs the weights are buying real game progress. `env/explore_mean` alone is not.

## Version control

All git write operations (`add`, `commit`, `push`, everything) are performed by Carter only. AI coding
agents working in this repo are restricted to read-only git commands. See docs/plan.md §10.

## Attribution

`src/pokered_rl/data/map_data.json` is MIT-licensed third-party data — see [THIRD_PARTY.md](THIRD_PARTY.md).
Everything else is original code.
