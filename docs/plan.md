# Pokémon Red RL Agent — Implementation Plan

Production implementation plan for a from-scratch reinforcement learning agent that plays Pokémon Red,
targeting the first badge on a 6-core desktop. Written for execution by an autonomous coding agent
(Claude Code / Cursor), with all Git operations owned by the human developer.

---

## 1. Repository Review

### Context

This is a **greenfield project**. The repo is `PokemonRedRLModel/` (git-initialized by Carter; no code
yet). The review below covers
the reference implementation that informs the design, and the machine it will run on. Both were inspected
directly during planning; nothing here is assumed.

### Reference architecture observed (`PokemonRedExperiments/`, read-only snapshot)

- **Engine:** PyBoy (pure-Python/Cython Game Boy emulator), driven headless via `tick(n, render)`,
  `send_input`, `memory[]`, `screen.ndarray`, `save_state`/`load_state`
- **Bridge:** custom `gymnasium.Env`; two generations exist and are *different designs*, not tunings:
  - `baselines/` — Box pixel obs + rendered "memory bars", 6 actions, hnswlib frame-KNN novelty
    (~346 MB/worker), PyBoy 1.x APIs. Historical artifact.
  - `v2/` — `spaces.Dict` obs (7 keys incl. a 2488-bit event field and a visited-map crop), 7 actions,
    coordinate exploration with visit counts, PyBoy 2.4. This is the version that reaches Cerulean.
- **Learner:** SB3 PPO, `MultiInputPolicy`, `SubprocVecEnv` (64 workers upstream), long episodes
  (163,840 steps), `n_epochs=1`, `gamma=0.997`, `ent_coef=0.01`
- **Resets** load a save state, never a cold boot; four states of increasing progress ship in the repo

### Machine profile (measured)

| | value | consequence |
|---|---|---|
| CPU | Ryzen 5 8400F, 6 physical cores | `num_cpu = 6`; ~⅛ of reference throughput; Cerulean out of reach, Pewter is not |
| RAM | 31.6 GB | buffer sized ~2.7 GB; hard ceiling 20 GB to avoid swap |
| GPU | RTX 3050 6 GB, driver 595.95 | policy goes on GPU: with only 6 cores, moving the net off CPU buys emulation throughput |
| Python | 3.12 / 3.13 / 3.14 installed; **3.14 is default on PATH** | use 3.12 explicitly (compiled-wheel maturity; pyboy is Cython and lags CPython); never invoke bare `python` |
| OneDrive | **actively syncing** the project's parent folder | artifacts, venv, ROM live outside it at `C:\ml\pokered\`; a sync lock mid-checkpoint kills an overnight run |

### Measured throughput (Gate 2)

Supersedes the original ~100 steps/sec/worker guess. Every wall-clock estimate derives from these:

| configuration | steps/sec |
|---|---|
| single env, headless, all 7 obs keys | **560** |
| 6 workers via `SubprocVecEnv` | **1,825 fleet** (304/worker, 3.26x single) |

**Important correction from Gate 4:** the numbers above are *env stepping only*. End-to-end **training**
throughput is **~700 fps**, measured across several runs and independent of `n_steps`. The gap is
observation IPC and rollout-buffer writes, not compute — the GPU sits at 13% utilisation. Plan against
**~700 fps ⇒ ~20M transitions per 8-hour night**, which lands back near the original estimate. A
163,840-step episode takes ~23 minutes per worker.

Per-key observation cost by ablation (noise floor ±5%): `events` +8%, `level` +6.6%, `map` +6.4%,
`badges` +5.3%, rest inside noise. **The emulator dominates, not the observation** — all seven keys cost
under 20% combined. This is why `np.unpackbits` mattered: the reference's per-bit Python loop would have
inverted that ratio.

### Conventions to establish (greenfield, so we set them)

- `src/pokered_rl/` package layout, `tools/` for CLI utilities, `tests/` pytest
- Dataclass config, never stringly-typed dicts (reference's `if "x" not in config` fallbacks turn typos
  into silent defaults)
- All paths from config rooted at `out_root`, never cwd-relative (reference hardcodes `'../PokemonRed.gb'`)
- Type hints on public functions; comments ≤3 lines, intent only

### Reuse

Two **data** files only (MIT, © 2023 Peter Whidden; attribution in `THIRD_PARTY.md`). All code is written
fresh; the decision of record is learn-by-building with the reference consulted read-only.

- **`map_data.json`** — hand-assembled table of 226 Kanto map offsets, same category as the RAM address
  table. `global_map.py` that consumes it is original, and derives the array shape from the data rather
  than hardcoding it as the reference does.
- **`events.json`** — event-flag names derived upstream from pret's `event_constants.asm`, which is not
  checked out locally. `tools/build_events.py` regenerates it from that source on demand.

### Potential conflicts

- OneDrive sync vs. training artifacts (resolved: split roots)
- Python 3.14 default vs. wheel availability (resolved: explicit 3.12 interpreter path)
- ~~Shipped `.state` files may predate PyBoy 2.x's save format~~ **Resolved in Phase 1:** all four load
  under PyBoy 2.7 (emits a benign "older version" warning). Copied to `tests/fixtures/`
- **PyBoy 2.7 requires `sound_emulated=False`.** With no audio sink the sound buffer overruns on every
  tick, emitting a CRITICAL log line each time (512 KB of spam in one short run) and burning throughput
- **`pyboy.memory[a:b]` returns a `list`, not `bytes`** — wrap in `bytes()` before `np.frombuffer`
- **Event flags are LSB-first** (pret ordering). The reference reads them MSB-first via
  `enumerate(f"{val:08b}")`, mislabeling every flag; this is its `# TODO ... broken!` comment. Proven
  against `has_pokedex.state`, where the player stands in Oak's lab so flag 0 "Followed Oak Into Lab"
  must be set: LSB-first reports it set, MSB-first reports it clear
- Reference code contains known-wrong RAM addresses in comments (`0xCFF3` etc.) — quarantined, see Appendix B

### Missing context

- **Resolved:** `PokemonRed.gb` is installed at `C:\ml\pokered\roms\PokemonRed.gb`, sha1 verified
  `ea9bcae617fdf159b045185467ae58b2e4a48b9a` (2026-08-02). No remaining blockers.

---

## 2. Overall Summary

Build a Gymnasium environment around the PyBoy emulator from scratch, feed PPO a dict observation of
screen pixels plus structured RAM state (event flags, visited-map crop, health, badges), and shape reward
from three monotone progress terms. The reference implementation proves the approach works at 64 cores;
this plan adapts it honestly to 6 cores by putting the policy on GPU, measuring throughput at a gate before
trusting any estimate, and defining success as the first badge rather than Cerulean. Every phase ends in a
runnable pass/fail gate so a wrong RAM address or broken reward fails a test instead of surfacing as a
mystery plateau in week three.

---

## 3. Estimated Total LOC

**Approximately 1,600–2,300 lines**, all added (greenfield):

| area | est. |
|---|---|
| Phase 0 scaffolding (`THIRD_PARTY.md`, `.gitignore`, `pyproject.toml`) | 60–90 |
| Phase 1 RAM layer + tools + tests | 420–560 |
| Phase 2 env + observation + config + tests | 480–650 |
| Phase 3 reward + tests | 220–330 (actual: ~310) |
| Phase 4 training script + callbacks + ops | 320–450 |
| Phase 5 experiment configs + analysis notes | 100–220 |

---

## 4. Assumptions

- ROM will be supplied legally by the developer; sha1 verified before use
- The four shipped `.state` files load under PyBoy 2.4 (v2 demonstrably loads `init.state`; the other
  three are verified in Phase 1, with a regeneration fallback)
- Installed stack (pinned in `requirements.lock`): pyboy 2.7.0, SB3 2.9.0, Gymnasium 1.3.0, numpy 2.5.1,
  torch 2.13.0+cu126 — all newer than the reference's pins; API differences surface at Phase 1/2 gates
- ~~Throughput of ~100 steps/sec/worker is a hypothesis~~ **Measured at Gate 2: 1,825 steps/sec across 6
  workers**, ~3x the estimate. See §1
- Machine is available overnight (~8 h blocks) but used during the day; resume-from-checkpoint is therefore
  the primary workflow, not an edge case
- No network features: the reference's streaming/broadcast wrapper stays off (per-step outbound traffic on
  a core-constrained box, and it publishes the run externally)

---

## 5. Existing Code To Reuse

None, by design — this is a learn-by-building project. The single reuse is `map_data.json` as static data
(see §1). `global_map.py` (~25 lines of dict lookup + offset math) is written fresh; rebuilding the *data
table* it consumes would teach nothing and cost days.

---

## 6. Files Likely Touched

All new, two roots:

```
C:\Users\carte\OneDrive\Desktop\pokemon\PokemonRedRLModel\    <- git repo (human-initialized)
  pyproject.toml
  THIRD_PARTY.md
  .gitignore
  docs\plan.md                <- this file
  src\pokered_rl\
    ram.py  emulator.py  config.py  global_map.py  obs.py  rewards.py  env.py  callbacks.py
    data\map_data.json  data\events.json
  tools\
    verify_state.py  ram_diff.py  build_events.py  measure_throughput.py
  train.py
  tests\
    test_ram.py  test_env.py  test_rewards.py
    fixtures\                 <- .state files, committed deliberately

C:\ml\pokered\                <- OUTSIDE OneDrive, never in git
  .venv\   roms\PokemonRed.gb   runs\   tb\
```

---

## 7. AI Execution Order

Phases execute strictly in order; each is one coding session, independently reviewable, and requires **no
Git actions between phases** — the developer commits at the boundaries per §9.

```
Phase 0  Scaffolding & toolchain          (gate: interpreter/CUDA asserts)
Phase 1  RAM ground truth & tools         (gate: pytest over 4 save states)
Phase 2  Env + full observation, reward=0 (gate: check_env + measured throughput)
Phase 3  Minimal reward                   (gate: scripted-play invariants)
Phase 4  Training infra & smoke run       (gate: checkpoint round-trip, RAM < 20 GB)
Phase 5  Experiments                      (human-interpreted results)
```

The long training runs themselves (24 h go/no-go, multi-night badge attempt) are **manual developer
tasks** — the AI builds and smoke-tests the machinery; the human runs and judges the campaigns.

---

## Phase 0: Scaffolding and Toolchain

### Goal

A verified toolchain and directory split, with zero game logic.

### High Level Summary

Create the two-root layout (source in OneDrive for backup, artifacts outside it for churn), build a
Python 3.12 venv with CUDA torch, copy the one licensed data file with attribution, and prove the
environment with hard asserts before any real code exists. This phase exists because its two silent
failure modes — a venv built on 3.14, a CPU-only torch wheel — each quietly tax the entire project.

### Implementation Areas

Directory creation, venv, dependency install and lock, `THIRD_PARTY.md`, `.gitignore`, `pyproject.toml`,
copying `map_data.json`.

### Estimated LOC

60–90.

### Files Expected To Change

`pokered_rl/` skeleton, `C:\ml\pokered\` tree. No source modules yet.

### Dependencies

None.

### Can AI Complete Independently?

**Partially.** AI creates directories, files, and the venv. Human tasks — both already done: `git init`
(run by Carter) and the ROM (installed and sha1-verified at `C:\ml\pokered\roms\PokemonRed.gb`).

### Risk

Low. Everything is reversible; worst case is deleting and recreating the venv.

### Complexity

1/5

### AI Completion Criteria

Do not proceed until:

```bash
/c/ml/pokered/.venv/Scripts/python.exe -c "import sys,pyboy,torch,stable_baselines3 as s;from importlib.metadata import version as v;print('python',*sys.version_info[:2]);print('pyboy ',v('pyboy'));print('torch ',torch.__version__);print('sb3   ',s.__version__);print('cuda  ',torch.cuda.is_available());assert sys.version_info[:2]==(3,12),'WRONG PYTHON - venv built on wrong interpreter, delete and recreate';assert torch.cuda.is_available(),'CPU-ONLY TORCH - reinstall with --extra-index-url cu126'"
```

(pyboy ≥2.7 has no `__version__` attribute; use `importlib.metadata`.)

- Exits 0; either assert firing means delete and rebuild the venv, never patch around it
- All packages installed in **one** pip command with `--extra-index-url https://download.pytorch.org/whl/cu126`.
  Installing torch first and the rest after is proven broken: SB3's resolver replaced torch 2.6.0+cu124
  with the CPU-only 2.13.0 wheel from PyPI, silently. Gate 0 caught it; the single-pass recipe fixes it
- `pip freeze > requirements.lock` written
- `THIRD_PARTY.md` credits `map_data.json` (MIT, © 2023 Peter Whidden, via `thatguy11325/pokemonred_puffer`)
- `.gitignore` covers `.venv/`, `*.gb`, `runs/`, `tb/`, `__pycache__/`, non-fixture `*.state`
- Repo is clean for the human's first commit; `git remote -v` empty (no upstream relationship)

---

## Phase 1: Emulator Harness and RAM Ground Truth

### Goal

Prove the project can observe, act, snapshot, and decode game state correctly — before any RL exists.

### High Level Summary

A wrong hex constant is the most expensive bug available here: it never crashes, it silently caps the
agent, and it masquerades as a hyperparameter problem for weeks. This phase builds the RAM address table
and typed readers, a thin PyBoy wrapper, and three CLI tools — a state decoder, a state *differ* (the tool
that turns "which address controls X?" into a five-minute question), and an event-name table builder. The
four shipped save states become free pytest fixtures with distinguishable RAM: truth is established once by
reading the actual game screen in a windowed session, then frozen as assertions that run forever.

### Implementation Areas

`src/pokered_rl/ram.py` (address constants per Appendix B, plus `read_m`, `read_hp`, `read_bit`,
`bit_count`, `read_bcd`), `src/pokered_rl/emulator.py` (boot/tick/input/screen/state, nothing clever),
`tools/verify_state.py`, `tools/ram_diff.py`, `tools/build_events.py` (parses pret/pokered's
`event_constants.asm` into `data/events.json` — built now so later logs show "Followed Oak Into Lab"
instead of a bit index), `tests/test_ram.py`.

### Estimated LOC

420–560.

### Files Expected To Change

`ram.py`, `emulator.py`, three tools, `test_ram.py`, `tests/fixtures/`.

### Dependencies

Phase 0. ROM present.

### Can AI Complete Independently?

**Mostly.** Human input at one point: playing briefly in the SDL2 window to read ground-truth values
(party level, HP, badges, money) off the actual screen for the assertion baseline. If any shipped `.state`
fails to load under PyBoy 2.x, the human regenerates fixtures by playing (~1 afternoon); the AI must not
attempt to debug PyBoy's serialization format.

### Risk

Medium. The state-format compatibility question is real but checked in minutes; the RAM table itself is
transcribed from verified live code paths, with known-bad addresses quarantined (Appendix B).

### Complexity

2/5

### AI Completion Criteria

**Status: COMPLETE.** 40 tests pass in 0.32 s.

- ✅ `pytest` green across all four save states (40 tests: known values, HP ≤ max-HP, coord ranges,
  party consistency, BCD money bounds, event-array shape, progress ordering, bit order, name resolution)
- ✅ `verify_state.py` prints a decoded table per state
- ✅ `ram_diff.py` prints decoded and raw-WRAM diffs with address labels
- ✅ `events.json` resolves "Followed Oak Into Lab", "Got Starter", "Got Pokedex" in `has_pokedex`
- ✅ Headless screenshot pixel-identical to SDL2 (`max abs diff: 0`); rendered frame visually confirmed
  as Oak's lab
- ✅ All four states load under PyBoy 2.7

---

## Phase 2: Gymnasium Environment, Full Observation, Zero Reward

### Goal

A `check_env`-clean environment with all seven observation keys, steppable at measured throughput.
Reward stays 0 in this phase.

### High Level Summary

The observation is a `spaces.Dict` of seven keys (see Appendix C for exact spaces): grayscale screen
stack, HP fraction, Fourier-encoded level sum, badge bits, the 2488-bit event field, a 48×48 visited-map
crop, and recent actions. All seven are built now and individually flag-gated via config, because Phase 5
ablates them and you cannot ablate what you never built. The env is truncation-only (`terminated` always
False — terminating on faint would teach PPO that fainting ends the world, when it actually respawns you
at a free-healing Center). Worker decorrelation is built in: staggered initial step offsets plus a random
no-op prefix at reset. The event array **must** be built with `np.unpackbits` — the reference's per-bit
Python comprehension costs ~2,500 interpreter ops per step, which a 6-core budget cannot absorb. This
phase ends by measuring real throughput; every time estimate in this plan updates from that number.

### Implementation Areas

`config.py` (frozen dataclass: paths, `act_freq=24`, `max_steps=163_840`, `movement` flag defaulting to
single-press, `noop_prefix_max=500`, `step_offset`, `obs_keys` frozenset), `global_map.py` (written fresh,
~25 lines: `(local_y, local_x, map_n) -> (global_y, global_x)` with pad; unknown map IDs return center and
log once, not per step), `obs.py`, `env.py` (Discrete(7) actions incl. Start; action execution batches
frames per Appendix C — never a Python frame loop; `close()` calls `pyboy.stop()`, which the reference
omits and leaks processes), `tools/measure_throughput.py`, `tests/test_env.py`.

### Estimated LOC

480–650.

### Files Expected To Change

`config.py`, `global_map.py`, `obs.py`, `env.py`, `measure_throughput.py`, `test_env.py`.

### Dependencies

Phases 0–1. Uses `ram.py` readers exclusively; no raw addresses in env code.

### Can AI Complete Independently?

**Yes.**

### Risk

Medium. Most silent-bug surface area in the project (seven obs builders); mitigated by per-key dtype/range
assertions in tests and by the flag-gating making each key removable for bisection.

### Complexity

3/5

### AI Completion Criteria

Do not proceed until:

**Status: COMPLETE.** 73 tests pass in 19.5 s (33 new in Phase 2).

- ✅ `check_env` clean on the **raw env**, first attempt
- ✅ 10,000 random steps: no crash, no NaN, every key matches its declared space and dtype
- ✅ All 7 keys toggle off individually; space shrinks correctly
- ✅ `map` crop renders; visited map after a 4,000-step walk shows two correctly-offset map clusters,
  and the 3-frame screen stack shows sprite motion between frames
- ✅ **Throughput measured: 560 single / 1,825 fleet** — well above the 400 steps/sec profiling threshold,
  so no optimization needed
- ✅ Determinism verified: same seed plus same actions gives byte-identical observations
- ✅ Real seeding implemented via `super().reset(seed=seed)`, fixing the reference's stored-but-unused seed

---

## Phase 3: Minimal Reward Function

### Goal

A reward that rises only on real progress, verified by scripted play rather than by training.

### High Level Summary

Exactly three terms: `event` (×4, running max, baseline counted at reset), `badge` (×10), `explore`
(0.1/tile × explore_weight). With shipped scales, one badge ≈ 400 tiles and one event flag ≈ 160 tiles —
progress outweighs shaping by ~100–400×, and that ratio is the design. The reference's own history is the
argument for minimalism: v2 outperforms its predecessor while having *deleted* the level, opponent-level,
and death terms. Four rules are non-negotiable: every progress reward is a running max (kills
reward-tanking exploits without special cases); baselines computed at `reset()`, never hardcoded (the
reference's hardcoded 13 breaks silently when the start state changes); `seen_coords` updates only outside
battle (`0xD057 == 0`); and `seen_coords` stores visit **counts** — not needed until Phase 5's anti-camping
term, but retrofitting the schema would invalidate every prior run. `stuck` and `heal` are deliberately
deferred to Phase 5 so they are added in response to observed failures, measurably.

### Implementation Areas

`rewards.py` (component functions, per-step delta, per-component logging hooks), `env.py` integration,
`tests/test_rewards.py`.

### Estimated LOC

220–330.

### Files Expected To Change

`rewards.py`, `env.py`, `test_rewards.py`.

### Dependencies

Phases 0–2.

### Can AI Complete Independently?

**Yes.**

### Risk

Low-medium. The design is settled; the risk is subtle sign/delta bugs, which the gate's scripted
invariants target directly.

### Complexity

2/5

### AI Completion Criteria

**Status: COMPLETE.** 92 tests pass in 29 s (19 new in Phase 3).

- ✅ New tile pays exactly `tile_value()` = 0.0125; revisiting pays 0
- ✅ 5,000-step rollout: per-step delta **never negative**
- ✅ Battle gate verified: `seen_coords` does not grow while `in_battle` is true
- ✅ Identical seed and actions give identical reward streams
- ✅ Event baseline recomputes per state: all four start states begin at event reward 0
- ✅ Components exposed separately via `info` (`event`, `badge`, `explore`, `coords_seen`)
- ✅ Weight ratios asserted in code: badge = 400 tiles, event = 160 tiles

**Bug found and fixed by the gate.** `reset()` recorded the starting tile and *then* cleared
`seen_coords`, so the first step always paid an explore reward for standing still. `RewardTracker.reset`
now takes the start coordinate explicitly, which removes the ordering trap rather than just reordering the
calls. Regression test: `test_starting_tile_is_banked_at_reset`.

**Sanity rollout** (6,000 random actions): from `init.state`, 134 tiles and no events, total 1.663; from
`has_pokedex.state`, 251 tiles and **one event flag gained**, total 5.125. The event term firing under
random actions confirms the reward can detect real story progress, not just wandering.

---

## Phase 4: Training Infrastructure and Smoke Run

### Goal

Trainable, stoppable, resumable PPO on 6 workers — proven by a one-hour smoke run, not by hope.

### High Level Summary

`MultiInputPolicy` on the GPU, 6 workers with `torch.set_num_threads(1)` each (six torch runtimes
otherwise spawn twelve threads apiece and fight), `n_steps=5120` for a ~2.7 GB buffer. Operations are the
substance of this phase, because overnight-chunk usage makes resume the *primary* workflow: a `STOP`
sentinel callback saves and exits at a rollout boundary (SB3's `CheckpointCallback` fires on a schedule,
not on interrupt — a hard kill loses everything since the last save); checkpoints land every ~20 minutes
(15 MB each, ~360 MB/night); resume performs the mandatory buffer surgery and passes
`reset_num_timesteps=False` so TensorBoard curves stay continuous across nights instead of restarting at
zero. Instrumentation is what makes failure debuggable: `max_map_progress` (monotone 0–14 map-checkpoint
index, Appendix C) is the headline metric — not reward, which can rise from tile farming; the callback
logs max-across-envs (the frontier worker is the signal in hard exploration), per-stat histograms, the
union explore-map image (the single most diagnostic artifact — when the fleet stalls, this picture shows
*where*), named event flags, and the fraction of movement actions producing no coordinate change (the
smoking gun for spinning agents). Never write images per step: the reference's per-50-step JPEG dump is
dead code in v2 and must stay dead.

### Implementation Areas

`train.py` (config load, VecEnv construction with staggered `step_offset`s, PPO setup per Appendix C,
resume path), `callbacks.py` (stop-sentinel, checkpoint, metrics/TensorBoard), smoke-run configuration
starting from `has_pokedex_nballs.state` (the late start state separates "reward is broken" from
"exploration is hard" in one hour instead of days).

### Estimated LOC

320–450.

### Files Expected To Change

`train.py`, `callbacks.py`, `config.py` (training fields).

### Dependencies

Phases 0–3.

### Can AI Complete Independently?

**Build and smoke-test, yes.** The 24-hour go/no-go run and multi-night badge campaign are human tasks
(§10) — they occupy the machine overnight and their results require judgment.

### Risk

Medium-high. Two externally-owned behaviors are verified rather than assumed: SB3 must actually receive
`TimeLimit.truncated` through `SubprocVecEnv` and bootstrap it (silent mistreatment corrupts every value
estimate near episode boundaries), and real memory use must stay under 20 GB (the rollout buffer may
allocate float32 regardless of declared uint8).

### Complexity

4/5

### AI Completion Criteria

**Status: COMPLETE.** 103 tests pass; smoke runs validated the full stack.

- ✅ Reward rises; **peak RAM 5.83 GB** of 31.6, no swap (budget was 20 GB)
- ✅ Training throughput **~700 fps** — see the correction in §1; env-only was 1,825
- ✅ **Checkpoint round-trip proven end to end:** `STOP` file → `poke_stopped_12288.zip` (13.5 MB) saved at
  a rollout boundary → exit code 0 → resume → TensorBoard steps run
  `6144, 12288, 18432, 24576` as one continuous series, no reset to zero
- ✅ GPU confirmed in use (`Using cuda device`, 924 MiB allocated, 13% utilisation)
- ✅ `save_freq` divided by `num_cpu`
- ✅ **Truncation bootstrapping verified:** at the limit SB3 delivers `TimeLimit.truncated=True` plus
  `terminal_observation`, so PPO bootstraps V(s) instead of treating the cutoff as terminal
- ✅ Instrumentation live: per-component rewards, mean **and** max across workers, `median_map`,
  `best_map_name`, `cells_explored`, `move_noop_frac`, union explore-map image

**Baseline for Phase 5:** `move_noop_frac` measures **0.68–0.70** — roughly 70% of directional actions
produce no coordinate change under an untrained policy. This is the control value the double-press
experiment must beat.

**Semantics worth knowing before an overnight run:** SB3 adds `num_timesteps` internally when
`reset_num_timesteps=False`, so `--timesteps` always means *additional* steps on resume. `train.py` prints
the resolved target so it is never ambiguous.

**Campaign gates (human-run, human-judged):**

- **Go/no-go (~24 h from `init.state`):** median `max_map_progress ≥ 5` (Viridian Forest). Below 5, the
  reward or start state is wrong and more compute will not fix it — return to Phase 3; do not buy hours.
- **Success:** `max_map_progress ≥ 7` (Pewter Gym / first badge) sustained across the fleet, not one
  lucky worker.

---

## Phase 5: Experiments and Iteration

### Goal

Answer the two questions this plan deliberately deferred instead of guessed at, and add reward terms only
in response to observed failures.

### High Level Summary

Both experiments share one harness: fork two arms from the same checkpoint, run equal steps, compare
`max_map_progress` and steps/sec. **Experiment 1 — the events bitfield must earn its keep.** Hypothesis:
the 2,488-bit field materially improves progress per wall-clock hour. It was adopted from a 64-core
reference where throughput was cheap; on 6 cores it may not pay. If the delta is inside noise, drop it and
buy back throughput — the Phase 2 flag-gating makes this a one-line config change. **Experiment 2 —
single vs. double-press movement.** The evidence genuinely conflicts (v2 reaches Cerulean without it; the
academic follow-up blames spinning on its absence). Double-press needs `act_freq` ≈ 32–40, a 30–60%
throughput cost; the no-op-movement metric from Phase 4 should drop sharply if it works. Also in this
phase: add `stuck` (−0.05 at ≥600 visits) only after the explore map shows camping; add `heal` only
squared (`heal_amount²`, guarded by `last_health > 0`) — and note it has been logged since Phase 4 because
a partial-damage → Center loop is farmable at ~1.25/cycle and remains an open risk, not a solved one.
Watch rollouts stochastically (`deterministic=False` — deterministic policies get stuck in this game) and
via a file-based human-takeover toggle.

### Implementation Areas

Experiment configs, ablation runner additions to `train.py`, `stuck`/`heal` terms in `rewards.py` (+
tests), human-takeover loop in a `tools/watch.py`.

### Estimated LOC

100–220.

### Files Expected To Change

`rewards.py`, `train.py`, `config.py`, `tools/watch.py`, `test_rewards.py`.

### Dependencies

Phase 4 success or at minimum a passing go/no-go.

### Can AI Complete Independently?

**No.** AI builds harnesses and implements changes; experiment interpretation and go/kill decisions are
the developer's.

### Risk

Low (infrastructure exists; changes are incremental and gated by existing tests).

### Complexity

2/5

### AI Completion Criteria

- Each experiment arm reproducible from a named config + checkpoint
- New reward terms covered by the Phase 3 invariant tests (delta-never-negative must still hold for
  progress terms; `stuck` is exempt and tested separately)
- Results recorded in `docs/` with the decision taken

---

## 9. Human Commit Plan

Suggested commits — the AI never executes these:

1. **Scaffolding** — repo skeleton, `THIRD_PARTY.md`, lockfile (end of Phase 0)
2. **RAM ground truth** — `ram.py`, `emulator.py`, tools, fixtures, tests (end of Phase 1)
3. **Environment** — config, obs, env, global map, throughput tool (end of Phase 2)
4. **Reward** — `rewards.py` + invariant tests (end of Phase 3)
5. **Training infra** — `train.py`, `callbacks.py`, smoke-run config (end of Phase 4)
6. **Experiments** — per-experiment commits with results notes (during Phase 5)

## 10. Manual Developer Tasks

- **All Git write operations belong to Carter alone.** The AI is banned from `git add`, `git commit`,
  `git push`, and every other Git write (`init`, `merge`, `rebase`, `checkout`, `reset`, `stash`, branch
  or tag creation, remote changes, PRs). Read-only inspection (`status`, `diff`, `log`) is permitted.
  This ban holds even if a phase seems to call for it — the AI stops and hands off instead.
- ~~Obtain the ROM legally~~ **Done:** installed at `C:\ml\pokered\roms\PokemonRed.gb`, sha1 verified
- Play briefly in SDL2 (Phase 1) to establish ground-truth values; regenerate `.state` fixtures if the
  shipped ones fail to load
- Launch and monitor overnight runs; create `STOP` each morning; judge the go/no-go and success gates
- Decide experiment outcomes in Phase 5 (keep/drop events field; movement mode)
- Confirm OneDrive is not selectively syncing anything under `C:\ml\`

## 11. Testing Checklist

**Existing tests:** none (greenfield).

**New tests:**
- Unit: RAM readers against all four state fixtures; obs builders (dtype/range/shape per key, toggling);
  reward components (exact per-tile delta, running-max behavior, battle gating, baseline recompute)
- Integration: `check_env` on raw env; 10k random steps; determinism (same state + same actions ⇒
  identical obs and reward streams); checkpoint save/STOP/resume round-trip
- Invariants asserted, not eyeballed: reward delta never negative (Phases 3–4); HP ≤ max-HP; coords in range

**Edge cases:** unknown map IDs (log-once fallback), battle-state reads, empty party (`fast_text_start`),
obs keys disabled individually, resume with changed worker count (buffer surgery path).

**Regression:** full `pytest` after every env or reward change — this is the mechanism that keeps RAM
addresses honest for the project's lifetime.

**Performance:** throughput measured at Gate 2 and re-checked at Gate 4 (±20%); peak RAM < 20 GB during smoke.

**Security:** N/A beyond keeping the ROM out of git (`.gitignore`) and no outbound network (broadcast off).

## 12. Documentation Checklist

- `README.md` in `pokered_rl/`: setup (explicit 3.12 interpreter path, CUDA-first torch install), the
  two-root layout and why, run/stop/resume instructions
- `THIRD_PARTY.md`: `map_data.json` attribution (mandatory under MIT)
- `docs/plan.md`: this file, updated when gates change estimates (throughput number after Gate 2)
- `docs/decisions.md`: the decision log (Appendix A) plus Phase 5 experiment outcomes as they land
- `requirements.lock` regenerated on any dependency change
- Comments: ≤3 lines, intent only, no stale comments surviving a change

## 13. Migration Notes

**Migration Required: No.** Greenfield; no existing data, APIs, or consumers. Rollback of any phase is
`git revert` by the human plus, at worst, deleting `C:\ml\pokered\runs\`.

## 14. Major Caveats

- **6 cores is the defining constraint.** Reference results (Cerulean) came from 64 workers; success here
  is deliberately redefined as the first badge. Throughput estimates are hypotheses until Gate 2.
- **`heal` reward is farmable** (~1.25/cycle partial-damage loop) — logged from day one, added late,
  squared and guarded; still an open risk.
- **Save-state format compatibility** with PyBoy 2.x is unverified for 3 of 4 fixtures until Phase 1.
- **SB3 internals verified, not trusted:** truncation bootstrapping through `SubprocVecEnv`, buffer dtype
  (possible float32 inflation), `save_freq` invocation semantics.
- **OneDrive** must never touch `C:\ml\` — a sync lock mid-write corrupts checkpoints or TensorBoard logs.
- **Wrong-interpreter risk is permanent** on this machine: bare `python` is 3.14. Every command uses the
  venv's explicit path.
- Six workers may still converge to near-identical behavior despite staggering + no-op prefixes;
  heterogeneous start states are held in reserve as the escalation.

## 15. Confidence

**Confidence: 82%**

High confidence in the environment/reward design (verified line-by-line against a working reference) and
the phase structure. The discount is concentrated in: real fleet throughput on this CPU (unmeasured),
save-state compatibility (unchecked), SB3 truncation/buffer behaviors (version-dependent), and whether
6-worker exploration diversity suffices for Viridian Forest inside 24 h — the go/no-go gate exists
precisely because that last one cannot be known in advance.

**Unknowns requiring investigation (each has a scheduled checkpoint):**
- Measured steps/sec (Gate 2)
- `.state` loadability under PyBoy 2.4 (Phase 1)
- SB3 truncation + buffer dtype + `save_freq` semantics (Gate 4 smoke)
- Events-field value on constrained compute (Phase 5, Experiment 1)
- Movement mechanics (Phase 5, Experiment 2)
- Map ID 65's identity (cosmetic; `ram_diff.py` when reached)

---

## Appendix A — Decision Log

| # | Decision | Rationale |
|---|---|---|
| 1 | Build own env; reference read-only, no git relationship | Learning is the deliverable |
| 2 | `map_data.json` as data; `global_map.py` written fresh | Game data ≈ RAM addresses; code is ours |
| 3 | Success = badge (progress ≥ 7); go/no-go = median ≥ 5 @ 24 h | Honest 6-core target |
| 4 | Overnight chunks; resume correct on day one | Machine used daily |
| 5 | 6 workers, GPU policy, 1 torch thread each, < 20 GB | Cores are the scarce resource |
| 6 | All 7 obs keys, flag-gated; `np.unpackbits` mandatory | Ablatable, affordable |
| 7 | Ground truth via `verify_state.py` + fixtures | Hex typos must fail tests |
| 8 | `ep_length` 163,840; truncation-only | Short episodes are silently fatal; faint ≠ terminal |
| 9 | Homogeneous starts + stagger + no-op prefix | Metric integrity + decorrelation |
| 10 | Movement flag, single-press default, A/B later | Evidence conflicts; measure it |
| 11 | Code in OneDrive, artifacts outside | Sync locks kill runs |
| 12 | `STOP` sentinel; `reset_num_timesteps=False` | Clean stops, continuous curves |
| 13 | Broadcast wrapper off | No per-step egress; runs stay private |
| 14 | Python 3.12 via explicit path | Wheel maturity; 3.14 is PATH default |

## Appendix B — RAM Address Table (verified live-code paths only)

```
PARTY_COUNT 0xD163          PARTY_SPECIES 0xD164..0xD169
LEVELS  0xD18C +0x2C*i      HP 0xD16C +0x2C*i (2B BE)     MAX_HP 0xD18D +0x2C*i
BADGES  0xD356              MAP_N 0xD35E   X 0xD362   Y 0xD361
IN_BATTLE 0xD057 (0=overworld)
EVENTS  0xD747..0xD87E      MUSEUM_TICKET (0xD754, bit 0)
ENEMY_LEVELS 0xD8C5 +0x2C*i (max, minus base 5)           MONEY 0xD347..0xD349 (BCD)
```

**Quarantined — appear only in the reference's commented-out code, unverified:** `0xCFF3`, `0xD74E` b1,
`0xD74B` b5, `0xD89C`, `0xD30A–0xD31D`, XP triples `0xD179...`. Derive with `ram_diff.py` if needed.

## Appendix C — Technical Specifications

**Observation spaces:** `screens` Box(0,255,(72,80,3),u8) — grayscale ch0, `downscale_local_mean((2,2,1))`,
rolled on axis 2 · `health` Box(0,1,(1,)) · `level` Box(-1,1,(8,)) = `sin(0.02·Σlvl · 2^arange(8))` ·
`badges` MultiBinary(8) · `events` MultiBinary(2488) = `unpackbits(frombuffer(mem[0xD747:0xD87E]))` ·
`map` Box(0,255,(48,48,1),u8) — 24×24 global-map crop, 2× upsample · `recent_actions` MultiDiscrete([7]³).

**Action execution:** press → `tick(8, render)` → release → (`double`: press/tick(8)/release again) →
`tick(act_freq-used-1, render)` → `tick(1, True)` so the final frame is always rendered. `render` only when
video or windowed.

**PPO:** `MultiInputPolicy`, `device="cuda"`, `n_steps=5120`, `batch_size=512`, `n_epochs=1`,
`gamma=0.997`, `ent_coef=0.01`. Reward scales: `reward_scale=0.5`, `explore_weight=0.25` ⇒ badge 5.0,
event 2.0, tile 0.0125.

**Resume surgery (mandatory when worker count changes):** `PPO.load(ckpt, env=env,
custom_objects={"lr_schedule":0,"clip_range":0})`, then set `n_steps`, `n_envs`,
`rollout_buffer.buffer_size`, `rollout_buffer.n_envs`, call `rollout_buffer.reset()`, and pass
`reset_num_timesteps=False` to `learn()`.

**`max_map_progress` map order:** oak's lab 40 → Pallet 0 → Route1 12 → Viridian 1 → Route2 13 →
V.Forest 51 → Pewter 2 → PewterGym 54 → Route3 14 → MtMoon 59/60/61 → Route4 15 → Cerulean 3 → 65 (unlabeled).

## Appendix D — Reference Anti-Patterns (verified; do not reproduce)

Dead `save_and_print_info` behind a live config flag · event-name lookup in the hot loop (marked broken
upstream) · no `close()` (leaks emulators) · `self.seed` stored, never used · dead `group_rewards()` ·
`check_env` commented out · cwd-relative hardcoded paths · `reset()` called inside `__init__` (baselines).

## Appendix E — Provenance

All reference claims read directly from `PokemonRedExperiments/` (v2 env/train/callback/map/ops files,
baselines env/addresses/train files, README, LICENSE). Machine specs measured on this host. An earlier
draft quoted README hardware figures ("~100G RAM", "16 cores/~20G", "degenerate for 50 iterations") that
**do not exist in this checkout** — replaced by measurement and arithmetic. External citations (YouTube,
arXiv:2502.19920, community repos) are unverified carry-overs.
