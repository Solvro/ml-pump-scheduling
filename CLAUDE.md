# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Goal: an exploratory research project. We test several approaches to **pump scheduling in water distribution networks (WDN) with RL and GNNs** and find out what works and what does not. Building one specific agent is not the goal. Examples of approaches: an MLP policy on a single network, a GNN policy on many networks, zero-shot transfer to unseen networks, curriculum and safety techniques. The proposal's GNN agent with zero-shot transfer is the most ambitious direction, not a fixed deliverable. Keep the environment, configs and evaluation generic, so that approaches can be swapped and compared on the same protocol and against the same baselines.

The problem: minimize the daily pump energy cost under a time-of-use tariff while respecting constraints. The key lever is filling tanks at night, when power is cheap, and supplying the network from them by day. Comparison points: cost gap to a MILP/MPC oracle, constraint violations, decision time, per-network tuning effort. A possible side product: a public pump-scheduling benchmark (Gymnasium env + fixed protocol).

Constraints: node pressure within limits (proposal: ≥20–30 m, ≤60–80 m), tank levels within [min, max] and end-of-day level ≥ start level, limited pump switches. Water quality is optional.

The full proposal (Polish) is `.local/Projekt GNN + RL do sterowania pompami w sieciach wodociągowych.docx`. `.local/` is gitignored and holds context material for Claude only; teammates do not have it. Read it when a task touches project direction. There is no pandoc: extract `word/document.xml` with Python `zipfile`. It contains one diagram, `word/media/image1.png`.

The most extensive approach in the proposal is this training loop (the proposal's diagram): network generator (ACCEL, edits networks with high regret) → EPANET simulator stepped hour by hour → GNN policy (PPO/SAC, per-pump action head with shared weights, critic = global graph pooling) → safety filter (action masking + fallback to tank-level rules) → simulator. Regret is computed against a MILP oracle schedule.

Roadmap = GitHub issues #1–#5 in `Solvro/RL-GNN-in-pump-scheduling`:
- #1 MLP policy (PPO) on one network;
- #2 baselines: tank-level rules, hindsight MILP oracle, 24 h MPC, GA/NSGA-II;
- #3 network generator;
- #4 GNN policy trained on generated networks, zero-shot test;
- #5 documentation.

Evaluation protocol from the proposal:
- at least 5 training seeds and at least 30 test days, including extreme days and failure scenarios (pump failure, fire, leak);
- all methods get the same demand information;
- some networks are held out for zero-shot testing only;
- the hydraulic mode (PDD) is identical for all methods, and built-in `.inp` controls are removed.

Metrics: energy cost, % gap to MILP, pressure violations (node-hours), tank and end-of-day violations, pump switches per day, decision time (ms), deployment effort on a new network.

## Commands

- `uv sync`: install. Python 3.13. The package `src/pump_scheduling` is built with `uv_build` (`module-name` in `pyproject.toml`).
- `uv add <pkg>`: add a dependency. Use uv, not pip.
- `uv run python -c "from pump_scheduling.env import PumpSchedulingEnv; ..."`: quick manual check of the environment.
- `uv run scripts/evaluate.py baseline=<rules|mpc|ga|nsga2> days=N`: evaluate a baseline on test days (`seed`..`seed+days-1`). Prints per-day metrics and mean ± std, and writes `results.csv` to `outputs/<date>/<time>/`. Hydra overrides work as usual (`network=net1`, `baseline.forecast=noisy`); `-m baseline=ga,nsga2` runs several and writes to `multirun/`.
- There are no tests or linters. The user removed the test suite on purpose: do not add tests or placeholder modules unless asked. Verify changes with throwaway scripts outside the repo.

## Architecture

### Simulation stack, and why it is this way

- **WNTR (1.5.0)** is used only for network modeling:
  - load `.inp` files or library models (`wntr.library.model_library`: Net1, Net2, Net3, Net6, ky4, ky10);
  - build and edit networks in code (`add_junction/tank/pump/pipe`, patterns, curves) and write them with `write_inpfile(..., units="LPS")`;
  - `wntr.metrics.expected_demand` and `wn.to_graph()`.
  - WNTR always holds values in SI internally (m, m³/s). Units matter only at `.inp` input and output.
- **WNTR's simulators are not used in the RL loop.**
  - `EpanetSimulator` solves the whole period in one call (ENsolveH), so it cannot be stepped. It writes `temp.*` files into the current directory: give every parallel run its own `file_prefix` or directory.
  - `WNTRSimulator` is pure Python and slow. It can pause and resume through `wn.sim_time`, but it **ignores pump speed**: the head curve is always used at speed 1.0, and `base_speed` controls only open the pump (`wntr/sim/core.py::_get_pump_controls`, `sim/models/constraint.py`).
  - `junction.add_leak` works only in `WNTRSimulator`. In EPANET, model leaks with emitters.
- **The RL loop runs on the EPANET 2.3 toolkit through `epanet-plus`** (`from epanet_plus import EPyT, EpanetConstants`), with manual `runH`/`nextH` stepping.
- Alternatives already rejected; do not re-propose them without a new reason:
  - `owa-epanet` has no Windows wheels.
  - The EPyT-Control and EPyT-Flow Gym envs apply actions after `runH`, so an action takes effect one step late.
  - EPyT-Flow network downloads spawn a process, which crashes on Windows without a `__main__` guard.
  - WNTR's bundled Anytown (`wntr/tests/networks_for_testing`) is a test fixture and does not simulate sensibly. The literature uses modified Anytown versions, for example the one in the RTC_WDNs code by Pei et al.
- Library gotchas the code depends on:
  - WNTR 1.5.0 imports `six` without declaring it, so `six` is an explicit dependency.
  - `epanet-plus` raises on EPANET warnings unless they are passed in `ignore_error_codes`.
  - `epanet-plus` never clears the last error code, so the env calls the private `ep._reset_error()` before each `runH`.
  - Use `initH(EN_INITFLOW)`. `EN_NOSAVE` keeps the previous flows as the solver's starting point, so runs with the same seed differ slightly.

### Environment `PumpSchedulingEnv`

The environment is in `src/pump_scheduling/env/`.

- **Network preparation** (`network.py`):
  - the network comes from a WNTR library name or a `.inp` path;
  - `prepare_network` removes controls, rules and pump speed patterns, sets PDD, sets duration = horizon, and sets the hydraulic and report step = decision step;
  - each env instance writes its own SI/LPS `.inp` to a temp dir, so EPANET reports m, L/s and kW. `close()` deletes it.
- **One step = one decision** (1 h by default); one episode = one day.
  - The action is applied before `runH` at the current time, so it takes effect immediately.
  - An inner `runH`/`nextH` loop runs until the next decision time. EPANET may insert sub-steps (tank fills or empties, pattern changes).
  - Energy is integrated as kW × dt. Pressures are taken as min and max over sub-steps at demand junctions (base demand > 0).
  - The tank level is the EN_PRESSURE of the tank node, read after `nextH`.
- **Reset**:
  - samples a demand scenario: a global multiplier via `EN_DEMANDMULT` and per-node multipliers on all demand categories via `setbasedemand`;
  - optionally samples random initial tank levels;
  - then runs `initH` and a probe `runH` at t=0 with the `.inp` pump statuses to build the first observation.
  - `options` can start the episode from a given state instead: `demand_scenario`, `tank_levels`, `start_time_s` (shifts patterns and tariff via `set_pattern_start_time`), `pump_on`, `pump_speed`, `final_level_target` (default: start levels). Planning baselines use this.
- **State access for baselines**: `env.clone(**overrides)` builds an independent env with the same constructor args. Properties `time_s`, `step_index`, `tank_levels`, `pump_on`, `pump_speed`, `demand_scenario` and `final_level_target` expose the true state. Baselines read these, not the RL observation.
- **Observation** (`Dict`): `nodes (N,8)`, `edges (E,9)`, `edge_index (2,E)` with edges in `.inp` link direction, and `globals (5)`.
  - Feature meanings are in `NODE_FEATURES`, `EDGE_FEATURES` and `GLOBAL_FEATURES`.
  - Normalizations are relative to each network (pressure / pressure_max, flow / mean total demand, tank capacity / daily demand, elevation above the lowest node), so the policy can transfer between networks.
  - The pump nominal point is measured once at init with an all-pumps-on solve.
- **Action**: one value per pump in `env.pump_ids` order, which is also the order of edges with `is_pump=1`.
  - `onoff` → `MultiBinary`;
  - `speed` → `Box(0, speed_max)`; a value below `speed_min` means the pump is off.
- **Reward** = −(energy cost / `energy_ref` + weighted penalties). `energy_ref` = nominal power of all pumps × step × maximum tariff.
  - `info["cost"]` is the unweighted constraint violation, for PPO-Lagrangian.
  - `info` also carries the proposal's metrics and `epanet_warnings`. Warning code 1 = the solver did not converge, so that step is unreliable.
- **Configs**: `make_env(cfg.network, cfg.env)` builds the env from the Hydra groups `configs/network/*` and `configs/env/default.yaml`.
  - Pressure limits live in the network config, because they are network-specific. Net3 is 28–85 m with pumps on. Net1 is naturally 78–90 m and reaches 132 m when its tank is full, so its maximum is 120.
  - The tariff, demand noise and reward weights in `configs/env/default.yaml` are placeholders chosen without data. They do not come from the proposal.
- **Performance and training notes**:
  - Speed: one day (24 steps) on Net3 takes about 2–6 ms.
  - For an MLP with SB3, drop `edge_index` and use `VecNormalize`. Without this, PPO collapses to "all pumps on". With it, PPO beats random and all-on on Net3 after 200k steps.
  - Training on many networks of different sizes (GNN) needs its own PPO loop. SB3 cannot handle variable graph sizes.

### Baselines

`src/pump_scheduling/baselines/` holds level rules (`LevelRules`), 24 h MPC (`MPC`) and offline GA/NSGA-II (`OfflineGA`, pymoo). The hindsight MILP oracle from issue #2 is not implemented yet. The user-facing description is in `docs/baselines/`.

- Interface: `reset(env)` after `env.reset`, at the start of a day (offline methods plan the whole day here), `act(env)` each step, `close()`. `run_day` in `common.py` runs one test day and collects the protocol metrics.
- `PlanningModel` is an `env.clone` with demand noise and random initial levels switched off. It simulates a plan from a state given as reset `options` (`current_state(env)`). With the true demand it reproduces the real trajectory to about 1e-4 kWh.
- MPC and GA optimize the env reward. NSGA-II minimizes (energy cost, switches) with `info["cost"]` = 0 as a hard constraint, then picks the feasible schedule with the best reward. With objectives (energy, violations) it produced about 20 switches per day.
- MPC penalizes the tank-level drop at midnight when midnight falls inside its horizon. Without this it defers refilling to the cheap hours after midnight, and the evaluated day ends with low tanks.
- Level rules map each pump to a tank: `pump_tank` from the network config, else the nearest tank downstream of the pump (BFS over non-pump links).
- On Net3, an MPC decision takes about 0.3–0.4 s and GA/NSGA-II planning about 10 s per day.

### Configs (Hydra 1.3)

- `configs/train.yaml` and `configs/evaluate.yaml` compose the groups network, env, model, algo, curriculum, safety and baseline. `configs/baseline/*` are `_target_` configs built with `hydra.utils.instantiate` in `scripts/evaluate.py`. Model, algo, curriculum and safety are still placeholders that contain only `name:`.
- A network config may define `pump_tank` (pump id → tank id); baseline configs read it with `${oc.select:network.pump_tank,null}`.
- `version_base="1.3"` means Hydra does not change the working directory: relative paths, such as a `.inp` `source`, resolve from the directory the script is started in.

## Conventions

- Talk to the user in Polish. Code comments, docstrings, config comments and GitHub issues are in Polish.
- `docs/` holds Polish markdown docs for the team, one subfolder per area (so far `docs/baselines/`). When a feature changes, update its doc.
- Keep the src layout: new code goes into subpackages of `src/pump_scheduling/` (e.g. `models`, `baselines`, `generator`). `src/main.py` is a leftover from `uv init` and lies outside the package.
- `.gitignore` anchors the venv patterns to the root (`/env/`). `configs/env/` and `src/pump_scheduling/env/` are code, and an unanchored `env/` once dropped them from a commit.
- Development is on Windows, and the repo path contains a non-ASCII character (`wodociągownik`); some console output mangles it. Ripgrep-based search skips the gitignored `.venv`, so search installed packages from the shell instead.
