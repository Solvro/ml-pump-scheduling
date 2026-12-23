# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Goal: an exploratory research project. We test several approaches to **pump scheduling in water distribution networks (WDN) with RL and GNNs** and find out what works and what does not. Building one specific agent is not the goal. Examples of approaches: an MLP policy on a single network, a GNN policy on many networks, zero-shot transfer to unseen networks, curriculum and safety techniques. The proposal's GNN agent with zero-shot transfer is the most ambitious direction, not a fixed deliverable. Keep the environment, configs and evaluation generic, so that approaches can be swapped and compared on the same protocol and against the same baselines.

The problem: minimize the daily pump energy cost under a time-of-use tariff while respecting constraints. The key lever is filling tanks at night, when power is cheap, and supplying the network from them by day. Comparison points: cost gap to a MILP/MPC oracle, constraint violations, decision time, per-network tuning effort. A possible side product: a public pump-scheduling benchmark (Gymnasium env + fixed protocol).

Constraints: node pressure within limits (proposal: ≥20–30 m, ≤60–80 m), tank levels within [min, max] and end-of-day level ≥ start level, limited pump switches. Water quality is optional.

The full proposal (Polish) is `.local/Projekt GNN + RL do sterowania pompami w sieciach wodociągowych.docx`. `.local/` is gitignored and holds context material for Claude only; teammates do not have it. Read it when a task touches project direction. There is no pandoc: extract `word/document.xml` with Python `zipfile`. It contains one diagram, `word/media/image1.png`.

The most extensive approach in the proposal is this training loop (the proposal's diagram): network generator (ACCEL, edits networks with high regret) → EPANET simulator stepped hour by hour → GNN policy (PPO/SAC, per-pump action head with shared weights, critic = global graph pooling) → safety filter (action masking + fallback to tank-level rules) → simulator. Regret is computed against a MILP oracle schedule.

Roadmap = GitHub issues in `Solvro/ml-pump-scheduling` (renamed from `RL-GNN-in-pump-scheduling`; the old URL redirects):
- #1 MLP policy (PPO) on one network;
- #2 baselines: tank-level rules, hindsight MILP oracle, 24 h MPC, GA/NSGA-II;
- #3 network generator;
- #4 GNN policy trained on generated networks, zero-shot test;
- #5 documentation;
- #7 unified metrics and benchmarking protocol.

Evaluation protocol from the proposal:
- at least 5 training seeds and at least 30 test days, including extreme days and failure scenarios (pump failure, fire, leak);
- all methods get the same demand information;
- some networks are held out for zero-shot testing only;
- the hydraulic mode (PDD) is identical for all methods, and built-in `.inp` controls are removed.

Metrics: energy cost, % gap to MILP, pressure violations (node-hours), tank and end-of-day violations, pump switches per day, decision time (ms), deployment effort on a new network.

## Commands

- `uv sync`: install. Python 3.13. The package `src/pump_scheduling` is built with `uv_build` (`module-name` in `pyproject.toml`). On Windows, `[tool.uv.sources]` pulls torch from the PyTorch CUDA 13.2 index; elsewhere torch comes from PyPI.
- `uv add <pkg>`: add a dependency. Use uv, not pip.
- `uv run python -c "from pump_scheduling.env import PumpSchedulingEnv; ..."`: quick manual check of the environment.
- `uv run scripts/train.py [seed=N] [algo.total_steps=...]`: train the GNN policy with PPO (`configs/train.yaml`). Writes `progress.csv`, `eval.csv`, `best.pt` and `last.pt` to the Hydra output dir. `-m seed=0,1,2,3,4` gives the protocol's 5 training seeds.
- `uv run scripts/evaluate.py checkpoint=<path>/best.pt` or `baseline=<rules|mpc|ga|nsga2>`: the simple quality check of one method, `pump_scheduling.benchmark.evaluate` (`benchmark/evaluate.py`): the benchmark's scenario days (90 per network) and metrics, no comparisons, no oracle. Prints a per-scenario summary (feasible days with bootstrap CI, violations, adjusted cost, switches, decision time) and writes `results.csv` (days) and `summary.csv` to `outputs/<date>/<time>/`. `split=validation` uses the RL validation seeds (same days as training validation; use it for tuning), `days_limit=N` / `only=[normal,fire]` shorten it, `workers=N` parallelizes slow baselines (decision times become less exact). Gives the same per-day numbers as the full benchmark. Hydra overrides as usual (`network=net1`, `baseline.forecast=forecast`, `-m baseline=ga,nsga2`).
- `uv run scripts/benchmark.py [publish=docs/benchmark/results.md]`: the full comparison benchmark from issue #7 (`configs/benchmark.yaml`): all methods × networks × scenarios, then `results.csv`, `summary.csv`, `paired.csv`, `report.md` and `meta.json` in `outputs/benchmark/<name>/`. Run it from the repo root (relative paths). It resumes: finished jobs (`jobs/*.csv`) are skipped unless `overwrite=true` or their `fingerprint` (method/env/network/scenario config, checkpoint, `RESULTS_VERSION` in `benchmark/runner.py`) differs, so adding a method computes only that method. Bump `RESULTS_VERSION` when a code change alters results under the same config. `name=smoke days_limit=1` is a quick check; `report_only=true` rebuilds the report; `timing.days=0` skips the timing pass. Do not run it while training: CPU contention distorts decision times.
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
  - `getnodevalues_numpy` / `getlinkvalues_numpy` (epanet-plus 0.3.3) leak their result buffer on every call (≈ 8 B per element). In training and in MPC/GA, which simulate thousands of days, that grew to tens of GB and crashed runs. The env reads through the list versions (`_node_values`, `_link_values` in `pump_env.py`; results are bit-identical). Do not use the `_numpy` getters in loops.

### Environment `PumpSchedulingEnv`

The environment is in `src/pump_scheduling/env/`.

- **Network preparation** (`network.py`):
  - the network comes from a WNTR library name or a `.inp` path;
  - `prepare_network` removes controls, rules and pump speed patterns, sets PDD, sets duration = horizon, and sets the hydraulic and report step = decision step;
  - each env instance writes its own SI/LPS `.inp` to a temp dir, so EPANET reports m, L/s and kW. `close()` deletes it.
- **One step = one decision** (1 h by default); one episode = one day.
  - The action is applied before `runH` at the current time, so it takes effect immediately.
  - An inner `runH`/`nextH` loop runs until the next decision time. EPANET may insert sub-steps (tank fills or empties, pattern changes).
  - Energy is integrated as kW × dt and priced per sub-step with the mean hourly tariff over it, split at hour boundaries because EPANET does not cut sub-steps at tariff changes (`info["price"]` is the price at the step start). Pressures are taken as min and max over sub-steps at demand junctions (base demand > 0).
  - The tank level is the EN_PRESSURE of the tank node, read after `nextH`.
- **Reset**:
  - samples a demand scenario: a global multiplier via `EN_DEMANDMULT` and per-node multipliers on all demand categories via `setbasedemand`;
  - optionally samples random initial tank levels;
  - then runs `initH` and a probe `runH` at t=0 with the `.inp` pump statuses to build the first observation.
  - `options` can start the episode from a given state instead: `demand_scenario`, `tank_levels`, `start_time_s` (shifts patterns and tariff via `set_pattern_start_time`), `pump_on`, `pump_speed`, `final_level_target` (default: start levels). Planning baselines use this.
  - Benchmark options: `episode_scale` (overrides the sampled global multiplier without changing the RNG order), `demand_forecast`, `events`.
  - The daily demand forecast (`env.demand_forecast`) is drawn once per reset: global and per-node multipliers × (1 + N(0, `forecast_noise_std`)). The RL observation feature `demand_forecast` and MPC with `forecast: forecast` both use it, so they share the same demand information.
- **Events** (`options["events"]`, hours from the episode's midnight, active in every decision step that overlaps `[start_h, end_h)`, so a non-integer hour activates the whole step; `env.event_active(event, t_abs)` is the one rule, used by the env, the observation and `current_state`): `pump_outage` masks the pump off (`env.pump_available` = the coming step, same as the `available` feature); `fire` adds a demand category with the constant pattern `__events` whose base demand is set so the flow is `flow_lps` regardless of multipliers; `leak` sets the `EN_EMITTER` coefficient. Read `EN_EMITTERFLOW` only at nodes with an active emitter: it returns garbage for emitter 0. The epanet-plus `getdemandindex` wrapper is broken; the env uses `getnumdemands` instead.
- **State access for baselines**: `env.clone(**overrides)` builds an independent env with the same constructor args. Properties `time_s`, `step_index`, `tank_levels`, `pump_on`, `pump_speed`, `demand_scenario`, `demand_forecast`, `events`, `pump_available` and `final_level_target` expose the true state. Baselines read these, not the RL observation. `current_state(env, demand="perfect"|"forecast", events="hindsight"|"known")` packs them as reset `options`; `"known"` keeps only active events and assumes they last until the end of the horizon.
- **Observation** (`Dict`): `nodes (N,10)`, `edges (E,10)`, `edge_index (2,E)` with edges in `.inp` link direction, `globals (55)` (7 base + 48 profile) and `action_mask (P)`.
  - Feature meanings are in `NODE_FEATURES`, `EDGE_FEATURES` and `GLOBAL_FEATURES`.
  - The RL policy gets the same information class as MPC with `forecast: forecast` and `events="known"`: `tank_target` (final-level target), `event_demand` (extra outflow of an active fire or leak), pump `available` (outage in the current step), `forecast_scale` (forecast global multiplier) and `forecast_rest` (forecast demand until the end of the day). Changing the feature lists breaks old checkpoints (input sizes are stored in `model_config`), except appending to `GLOBAL_FEATURES`: the encoder takes the first `global_dim` globals, so checkpoints with `global_dim = N_BASE_GLOBALS` (7) still load.
  - `GLOBAL_FEATURES` ends with a 24-step profile (`demand_ahead_*` forecast network demand, `price_ahead_*` tariff, 0 after midnight); the model uses it only with `model.forecast_profile: true`.
  - `action_mask` (per pump, for the coming step): 0 forced off (outage), -1 free.
  - `env.privileged_features()` (`PRIVILEGED_FEATURES`: true demand, its 24-step profile, remaining outage, fire and leak) is for the critic in training only, never for the actor.
  - Most normalizations are relative to each network (pressure / pressure_max, flow / mean total demand, tank capacity / daily demand, demand / max node demand), so the policy can transfer between networks. Some scales are absolute: elevation above the lowest node / 100 m, pipe length [km], diameter [m], pump head / 100 m. A possible factor in the failed Net1 zero-shot, not verified.
  - Pressures and flows come from the last hydraulic solve of the finished step (start of its last sub-step, under that step's action, usually 1 h before the observation time); tank levels are at the end of the step. The state at the end of the step under the new action cannot exist before the action is chosen.
  - The pump nominal point is measured once at init with an all-pumps-on solve.
- **Action**: one value per pump in `env.pump_ids` order, which is also the order of edges with `is_pump=1`.
  - `onoff` → `MultiBinary`;
  - `speed` → `Box(0, speed_max)`; a value below `speed_min` means the pump is off.
- **Reward** = −(energy cost / `energy_ref` + weighted penalties). `energy_ref` = nominal power of all pumps × step × maximum tariff.
  - `info["cost"]` is the unweighted constraint violation, for PPO-Lagrangian.
  - `info` also carries the proposal's metrics and `epanet_warnings`. Warning code 1 = the solver did not converge, so that step is unreliable.
  - Last step only: `final_volume_deficit_m3` and `refill_cost` = missing volume × nominal kWh/m³ of all pumps × cheapest tariff, which feeds the benchmark's adjusted cost.
- **Configs**: `make_env(cfg.network, cfg.env)` builds the env from the Hydra groups `configs/network/*` and `configs/env/default.yaml`.
  - Pressure limits live in the network config, because they are network-specific. Net3 is 28–85 m with pumps on. Net1 is naturally 78–90 m and reaches 132 m when its tank is full, so its maximum is 120.
  - The tariff, demand noise and reward weights in `configs/env/default.yaml` are placeholders chosen without data. They do not come from the proposal.
- **Performance and training notes**:
  - Speed: one day (24 steps) on Net3 takes about 2–6 ms.
  - For an MLP with SB3, drop `edge_index` and use `VecNormalize`. Without this, PPO collapses to "all pumps on". With it, PPO beats random and all-on on Net3 after 200k steps.
  - Training on many networks of different sizes (GNN) needs its own PPO loop. SB3 cannot handle variable graph sizes.

### Baselines

`src/pump_scheduling/baselines/` holds level rules (`LevelRules`), 24 h MPC (`MPC`) and offline GA/NSGA-II (`OfflineGA`, pymoo). The hindsight MILP oracle from issue #2 is not implemented yet. The user-facing description is in `docs/baselines/`.

- Interface: `reset(env)` after `env.reset`, at the start of a day (offline methods plan the whole day here), `act(env, obs)` each step (baselines ignore `obs`, RL policies use it), `close()`. `run_day` in `common.py` runs one test day; the protocol metrics are computed by `DayRecorder`, which RL validation also uses (batched days), so training-time validation and the benchmark measure the same thing.
- `PlanningModel` is an `env.clone` with demand noise and random initial levels switched off. It simulates a plan from a state given as reset `options` (`current_state(env)`). With the true demand it reproduces the real trajectory to about 1e-4 kWh.
- MPC and GA optimize the env reward; MPC with `objective: violations` optimizes the PPO objective instead (same helpers `step_violations` / `final_level_violation` in `common.py`; benchmark method `mpc_forecast_v`). With it MPC reaches only 21% violation-free days on Net3 (GNN 58%): coordinate descent cannot find the hourly on/off pattern of pump 335 that fills tanks without exceeding 80 m, and on pump-outage days it collapses (126 node-h of pressure violations). On Net1 it helps (88%). NSGA-II minimizes (energy cost, switches) with `info["cost"]` = 0 as a hard constraint, then picks the feasible schedule with the best reward. With objectives (energy, violations) it produced about 20 switches per day.
- MPC penalizes the tank-level drop at midnight when midnight falls inside its horizon. Without this it defers refilling to the cheap hours after midnight, and the evaluated day ends with low tanks.
- Level rules map each pump to a tank: `pump_tank` from the network config, else the nearest tank downstream of the pump (BFS over non-pump links).
- On Net3, an MPC decision takes about 0.3–0.4 s and GA/NSGA-II planning about 10 s per day.
- MPC `forecast: perfect | forecast`. Online methods see events only once they happen (`events="known"`); GA/NSGA-II plan in hindsight.

### GNN policy and PPO

The design rationale and literature are in `docs/research/gnn_rl.md`; the user-facing description and results are in `docs/models/gnn_ppo.md`.

- `models/gnn.py`: `batch_graphs` merges observations into one disjoint graph (works for graphs of different sizes, no PyTorch Geometric). Each `.inp` link becomes two directed edges; the reverse one has its flow negated and an extra `reverse=1` feature.
- `GNNActorCritic`: Graph Network blocks (edge → node → global updates, residual + LayerNorm). The global vector matters: on Net3 pumps are 6–25 hops from tanks (graph diameter 30). Actor = one MLP shared by all pumps on `[pump edge, its two nodes, global]` → Bernoulli logit. Pumps forced by `action_mask` (outage) get the forced action and are left out of the log-prob and entropy (the env forces them anyway); the published checkpoints were trained before this masking. Critic = separate encoder (`share_encoder: false`) + MLP on global and pooled nodes (+ `PRIVILEGED_FEATURES` with `model.privileged_critic`); `model.cost_critic` adds a second value head for the violation cost. On/off actions only.
- `rl/ppo.py`: CleanRL-style PPO (no SB3). GAE with `gamma=1` (a day is a finite episode), reward scaled by running return std. `PolicyController` wraps a model in the baseline interface; `load_policy` builds it from a checkpoint (with `lam`, the final λ, and the training objective weights).
  - The signal is split into energy r = -(energy + switches) and violation cost c; one critic learns r - λc, or with `cost_critic` the advantage is A_r - λA_c with a separate return normalization per head. `algo.objective.potential_shaping` adds F = Φ(s') - Φ(s) to r, Φ = weight × value of tank water above target (cheapest-tariff refill cost), Φ = 0 at midnight.
  - Extensions are opt-in (defaults reproduce the published model); `configs/experiment/pipeline_v2.yaml` enables all four (benchmark method `gnn_ppo_v2`, checkpoints `outputs/gnn_ppo_v2_net3/seed*`). On Net3 validation (1 seed) none of them changed the result beyond noise (experiments 001, 002); the full 5-seed test is pending. Minimum pump run/stop times and a decision-time rollout were tried and removed (002: fewer switches but fewer feasible days; rollout on the forecast model 38% vs 56% feasible).
  - Training days are sampled from the benchmark scenario types (`algo.train_mix`, `sample_training_day`, seeds ≥ 1e6) plus random start tank levels (`random_tanks`).
  - `Objective` (`algo.objective`): `env` = env reward; `penalty` = energy + switch cost + λ × (violation count + `shaping` × continuous violation); `lagrangian` = same with λ from a PID controller (Stooke et al. 2020) driving violations per day to `budget`. A violation is a step with any pressure violation, a step with an empty/full tank, or a day ending below target + `final_margin`.
  - Validation every `eval_every` iterations on `validation_days` (benchmark scenarios, seeds = test seeds + 50 000), batched. `best.pt` maximizes `score` = feasible rate − `select_cost_weight` × adjusted cost / (`energy_ref` × steps), i.e. the benchmark hierarchy (safety first, then cost).
- Tuning findings (`docs/models/gnn_ppo.md#strojenie`): the objective is what matters. With the env reward only ~5% of days are violation-free (the final-level penalty is cheaper than the energy saved); with per-violation penalties ~58% (validation; NSGA-II 66% at the same cost, MPC with the same forecast 15%). A fixed λ oscillates; the PID Lagrangian is stable. Hidden 128, 6 layers, `mean_max`, lr, GAE λ, entropy annealing, shaping and the final margin all land within noise of each other; every configuration fails on the same days (the end-of-day level of tank 2 on Net3).
- Speed: training is ~600 env steps/s alone on the RTX 4070 Ti (64 envs; env stepping ~0.5 ms/step in Python, update ~50 ms per 384-graph minibatch, bound by dispatch overhead). Parallel runs scale until GPU memory runs out: 4 runs ≈ 330 steps/s each, 5 runs ≈ 230 steps/s each (~10 GB). Past 12 GB WDDM spills to system RAM and everything slows ~5×. The GN block computes the first edge-MLP layer as a sum of projected node/global vectors (same math as concatenation, 33% less memory); `index_select` instead of fancy indexing, TF32 and fused Adam are on.
- Benchmark results (`docs/benchmark/results.md`, 5 seeds, 90 days per network, checkpoints in `outputs/gnn_ppo_net3/seed*`): on Net3 58% ± 3 of days are violation-free (NSGA-II with hindsight 62%, MPC with the same forecast 10%; the previous env-reward version 5%) at adjusted cost 5085 (NSGA-II 4972, MPC 4624; +461 vs MPC paired), 3.7 ms per decision versus 383 ms. Weak spots: pump outage and leak days, ~14 switches/day (pump 335 toggled every 1–2 h). Zero-shot on Net1 still fails (40% feasible, +47% gap, worse than level rules). Older checkpoints (incompatible obs) are in `outputs/gnn_ppo_net3_v1`, `_v2`.

### Benchmark (issue #7)

`src/pump_scheduling/benchmark/`; docs: `docs/benchmark/README.md` (metrics, hierarchy, protocol) and `docs/benchmark/results.md` (published report).

- `scenarios.py`: test-day sets with disjoint seed ranges (normal 1000+, high/low demand, low tanks, pump outage, fire, leak from 2000 to 7000), defined in `configs/scenarios/benchmark.yaml` (Hydra group `scenarios`, composed by both `benchmark.yaml` and `train.yaml`). Event details come from a separate RNG seeded with the day seed, so every method gets identical days. `validation_days` (seeds + 50 000) and `sample_training_day` (seeds ≥ 1 000 000) reuse the same specs for RL training.
- `runner.py`: one job = method × checkpoint × network × scenario, run in a `ProcessPoolExecutor`; RL checkpoints run on CPU with 1 torch thread. `zero_shot` = checkpoint network ≠ test network (`checkpoint_info`). Timing is a separate sequential pass.
- `report.py`: oracle per day = cheapest feasible `adjusted_cost` among `oracle: true` methods (GA, NSGA-II until the MILP exists); `gap_pct` against it. Seed-averaged day level, bootstrap 95% CIs over days, seed std, paired comparisons against `reference` (`mpc_forecast`, same information as RL).
- `metrics.py`: the metric catalog in priority order (safety → cost → wear → deployment). There is deliberately no single weighted score.
- `run_day` (baselines/common.py) also returns `feasible`, `adjusted_cost`, node- and tank-hours, `min_pressure_m`, `peak_power_kw`, `max_pump_switches`, `unmet_demand_frac` (volume-weighted) and decision-time p95/max.

### Configs (Hydra 1.3)

- `configs/train.yaml` and `configs/evaluate.yaml` compose the groups network, env, model, algo, scenarios, curriculum, safety and baseline. `configs/baseline/*` are `_target_` configs built with `hydra.utils.instantiate` in `scripts/evaluate.py`. `model/gnn` and `algo/ppo` are read by `scripts/train.py`. `model/mlp` (issue #1) and curriculum are placeholders; `safety/none` says no safety filter exists yet (the proposal's action masking + rule fallback is not implemented).
- A network config may define `pump_tank` (pump id → tank id); baseline configs read it with `${oc.select:network.pump_tank,null}`.
- `version_base="1.3"` means Hydra does not change the working directory: relative paths, such as a `.inp` `source`, resolve from the directory the script is started in.

## Agents and workflows

Shared Claude Code setup lives in `.claude/` (agents, skills, hooks, settings); the human-facing description and setup for a new machine are in `AGENTS.md`. Subagents start without this conversation, so pass them the plan, paths and decisions. Do small, single-file changes yourself: a cold subagent costs more than it saves.

A request to review the repo covers `.claude/` (hooks, agent and skill prompts, `settings.json`) and `AGENTS.md` as well as the code: they decide how agents work here. `AGENTS.md` is not loaded automatically; it is the human-facing copy, so keep it in sync when `.claude/` changes.

- `implementer` (Sonnet): a planned change that spans several files or touches env semantics. Never let it choose the method.
- `reviewer` (Opus, fresh context, read-only): after a non-trivial change in `src/` or `configs/`, and as the second opinion on plans, derivations (e.g. MILP) and conclusions before acting on them. Confirmed findings go back to the same `implementer` via SendMessage.
- `results-analyst` (Opus, read-only): any claim that one method beats another, and summaries of benchmark output.
- `researcher` (Opus): literature before a new method; edits only `docs/research/`.
- Broad code search: the built-in Explore agent with `model: haiku`.
- Skills: `/experiment <hypothesis>`, `/bench [smoke]`, `/issue <n>` (user-invoked only).

Rules:
- Before proposing or running an experiment, read `docs/experiments/README.md`. Every experiment, including failed ones, gets an entry there.
- The team works on different machines. Ask before starting a training run on this one (state the detected hardware and estimated time); that one approval covers the pilot and the 5 seeds.
- Long jobs run in the main conversation with `run_in_background`, not in a subagent. Read training logs through `.claude/skills/experiment/digest.py`, not as raw CSV.
- `results-analyst` and `researcher` do not load this file (`omitClaudeMd`). When a rule they rely on changes (metrics, protocol, rejected alternatives), update their prompts in `.claude/agents/`.
- Hooks (`.claude/hooks/guard.py`) block benchmark and training from overlapping, warn about `*_numpy` getters and `*_FEATURES` changes, and remind about `docs/`.

## Conventions

- Talk to the user in Polish. Code comments, docstrings, config comments and GitHub issues are in Polish.
- `docs/` holds Polish markdown docs for the team, one subfolder per area (`baselines/`, `benchmark/`, `experiments/`, `models/`, `research/`). When a feature changes, update its doc.
- Keep the src layout: new code goes into subpackages of `src/pump_scheduling/` (e.g. `models`, `baselines`, `generator`). `src/main.py` is a leftover from `uv init` and lies outside the package.
- `.gitignore` anchors the venv patterns to the root (`/env/`). `configs/env/` and `src/pump_scheduling/env/` are code, and an unanchored `env/` once dropped them from a commit.
- Development is on Windows and Linux. On the Windows machine the repo path contains a non-ASCII character (`wodociągownik`); some console output mangles it. Ripgrep-based search skips the gitignored `.venv`, so search installed packages from the shell instead.
