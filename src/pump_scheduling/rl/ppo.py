"""PPO dla polityki GNN (opis: docs/models/gnn_ppo.md).

Własna pętla w stylu CleanRL zamiast Stable-Baselines3: obserwacje są grafami, a później chcemy
trenować na wielu sieciach o różnych rozmiarach, czego SB3 nie obsługuje.

Względem podstawowego PPO:
- doby treningowe losujemy z tych samych typów co w benchmarku (randomizacja domeny, seedy rozłączne
  z testowymi), także z losowymi poziomami startowymi zbiorników;
- sygnał uczenia (``Objective``) nie musi być nagrodą środowiska: koszt energii + λ × naruszenia,
  ze stałym λ albo z λ dobieranym w trakcie (PPO-Lagrangian z regulatorem PID, Stooke i in. 2020);
- checkpoint wybieramy na dobach walidacyjnych z tych samych scenariuszy co benchmark (inne seedy)
  według hierarchii benchmarku: najpierw doby bez naruszeń, potem koszt skorygowany.
"""

from __future__ import annotations

import csv
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from pump_scheduling.baselines import DayRecorder, final_level_violation, step_violations
from pump_scheduling.benchmark.scenarios import Day, sample_training_day, validation_days
from pump_scheduling.env import (
    EDGE_FEATURES,
    GLOBAL_FEATURES,
    N_BASE_GLOBALS,
    NODE_FEATURES,
    PRIVILEGED_FEATURES,
    PumpSchedulingEnv,
    make_env,
)
from pump_scheduling.models import GNNActorCritic, batch_graphs

EPISODE_METRICS = ("energy_cost", "pressure_violations", "tank_violations", "switches")
VAL_METRICS = ("feasible", "adjusted_cost", "energy_cost", "pressure_violation_node_hours", "tank_violation_hours",
               "final_level_deficit_max", "switches", "reward")  # fmt: skip


class RunningMeanStd:
    """Średnia i wariancja liczone przyrostowo (do skalowania nagrody jak w VecNormalize)."""

    def __init__(self):
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4

    def update(self, x: np.ndarray) -> None:
        batch_mean, batch_var, n = float(np.mean(x)), float(np.var(x)), x.size
        delta, total = batch_mean - self.mean, self.count + n
        self.mean += delta * n / total
        self.var = (self.var * self.count + batch_var * n + delta**2 * self.count * n / total) / total
        self.count = total


class Objective:
    """Sygnał uczenia liczony z ``info`` środowiska.

    - ``type: env``: nagroda środowiska (ta sama, którą optymalizują MPC i GA);
    - ``type: penalty``: −(koszt energii + ``switch_weight`` × przełączenia na pompę + λ × koszt
      naruszeń), λ stałe;
    - ``type: lagrangian``: jak ``penalty``, ale λ dobiera regulator PID tak, żeby średnia liczba
      naruszeń na dobę zeszła do ``budget`` (Stooke i in. 2020, PPO-Lagrangian).

    Koszt naruszeń w kroku = liczba naruszeń + ``shaping`` × ich ciągła miara, która wskazuje
    kierunek poprawy. Każde z naruszeń liczy się jako 1:
    - krok z ciśnieniem poza zakresem w którymkolwiek węźle;
    - krok, po którym któryś zbiornik jest pusty lub pełny;
    - koniec doby z którymkolwiek zbiornikiem poniżej poziomu docelowego + ``final_margin``.
    Benchmark wymaga tylko poziomu docelowego (z tolerancją 1% zakresu), ale polityka zna popyt
    tylko z prognozy: z zapasem kończy dobę nad progiem także wtedy, gdy popyt okaże się wyższy.

    Sygnał dzieli się na część energii ``r`` = −(koszt energii + przełączenia) i koszt naruszeń
    ``c`` = liczba + ``shaping`` × miara; łącznie r − λ·c. Z osobnym krytykiem kosztu PPO liczy
    przewagi obu części osobno (``rl/ppo.py: train``).

    ``potential_shaping`` > 0 dodaje do ``r`` kształtowanie potencjałem (Ng i in. 1999):
    F = Φ(s') − Φ(s), Φ = waga × wartość wody w zbiornikach ponad poziom docelowy (ujemna poniżej),
    wyceniona kosztem dopompowania po najtańszej taryfie (w jednostkach ``energy_ref``), Φ = 0 na końcu
    doby. Przy gamma = 1 suma F w dobie wynosi −Φ(s0), więc optymalna polityka się nie zmienia, a skutek
    spadku poziomu widać od razu, nie dopiero o północy.
    """

    def __init__(self, cfg: Mapping[str, Any], env: PumpSchedulingEnv):
        self.type = cfg["type"]
        if self.type not in ("env", "penalty", "lagrangian"):
            raise ValueError("objective.type: env | penalty | lagrangian")
        self.switch_weight = float(cfg.get("switch_weight", 0.05))
        self.shaping = float(cfg.get("shaping", 10.0))
        self.final_margin = float(cfg.get("final_margin", 0.0))
        self.lam = float(cfg.get("lambda_init", 1.0))
        self.budget = float(cfg.get("budget", 0.0))
        self.kp, self.ki, self.kd = (float(cfg.get(k, 0.0)) for k in ("kp", "ki", "kd"))
        self.lambda_max = float(cfg.get("lambda_max", 100.0))
        self._integral, self._previous = self.lam, None
        self.n_pumps = len(env.pump_ids)
        self.tol = env.tank_bound_tol
        self.potential_weight = float(cfg.get("potential_shaping", 0.0))
        self._water_value = env.tank_refill_cost / env.energy_ref  # pełny zakres zbiornika w jednostkach energii

    def potential(self, levels: np.ndarray, target: np.ndarray, terminal: bool) -> float:
        """Φ(s): wartość wody w zbiornikach względem celu; 0 w stanie końcowym i przy wyłączonym kształtowaniu."""
        if terminal or not self.potential_weight:
            return 0.0
        return self.potential_weight * float((np.asarray(levels) - np.asarray(target)) @ self._water_value)

    def reward(
        self, env_reward: float, info: Mapping[str, Any], terminated: bool, target: np.ndarray
    ) -> tuple[float, float, float, float]:
        """(część energii r, koszt naruszeń c, liczba naruszeń wg celu, liczba wg benchmarku) w kroku.

        Sygnał uczenia to r − λ·c. ``target``: poziomy docelowe zbiorników na koniec doby
        (``env.final_level_target``). Kształtowanie potencjałem dodaje pętla treningu.
        """
        count, shaped = step_violations(info)
        benchmark = count
        if terminated:
            benchmark += float(info["final_level_deficit_max"] > self.tol)
            final_count, final_shaped = final_level_violation(info["tank_levels"], target, self.final_margin)
            count, shaped = count + final_count, shaped + final_shaped
        if self.type == "env":
            return env_reward, 0.0, count, benchmark
        energy = float(info["energy_cost_norm"]) + self.switch_weight * info["switches"] / self.n_pumps
        return -energy, count + self.shaping * shaped, count, benchmark

    def update(self, episode_violations: Sequence[float]) -> None:
        """Krok regulatora PID po iteracji; uchyb = średnia liczba naruszeń na dobę − ``budget``."""
        if self.type != "lagrangian" or not len(episode_violations):
            return
        jc = float(np.mean(episode_violations))
        error = jc - self.budget
        self._integral = max(0.0, self._integral + self.ki * error)
        derivative = max(0.0, jc - self._previous) if self._previous is not None else 0.0
        self._previous = jc
        self.lam = float(np.clip(self.kp * error + self._integral + self.kd * derivative, 0.0, self.lambda_max))


class PolicyController:
    """Wytrenowana polityka w interfejsie baseline'ów (``reset``, ``act``), np. dla ``run_day``."""

    def __init__(self, model: GNNActorCritic, deterministic: bool = True, device: str | torch.device = "cpu"):
        self.model, self.deterministic, self.device = model, deterministic, torch.device(device)

    def reset(self, env: PumpSchedulingEnv) -> None:
        if env.action_type != "onoff":
            raise NotImplementedError("Polityka GNN obsługuje na razie tylko action_type=onoff")

    @torch.no_grad()
    def act(self, env: PumpSchedulingEnv, obs: dict[str, np.ndarray]) -> np.ndarray:
        actions, _, _ = self.model.act(batch_graphs([obs], self.device), deterministic=self.deterministic)
        return actions.cpu().numpy().astype(np.float64)


def load_policy(path: str | Path, deterministic: bool = True, device: str = "cpu") -> PolicyController:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = GNNActorCritic(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return PolicyController(model, deterministic=deterministic, device=device)


def checkpoint_info(path: str | Path) -> dict[str, Any]:
    """Seed, sieć treningowa, kroki do tego checkpointu i czas całego treningu."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    cfg = checkpoint.get("cfg", {})
    train_time_s, total_steps = checkpoint.get("train_time_s"), checkpoint.get("steps")
    progress = Path(path).parent / "progress.csv"
    if progress.exists():  # cały przebieg: ostatni wiersz logu (kroki / kroki na sekundę)
        with open(progress, encoding="utf-8") as f:
            last = list(csv.DictReader(f))[-1]
        total_steps = int(last["steps"])
        train_time_s = total_steps / max(float(last["fps"]), 1e-9)
    return {
        "seed": cfg.get("seed"),
        "network": cfg.get("network", {}).get("name"),
        "steps": checkpoint.get("steps"),
        "total_steps": total_steps,
        "train_time_s": train_time_s,
    }


def _save(path: Path, model: GNNActorCritic, cfg: DictConfig, **extra: Any) -> None:
    torch.save(
        {"model": model.state_dict(), "model_config": model.config, "cfg": OmegaConf.to_container(cfg), **extra},
        path,
    )


def _split_actions(actions: torch.Tensor, pump_graph: torch.Tensor, n_graphs: int) -> list[np.ndarray]:
    counts = torch.bincount(pump_graph, minlength=n_graphs).cpu().numpy()
    return np.split(actions.cpu().numpy(), np.cumsum(counts)[:-1])


@torch.no_grad()
def evaluate_days(
    model: GNNActorCritic, envs: Sequence[PumpSchedulingEnv], days: Sequence[Day], device: torch.device
) -> list[dict[str, Any]]:
    """Metryki protokołu deterministycznej polityki na podanych dobach.

    Doby idą wsadowo (jedno środowisko na dobę, jedno przejście sieci przez wszystkie grafy naraz);
    metryki zbiera ten sam ``DayRecorder`` co ``run_day`` w benchmarku.
    """
    rows: list[dict[str, Any]] = []
    for lo in range(0, len(days), len(envs)):
        chunk = days[lo : lo + len(envs)]
        active = envs[: len(chunk)]
        obs = [env.reset(seed=day.seed, options=day.options)[0] for env, day in zip(active, chunk)]
        recorders = [DayRecorder(env) for env in active]
        done = False
        while not done:  # wszystkie doby mają tyle samo kroków
            batch = batch_graphs(obs, device)
            actions, _, _ = model.act(batch, deterministic=True)
            for i, action in enumerate(_split_actions(actions, batch.pump_graph, len(obs))):
                obs[i], reward, terminated, truncated, info = active[i].step(action)
                recorders[i].add(reward, info)
                done = terminated or truncated
        rows += [{"scenario": day.scenario, **rec.result()} for day, rec in zip(chunk, recorders)]
    return rows


def validation_summary(rows: Sequence[Mapping[str, Any]], env: PumpSchedulingEnv, cost_weight: float) -> dict[str, float]:
    """Średnie metryk walidacji i wynik do wyboru checkpointu.

    ``score`` = odsetek dób bez naruszeń − ``cost_weight`` × koszt skorygowany / (koszt doby ze
    wszystkimi pompami przy najwyższej cenie). Na Net3 koszt to ok. 45% tej wartości, więc przy
    ``cost_weight`` = 2 1 p.p. dób bez naruszeń waży tyle co ok. 1% kosztu: najpierw bezpieczeństwo, potem koszt.
    """
    out = {key: float(np.mean([row[key] for row in rows])) for key in VAL_METRICS}
    normal = [row["feasible"] for row in rows if row["scenario"] == "normal"]
    out["feasible_normal"] = float(np.mean(normal)) if normal else float("nan")
    out["score"] = out["feasible"] - cost_weight * out["adjusted_cost"] / (env.energy_ref * env.n_steps)
    return out


class _CsvLog:
    def __init__(self, path: Path):
        self.path, self.writer, self.file = path, None, None

    def write(self, row: dict[str, Any]) -> None:
        if self.writer is None:
            self.file = open(self.path, "w", newline="", encoding="utf-8")
            self.writer = csv.DictWriter(self.file, fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)
        self.file.flush()

    def close(self) -> None:
        if self.file is not None:
            self.file.close()


def train(cfg: DictConfig, out_dir: Path) -> Path:
    """Trening PPO na sieci z ``cfg.network``. Zapisuje ``progress.csv``, ``eval.csv``, ``best.pt`` i ``last.pt``."""
    algo = cfg.algo
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    day_rng = np.random.default_rng([cfg.seed, 7])  # osobny strumień do losowania dób treningowych
    if cfg.get("threads"):
        torch.set_num_threads(cfg.threads)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if cfg.device == "auto" else cfg.device)
    torch.backends.cuda.matmul.allow_tf32 = True  # mnożenia macierzy na rdzeniach tensorowych (ok. 2× szybsza aktualizacja)

    envs = [make_env(cfg.network, cfg.env) for _ in range(algo.n_envs)]
    if envs[0].action_type != "onoff":
        raise NotImplementedError("Polityka GNN obsługuje na razie tylko action_type=onoff")
    scenarios = OmegaConf.to_container(cfg.scenarios, resolve=True)
    mix = OmegaConf.to_container(algo.train_mix, resolve=True)
    tank_range = tuple(algo.tank_range)
    val_days = validation_days(scenarios, OmegaConf.to_container(algo.val.per_scenario), envs[0])
    val_envs = [make_env(cfg.network, cfg.env) for _ in range(min(len(val_days), algo.val.envs))]
    objective = Objective(OmegaConf.to_container(algo.objective, resolve=True), envs[0])

    model_cfg = {k: v for k, v in cfg.model.items() if k not in ("name", "forecast_profile", "privileged_critic")}
    global_dim = len(GLOBAL_FEATURES) if cfg.model.get("forecast_profile") else N_BASE_GLOBALS
    privileged_dim = len(PRIVILEGED_FEATURES) if cfg.model.get("privileged_critic") else 0
    model = GNNActorCritic(
        len(NODE_FEATURES), len(EDGE_FEATURES), global_dim, privileged_dim=privileged_dim, **model_cfg
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=algo.lr, eps=1e-5, fused=device.type == "cuda")
    n_values = model.n_values  # 1: jeden krytyk na sygnał r − λ·c; 2: osobno energia i naruszenia

    n_envs, n_steps = algo.n_envs, algo.n_steps
    batch_size = n_envs * n_steps
    minibatch_size = batch_size // algo.minibatches
    n_iterations = max(1, algo.total_steps // batch_size)
    ent_start, ent_end = algo.ent_coef, algo.get("ent_coef_end", algo.ent_coef)
    print(f"PPO + GNN na sieci {cfg.network.name}: {n_iterations} iteracji po {batch_size} kroków, "
          f"{sum(p.numel() for p in model.parameters())} parametrów, urządzenie {device}, "
          f"cel: {objective.type}, krytyki: {n_values}, informacja uprzywilejowana: {bool(privileged_dim)}, "
          f"walidacja: {len(val_days)} dób")  # fmt: skip

    def with_privileged(env: PumpSchedulingEnv, o: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if privileged_dim:  # tylko dla krytyka; aktor tego wektora nie czyta
            o["privileged"] = env.privileged_features()
        return o

    def new_day(env: PumpSchedulingEnv) -> dict[str, np.ndarray]:
        day = sample_training_day(scenarios, mix, env, day_rng, algo.random_tanks, tank_range)
        return with_privileged(env, env.reset(seed=day.seed, options=day.options)[0])

    obs = [new_day(env) for env in envs]
    phi = np.array([objective.potential(env.tank_levels, env.final_level_target, False) for env in envs])
    # Skale zwrotów do normalizacji (jak VecNormalize): jedna dla r − λ·c albo osobno dla r i c.
    ret_rms = [RunningMeanStd() for _ in range(n_values)]
    running_return = np.zeros((n_values, n_envs))
    keys = ("reward", "objective", "violations", "benchmark_violations", *EPISODE_METRICS)
    episode = [dict.fromkeys(keys, 0.0) for _ in range(n_envs)]
    progress, eval_log = _CsvLog(out_dir / "progress.csv"), _CsvLog(out_dir / "eval.csv")
    best_score, global_step, start = -np.inf, 0, time.perf_counter()

    try:
        for iteration in range(1, n_iterations + 1):
            frac = (iteration - 1) / n_iterations
            if algo.anneal_lr:
                optimizer.param_groups[0]["lr"] = algo.lr * (1.0 - frac)
            ent_coef = ent_start + (ent_end - ent_start) * frac

            # ---- zbieranie doświadczeń
            obs_buf, act_buf = [], []
            logp_buf, val_buf = np.zeros((n_steps, n_envs)), np.zeros((n_steps, n_envs, n_values))
            r_buf, c_buf, done_buf = np.zeros((n_steps, n_envs)), np.zeros((n_steps, n_envs)), np.zeros((n_steps, n_envs))
            finished: list[dict[str, float]] = []
            for t in range(n_steps):
                batch = batch_graphs(obs, device)
                with torch.no_grad():
                    actions, logp, values = model.act(batch)
                per_env = _split_actions(actions, batch.pump_graph, n_envs)
                obs_buf.append(obs)
                act_buf.append(per_env)
                logp_buf[t], val_buf[t] = logp.cpu().numpy(), values.cpu().numpy()

                next_obs = []
                for i, env in enumerate(envs):
                    o, env_reward, terminated, truncated, info = env.step(per_env[i])
                    done = terminated or truncated
                    r, c, violations, benchmark = objective.reward(env_reward, info, terminated, env.final_level_target)
                    phi_next = objective.potential(info["tank_levels"], env.final_level_target, done)
                    r += phi_next - phi[i]  # kształtowanie potencjałem (gamma = 1); 0 przy wyłączonym
                    phi[i] = phi_next
                    r_buf[t, i], c_buf[t, i], done_buf[t, i] = r, c, done
                    ep = episode[i]
                    ep["reward"] += env_reward
                    ep["objective"] += r - objective.lam * c
                    ep["violations"] += violations
                    ep["benchmark_violations"] += benchmark
                    for key in EPISODE_METRICS:
                        ep[key] += info[key]
                    if done:
                        ep.update(final_level_deficit_max=info["final_level_deficit_max"],
                                  feasible=float(ep["benchmark_violations"] == 0))  # fmt: skip
                        finished.append(ep)
                        episode[i] = dict.fromkeys(keys, 0.0)
                        o = new_day(env)
                        phi[i] = objective.potential(env.tank_levels, env.final_level_target, False)
                    else:
                        o = with_privileged(env, o)
                    next_obs.append(o)
                obs = next_obs
                global_step += n_envs

            # Sygnały głów krytyka: [r − λ·c] albo [r, c] (λ stałe w obrębie iteracji).
            signals = [r_buf - objective.lam * c_buf] if n_values == 1 else [r_buf, c_buf]
            # Skalowanie przez odchylenie zdyskontowanego zwrotu (jak VecNormalize), osobno dla każdej głowy.
            scales = np.ones(n_values)
            if algo.normalize_reward:
                for h, signal in enumerate(signals):
                    for t in range(n_steps):
                        running_return[h] = running_return[h] * algo.gamma + signal[t]
                        ret_rms[h].update(running_return[h])
                        running_return[h][done_buf[t] > 0] = 0.0
                    scales[h] = np.sqrt(ret_rms[h].var + 1e-8)
            rewards = np.stack([signal / scale for signal, scale in zip(signals, scales)], axis=-1)

            # ---- GAE dla każdej głowy (w jednostkach znormalizowanych)
            with torch.no_grad():
                next_value = model.values(batch_graphs(obs, device)).cpu().numpy()
            advantages = np.zeros_like(rewards)
            last = np.zeros((n_envs, n_values))
            for t in reversed(range(n_steps)):
                value_next = next_value if t == n_steps - 1 else val_buf[t + 1]
                not_done = (1.0 - done_buf[t])[:, None]
                delta = rewards[t] + algo.gamma * value_next * not_done - val_buf[t]
                last = delta + algo.gamma * algo.gae_lambda * not_done * last
                advantages[t] = last
            returns = advantages + val_buf
            if n_values == 1:
                policy_adv = advantages[..., 0]
            elif objective.type == "env":  # nagroda środowiska nie ma części naruszeń
                policy_adv = advantages[..., 0]
            else:  # przewaga w jednostkach sygnału: A_r − λ·A_c (PPO-Lagrangian z osobnym krytykiem kosztu)
                policy_adv = advantages[..., 0] * scales[0] - objective.lam * advantages[..., 1] * scales[1]

            # ---- aktualizacja
            flat_obs = [o for step in obs_buf for o in step]
            flat_act = [a for step in act_buf for a in step]
            b_logp = torch.as_tensor(logp_buf.reshape(-1), dtype=torch.float32, device=device)
            b_adv = torch.as_tensor(policy_adv.reshape(-1), dtype=torch.float32, device=device)
            b_ret = torch.as_tensor(returns.reshape(-1, n_values), dtype=torch.float32, device=device)
            stats: dict[str, list[float]] = {"pg_loss": [], "v_loss": [], "entropy": [], "approx_kl": [], "clipfrac": []}
            for _ in range(algo.epochs):
                perm = rng.permutation(batch_size)
                for lo in range(0, batch_size, minibatch_size):
                    idx = perm[lo : lo + minibatch_size]
                    mb = batch_graphs([flat_obs[i] for i in idx], device)
                    mb_act = torch.as_tensor(np.concatenate([flat_act[i] for i in idx]), dtype=torch.float32, device=device)
                    new_logp, entropy, new_values = model.evaluate(mb, mb_act)
                    log_ratio = new_logp - b_logp[idx]
                    ratio = log_ratio.exp()
                    adv = b_adv[idx]
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                    pg_loss = torch.max(-adv * ratio, -adv * ratio.clamp(1 - algo.clip, 1 + algo.clip)).mean()
                    # suma po głowach: każda głowa ma pełne vf_coef, jak jedyna głowa w wersji z jednym krytykiem
                    v_loss = 0.5 * ((new_values - b_ret[idx]) ** 2).sum(dim=-1).mean()
                    loss = pg_loss + algo.vf_coef * v_loss - ent_coef * entropy.mean()
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), algo.max_grad_norm)
                    optimizer.step()
                    with torch.no_grad():
                        stats["pg_loss"].append(pg_loss.item())
                        stats["v_loss"].append(v_loss.item())
                        stats["entropy"].append(entropy.mean().item())
                        stats["approx_kl"].append(((ratio - 1) - log_ratio).mean().item())
                        stats["clipfrac"].append(((ratio - 1).abs() > algo.clip).float().mean().item())
            objective.update([ep["violations"] for ep in finished])

            # ---- logi
            def explained(h: int) -> float:
                return float(1.0 - np.var(returns[..., h] - val_buf[..., h]) / (np.var(returns[..., h]) + 1e-8))

            row = {"iteration": iteration, "steps": global_step, "lr": optimizer.param_groups[0]["lr"]}
            for key in ("reward", "objective", "violations", "feasible", *EPISODE_METRICS, "final_level_deficit_max"):
                row[f"train_{key}"] = float(np.mean([ep[key] for ep in finished])) if finished else float("nan")
            row.update({key: float(np.mean(values)) for key, values in stats.items()})
            row.update(lam=objective.lam, ent_coef=ent_coef, explained_var=explained(0),
                       fps=global_step / (time.perf_counter() - start))  # fmt: skip
            if n_values == 2:
                row["explained_var_cost"] = explained(1)
            progress.write(row)

            if iteration % algo.eval_every == 0 or iteration == n_iterations:
                rows = evaluate_days(model, val_envs, val_days, device)
                metrics = validation_summary(rows, envs[0], algo.select_cost_weight)
                eval_log.write({"iteration": iteration, "steps": global_step, "lam": objective.lam, **metrics})
                elapsed = time.perf_counter() - start
                if metrics["score"] > best_score:
                    best_score = metrics["score"]
                    _save(out_dir / "best.pt", model, cfg, steps=global_step, eval=metrics, train_time_s=elapsed,
                          lam=objective.lam)  # fmt: skip
                _save(out_dir / "last.pt", model, cfg, steps=global_step, eval=metrics, train_time_s=elapsed,
                      lam=objective.lam)  # fmt: skip
                print(
                    f"[{global_step:>8d} kroków, {row['fps']:.0f}/s] trening: bez naruszeń {row['train_feasible']:.2f}, "
                    f"lambda {objective.lam:.2f} | walidacja: bez naruszeń {metrics['feasible']:.2f}, "
                    f"koszt skoryg. {metrics['adjusted_cost']:.0f}, ciśn. {metrics['pressure_violation_node_hours']:.1f} węzło-h, "
                    f"zbiorn. {metrics['tank_violation_hours']:.1f} h, spadek max {metrics['final_level_deficit_max']:.3f}, "
                    f"przełączenia {metrics['switches']:.1f}, wynik {metrics['score']:.3f}"
                )
    finally:
        progress.close()
        eval_log.close()
        for env in (*envs, *val_envs):
            env.close()
    return out_dir / "best.pt"
