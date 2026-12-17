"""PPO dla polityki GNN (opis: docs/models/gnn_ppo.md).

Własna pętla w stylu CleanRL zamiast Stable-Baselines3: obserwacje są grafami, a później chcemy
trenować na wielu sieciach o różnych rozmiarach, czego SB3 nie obsługuje.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from pump_scheduling.baselines import run_day
from pump_scheduling.env import EDGE_FEATURES, GLOBAL_FEATURES, NODE_FEATURES, PumpSchedulingEnv, make_env
from pump_scheduling.models import GNNActorCritic, batch_graphs

EPISODE_METRICS = ("energy_cost", "pressure_violations", "tank_violations", "switches")
EVAL_METRICS = ("reward", "energy_cost", "pressure_violations", "tank_violations", "final_level_deficit", "switches")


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


def _evaluate(env: PumpSchedulingEnv, model: GNNActorCritic, device: torch.device, seed: int, days: int) -> dict[str, float]:
    """Średnie metryki deterministycznej polityki na dobach walidacyjnych (seedy inne niż testowe)."""
    controller = PolicyController(model, deterministic=True, device=device)
    rows = [run_day(env, controller, seed=seed + day) for day in range(days)]
    return {key: float(np.mean([row[key] for row in rows])) for key in EVAL_METRICS}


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
    if cfg.get("threads"):
        torch.set_num_threads(cfg.threads)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if cfg.device == "auto" else cfg.device)

    envs = [make_env(cfg.network, cfg.env) for _ in range(algo.n_envs)]
    eval_env = make_env(cfg.network, cfg.env)
    if envs[0].action_type != "onoff":
        raise NotImplementedError("Polityka GNN obsługuje na razie tylko action_type=onoff")
    model_kwargs = {k: v for k, v in cfg.model.items() if k != "name"}
    model = GNNActorCritic(len(NODE_FEATURES), len(EDGE_FEATURES), len(GLOBAL_FEATURES), **model_kwargs).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=algo.lr, eps=1e-5)

    n_envs, n_steps = algo.n_envs, algo.n_steps
    batch_size = n_envs * n_steps
    minibatch_size = batch_size // algo.minibatches
    n_iterations = max(1, algo.total_steps // batch_size)
    print(f"PPO + GNN na sieci {cfg.network.name}: {n_iterations} iteracji po {batch_size} kroków, "
          f"{sum(p.numel() for p in model.parameters())} parametrów, urządzenie {device}")  # fmt: skip

    # Seedy treningowe od 10 000 w górę: nie pokrywają się z dobami walidacyjnymi ani testowymi.
    obs = [env.reset(seed=10_000 * (cfg.seed + 1) + i)[0] for i, env in enumerate(envs)]
    ret_rms, running_return = RunningMeanStd(), np.zeros(n_envs)
    episode = [dict.fromkeys(("reward", *EPISODE_METRICS), 0.0) for _ in range(n_envs)]
    progress, eval_log = _CsvLog(out_dir / "progress.csv"), _CsvLog(out_dir / "eval.csv")
    best_reward, global_step, start = -np.inf, 0, time.perf_counter()

    try:
        for iteration in range(1, n_iterations + 1):
            if algo.anneal_lr:
                optimizer.param_groups[0]["lr"] = algo.lr * (1.0 - (iteration - 1) / n_iterations)

            # ---- zbieranie doświadczeń
            obs_buf, act_buf = [], []
            logp_buf, val_buf = np.zeros((n_steps, n_envs)), np.zeros((n_steps, n_envs))
            rew_buf, done_buf = np.zeros((n_steps, n_envs)), np.zeros((n_steps, n_envs))
            finished: list[dict[str, float]] = []
            for t in range(n_steps):
                batch = batch_graphs(obs, device)
                with torch.no_grad():
                    actions, logp, value = model.act(batch)
                counts = torch.bincount(batch.pump_graph, minlength=n_envs).cpu().numpy()
                per_env = np.split(actions.cpu().numpy(), np.cumsum(counts)[:-1])
                obs_buf.append(obs)
                act_buf.append(per_env)
                logp_buf[t], val_buf[t] = logp.cpu().numpy(), value.cpu().numpy()

                next_obs = []
                for i, env in enumerate(envs):
                    o, reward, terminated, truncated, info = env.step(per_env[i])
                    rew_buf[t, i], done_buf[t, i] = reward, terminated or truncated
                    episode[i]["reward"] += reward
                    for key in EPISODE_METRICS:
                        episode[i][key] += info[key]
                    if terminated or truncated:
                        finished.append({**episode[i], "final_level_deficit": info["final_level_deficit"]})
                        episode[i] = dict.fromkeys(episode[i], 0.0)
                        o, _ = env.reset()
                    next_obs.append(o)
                obs = next_obs
                global_step += n_envs

            # Skalowanie nagrody przez odchylenie zdyskontowanego zwrotu (jak VecNormalize).
            if algo.normalize_reward:
                for t in range(n_steps):
                    running_return = running_return * algo.gamma + rew_buf[t]
                    ret_rms.update(running_return)
                    running_return[done_buf[t] > 0] = 0.0
                rewards = rew_buf / np.sqrt(ret_rms.var + 1e-8)
            else:
                rewards = rew_buf

            # ---- GAE
            with torch.no_grad():
                next_value = model.value(batch_graphs(obs, device)).cpu().numpy()
            advantages = np.zeros_like(rewards)
            last = np.zeros(n_envs)
            for t in reversed(range(n_steps)):
                value_next = next_value if t == n_steps - 1 else val_buf[t + 1]
                not_done = 1.0 - done_buf[t]
                delta = rewards[t] + algo.gamma * value_next * not_done - val_buf[t]
                last = delta + algo.gamma * algo.gae_lambda * not_done * last
                advantages[t] = last
            returns = advantages + val_buf

            # ---- aktualizacja
            flat_obs = [o for step in obs_buf for o in step]
            flat_act = [a for step in act_buf for a in step]
            b_logp = torch.as_tensor(logp_buf.reshape(-1), dtype=torch.float32, device=device)
            b_adv = torch.as_tensor(advantages.reshape(-1), dtype=torch.float32, device=device)
            b_ret = torch.as_tensor(returns.reshape(-1), dtype=torch.float32, device=device)
            stats: dict[str, list[float]] = {"pg_loss": [], "v_loss": [], "entropy": [], "approx_kl": [], "clipfrac": []}
            for _ in range(algo.epochs):
                perm = rng.permutation(batch_size)
                for lo in range(0, batch_size, minibatch_size):
                    idx = perm[lo : lo + minibatch_size]
                    mb = batch_graphs([flat_obs[i] for i in idx], device)
                    mb_act = torch.as_tensor(np.concatenate([flat_act[i] for i in idx]), dtype=torch.float32, device=device)
                    new_logp, entropy, new_value = model.evaluate(mb, mb_act)
                    log_ratio = new_logp - b_logp[idx]
                    ratio = log_ratio.exp()
                    adv = b_adv[idx]
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                    pg_loss = torch.max(-adv * ratio, -adv * ratio.clamp(1 - algo.clip, 1 + algo.clip)).mean()
                    v_loss = 0.5 * ((new_value - b_ret[idx]) ** 2).mean()
                    loss = pg_loss + algo.vf_coef * v_loss - algo.ent_coef * entropy.mean()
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

            # ---- logi
            explained_var = 1.0 - np.var(returns - val_buf) / (np.var(returns) + 1e-8)
            row = {"iteration": iteration, "steps": global_step, "lr": optimizer.param_groups[0]["lr"]}
            for key in ("reward", *EPISODE_METRICS, "final_level_deficit"):
                row[f"train_{key}"] = float(np.mean([ep[key] for ep in finished])) if finished else float("nan")
            row.update({key: float(np.mean(values)) for key, values in stats.items()})
            row.update(explained_var=float(explained_var), fps=global_step / (time.perf_counter() - start))
            progress.write(row)

            if iteration % algo.eval_every == 0 or iteration == n_iterations:
                metrics = _evaluate(eval_env, model, device, algo.eval_seed, algo.eval_days)
                eval_log.write({"iteration": iteration, "steps": global_step, **metrics})
                elapsed = time.perf_counter() - start
                if metrics["reward"] > best_reward:
                    best_reward = metrics["reward"]
                    _save(out_dir / "best.pt", model, cfg, steps=global_step, eval=metrics, train_time_s=elapsed)
                _save(out_dir / "last.pt", model, cfg, steps=global_step, eval=metrics, train_time_s=elapsed)
                print(
                    f"[{global_step:>8d} kroków, {row['fps']:.0f}/s] trening: nagroda {row['train_reward']:.2f} | "
                    f"walidacja: nagroda {metrics['reward']:.2f}, koszt {metrics['energy_cost']:.0f}, "
                    f"narusz. ciśn. {metrics['pressure_violations']:.1f}, zbiorn. {metrics['tank_violations']:.1f}, "
                    f"spadek poziomów {metrics['final_level_deficit']:.3f}, przełączenia {metrics['switches']:.1f}"
                )
    finally:
        progress.close()
        eval_log.close()
        for env in (*envs, eval_env):
            env.close()
    return out_dir / "best.pt"
