"""Ocena baseline'u albo polityki RL na dobach testowych: metryki z protokołu dla każdej doby, średnia i odchylenie."""

import csv
from pathlib import Path

import hydra
import numpy as np
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig

from pump_scheduling.baselines import run_day
from pump_scheduling.env import make_env
from pump_scheduling.rl import load_policy

COLUMNS = {
    "reward": "nagroda",
    "energy_kwh": "energia [kWh]",
    "energy_cost": "koszt",
    "pressure_violations": "narusz. ciśn.",
    "tank_violations": "narusz. zbiorn.",
    "final_level_deficit": "spadek poziomów",
    "switches": "przełączenia",
    "unmet_demand_frac": "niedobór wody",
    "decision_ms": "decyzja [ms]",
    "plan_s": "plan [s]",
}


@hydra.main(version_base="1.3", config_path="../configs", config_name="evaluate")
def main(cfg: DictConfig) -> None:
    env = make_env(cfg.network, cfg.env)
    if cfg.checkpoint is not None:
        baseline = load_policy(cfg.checkpoint)  # polityka deterministyczna
        name = f"polityka {cfg.checkpoint}"
    else:
        baseline = instantiate(cfg.baseline)
        name = type(baseline).__name__
    print(f"{name} na sieci {cfg.network.name}, {cfg.days} dób (seedy od {cfg.seed})")
    print("doba | " + " | ".join(COLUMNS.values()))
    rows = []
    try:
        for day in range(cfg.days):
            row = run_day(env, baseline, seed=cfg.seed + day)
            rows.append({"day": day, "seed": cfg.seed + day, **row})
            print(f"{day:4d} | " + " | ".join(f"{row[k]:.3g}" for k in COLUMNS))
    finally:
        if hasattr(baseline, "close"):
            baseline.close()
        env.close()

    print("średnia ± odch. std:")
    for key, label in COLUMNS.items():
        values = np.array([r[key] for r in rows], dtype=float)
        print(f"  {label:16s} {values.mean():10.3f} ± {values.std():.3f}")
    out = Path(HydraConfig.get().runtime.output_dir) / "results.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wyniki: {out}")


if __name__ == "__main__":
    main()
