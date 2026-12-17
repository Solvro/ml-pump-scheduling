"""Trening polityki RL na jednej sieci (configs/train.yaml)."""

from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from pump_scheduling.rl import train


@hydra.main(version_base="1.3", config_path="../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    if cfg.model.name != "gnn" or cfg.algo.name != "ppo":
        raise NotImplementedError("Zaimplementowane jest tylko model=gnn z algo=ppo (MLP: issue #1)")
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    best = train(cfg, out_dir)
    print(f"Najlepszy checkpoint: {best}")
    print(f"Ocena na dobach testowych: uv run scripts/evaluate.py checkpoint={best.as_posix()}")


if __name__ == "__main__":
    main()
