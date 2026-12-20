"""Tiny metrics logger: JSONL on disk (always) + optional Weights & Biases."""
from __future__ import annotations

import json
import os
from typing import Any


class MetricsLogger:
    def __init__(self, output_dir: str, config: dict[str, Any], use_wandb: bool = False, project: str = ""):
        os.makedirs(output_dir, exist_ok=True)
        self.path = os.path.join(output_dir, "metrics.jsonl")
        self._f = open(self.path, "a", buffering=1)
        self.wandb = None
        if use_wandb:
            import wandb

            wandb.init(project=project, config=config, dir=output_dir)
            self.wandb = wandb

    def log(self, step: int, metrics: dict[str, Any]) -> None:
        self._f.write(json.dumps({"step": step, **metrics}) + "\n")
        if self.wandb is not None:
            self.wandb.log(metrics, step=step)

    def close(self) -> None:
        self._f.close()
        if self.wandb is not None:
            self.wandb.finish()
