"""Experiment configuration (a plain dataclass, loadable from YAML + CLI overrides)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Optional

import yaml


@dataclass
class GRPOConfig:
    # --- model / task -------------------------------------------------------
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    task: str = "countdown"  # "countdown" | "gsm8k"
    seed: int = 0
    prefill: str = "<think>"  # text pre-filled into the assistant turn ("" disables)
    countdown_n_numbers: int = 3  # difficulty knobs for the countdown task
    countdown_max_number: int = 25
    device: str = "auto"  # "auto" | "cuda" | "mps" | "cpu"
    dtype: str = "auto"  # "auto" -> bf16 on CUDA, fp32 elsewhere
    use_lora: bool = True
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.0

    # --- sampling -------------------------------------------------------------
    steps: int = 200
    prompts_per_step: int = 8  # B: distinct prompts per optimisation step
    group_size: int = 8  # G: completions sampled per prompt
    max_new_tokens: int = 256
    temperature: float = 1.0  # sampling temp; log-probs are computed at the same temp

    # --- optimisation ---------------------------------------------------------
    lr: float = 2e-5
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    inner_epochs: int = 1  # >1 makes the PPO-style clipping actually matter
    micro_batch_size: int = 4  # sequences per forward/backward pass (memory knob)
    gradient_checkpointing: bool = False  # trade ~30% speed for much lower activation memory

    # --- GRPO objective -------------------------------------------------------
    beta: float = 0.04  # KL coefficient (0 disables the reference model entirely)
    clip_eps: float = 0.2
    clip_eps_high: Optional[float] = None  # DAPO "clip-higher"; None -> symmetric
    loss_type: str = "grpo"  # "grpo" | "dapo" | "dr_grpo" (see grpo/loss.py)
    scale_rewards: bool = True  # divide advantages by group std (False = Dr. GRPO)

    # --- eval / logging -------------------------------------------------------
    eval_every: int = 50
    eval_examples: int = 200
    eval_batch_size: int = 16
    log_every: int = 1
    save_every: int = 100
    output_dir: str = "runs/default"
    wandb: bool = False
    wandb_project: str = "grpo-from-scratch"

    @classmethod
    def from_yaml(cls, path: str, overrides: Optional[list[str]] = None) -> "GRPOConfig":
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        for item in overrides or []:
            key, _, val = item.partition("=")
            data[key.strip()] = yaml.safe_load(val)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GRPOConfig":
        valid = {f.name for f in fields(cls)}
        unknown = set(data) - valid
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
