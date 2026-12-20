#!/usr/bin/env python
"""Train: python scripts/train.py --config configs/countdown_mac.yaml [--set key=value ...]"""
import argparse
import os
import sys

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # let unsupported MPS ops fall back to CPU

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # run without installing

from grpo.config import GRPOConfig
from grpo.modeling import load_model_and_tokenizer, make_reference
from grpo.tasks import get_task
from grpo.trainer import GRPOTrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VAL", help="override config values")
    args = ap.parse_args()
    cfg = GRPOConfig.from_yaml(args.config, args.set)
    model, tok, device = load_model_and_tokenizer(cfg)
    ref = make_reference(model, cfg.use_lora) if cfg.beta > 0 else None
    print(f"device={device}  task={cfg.task}  model={cfg.model_name}")
    task = get_task(cfg.task, cfg.prefill, cfg.countdown_n_numbers, cfg.countdown_max_number)
    GRPOTrainer(cfg, model, tok, task, device, ref).train()


if __name__ == "__main__":
    main()
