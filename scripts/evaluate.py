#!/usr/bin/env python
"""Evaluate a base model or a saved LoRA adapter on the held-out split.

  python scripts/evaluate.py --task countdown                       # base model baseline
  python scripts/evaluate.py --task countdown --adapter runs/x/final
"""
import argparse
import json
import os
import sys

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # run without installing

from grpo.config import GRPOConfig
from grpo.evaluate import evaluate
from grpo.modeling import load_model_and_tokenizer
from grpo.tasks import get_task


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="countdown")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--prefill", default="<think>")
    ap.add_argument("--n-numbers", type=int, default=3)
    ap.add_argument("--max-number", type=int, default=25)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", default=None, help="write results JSON here")
    a = ap.parse_args()

    cfg = GRPOConfig(model_name=a.model, task=a.task, use_lora=False)
    model, tok, device = load_model_and_tokenizer(cfg)
    if a.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, a.adapter).to(device)
    task = get_task(a.task, a.prefill, a.n_numbers, a.max_number)
    res = evaluate(model, tok, task, task.load("test", a.n, 0), device, a.max_new_tokens, a.batch_size)
    print(json.dumps(res, indent=2))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump({"model": a.model, "adapter": a.adapter, "task": a.task, "n": a.n, **res}, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
