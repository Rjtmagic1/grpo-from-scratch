#!/usr/bin/env python
"""Look at what the model actually generates, and the reward statistics GRPO would see.

  python scripts/inspect_samples.py --task countdown
  python scripts/inspect_samples.py --task countdown --adapter runs/x/final

Run this BEFORE training: if every sampled completion scores 0, GRPO has no signal.
"""
import argparse
import os
import sys

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch

from grpo.config import GRPOConfig
from grpo.evaluate import build_prompt
from grpo.modeling import load_model_and_tokenizer
from grpo.rollout import sample_completions, tokenize_prompts
from grpo.tasks import get_task


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="countdown")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--prefill", default="<think>")
    ap.add_argument("--n-numbers", type=int, default=3)
    ap.add_argument("--max-number", type=int, default=25)
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--show", type=int, default=3, help="how many full completions to print")
    a = ap.parse_args()

    cfg = GRPOConfig(model_name=a.model, task=a.task, use_lora=False)
    model, tok, device = load_model_and_tokenizer(cfg)
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter).to(device)
    model.eval()
    task = get_task(a.task, a.prefill, a.n_numbers, a.max_number)
    exs = task.load("train", a.prompts, 0)
    texts = [build_prompt(tok, task, e) for e in exs]
    print("=" * 30, "PROMPT 0 (exactly what the model sees)", "=" * 30)
    print(texts[0])

    ids, mask = tokenize_prompts(tok, texts, device)
    torch.manual_seed(0)
    rb = sample_completions(model, ids, mask, a.group_size, a.max_new_tokens, 1.0, tok.eos_token_id, tok.pad_token_id)
    comps = tok.batch_decode(rb.completion_ids, skip_special_tokens=True)
    res = [task.score_completion(c, exs[i // a.group_size]) for i, c in enumerate(comps)]
    n = len(res)
    trunc = (~(rb.completion_ids == tok.eos_token_id).any(1)).float().mean().item()
    r = torch.tensor([x.total for x in res]).view(-1, a.group_size)
    print("=" * 30, f"STATS over {n} samples at temperature 1.0", "=" * 30)
    print(f"correct        {sum(x.correct for x in res)/n:.3f}")
    print(f"format ok      {sum(x.format for x in res)/n:.3f}")
    print(f"mean reward    {r.mean():.3f}")
    print(f"truncated      {trunc:.3f}   (hit max_new_tokens without EOS)")
    print(f"mean length    {rb.completion_mask.sum(1).float().mean():.1f} tokens")
    print(f"groups with reward variance (usable signal): {(r.std(1) > 1e-8).float().mean():.3f}")
    for i in range(min(a.show, n)):
        print("=" * 30, f"COMPLETION {i}  reward={res[i].as_dict()}", "=" * 30)
        print(task.prefill + comps[i])


if __name__ == "__main__":
    main()
