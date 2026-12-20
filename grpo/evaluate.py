"""Held-out evaluation: pass@1 under greedy decoding (deterministic, comparable across runs)."""
from __future__ import annotations

from typing import Any

import torch

from .rollout import sample_completions, tokenize_prompts
from .tasks.base import Task


def format_prompt(tokenizer, messages: list[dict[str, str]]) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return "\n".join(m["content"] for m in messages) + "\n"  # plain-LM fallback


def build_prompt(tokenizer, task: Task, example: dict[str, Any]) -> str:
    """Chat-templated prompt plus the task's assistant-turn prefill."""
    return format_prompt(tokenizer, task.messages(example)) + task.prefill


@torch.no_grad()
def evaluate(
    model,
    tokenizer,
    task: Task,
    examples: list[dict[str, Any]],
    device,
    max_new_tokens: int,
    batch_size: int = 16,
    eos_token_id=None,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    eos = tokenizer.eos_token_id if eos_token_id is None else eos_token_id
    correct = fmt = length = 0.0
    for i in range(0, len(examples), batch_size):
        chunk = examples[i : i + batch_size]
        texts = [build_prompt(tokenizer, task, ex) for ex in chunk]
        ids, mask = tokenize_prompts(tokenizer, texts, device)
        rb = sample_completions(
            model, ids, mask, 1, max_new_tokens, 1.0, eos, tokenizer.pad_token_id, do_sample=False
        )
        decoded = tokenizer.batch_decode(rb.completion_ids, skip_special_tokens=True)
        for ex, text in zip(chunk, decoded):
            r = task.score_completion(text, ex)
            correct += r.correct
            fmt += r.format
        length += rb.completion_mask.sum().item()
    n = len(examples)
    if was_training:
        model.train()
    return {"accuracy": correct / n, "format_rate": fmt / n, "mean_completion_len": length / n}
