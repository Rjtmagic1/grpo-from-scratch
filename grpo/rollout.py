"""Sampling completions and computing per-token log-probabilities.

Two places where RL-for-LLM implementations quietly go wrong are handled explicitly here:

1. **Padding / positions.** Prompts are *left*-padded so completions line up on the right.
   HF ``generate`` derives ``position_ids`` from the attention mask; the training forward
   pass must do the same, otherwise log-probs computed for training differ from those the
   sampler actually used (silently breaking the importance ratio).
2. **Sampler/trainer agreement.** We sample with top-k/top-p disabled and the same
   temperature that we divide the logits by when scoring, so the policy being optimised is
   exactly the distribution being sampled from. ``tests/test_rollout.py`` verifies it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F


@dataclass
class RolloutBatch:
    input_ids: torch.Tensor  # (N, P + C) prompt followed by completion
    attention_mask: torch.Tensor  # (N, P + C) 1 for real tokens (prompt pads are 0)
    prompt_len: int  # P (padded prompt length)
    completion_ids: torch.Tensor  # (N, C)
    completion_mask: torch.Tensor  # (N, C) 1 up to and including first EOS
    group_size: int

    @property
    def num_completion_tokens(self) -> int:
        return self.completion_ids.shape[1]


def tokenize_prompts(tokenizer, prompt_texts: Sequence[str], device) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-padded batch encoding. Chat templates already contain special tokens."""
    tokenizer.padding_side = "left"
    enc = tokenizer(list(prompt_texts), return_tensors="pt", padding=True, add_special_tokens=False)
    return enc["input_ids"].to(device), enc["attention_mask"].to(device)


def as_eos_list(eos_token_id) -> list[int]:
    if eos_token_id is None:
        return []
    return [eos_token_id] if isinstance(eos_token_id, int) else list(eos_token_id)


def build_completion_mask(completion_ids: torch.Tensor, eos_ids: Sequence[int]) -> torch.Tensor:
    """1 for every token up to and *including* the first EOS; 0 afterwards.

    Including the EOS token matters: the model must be rewarded/penalised for *deciding to
    stop*, otherwise it never learns to terminate.
    """
    if len(eos_ids) == 0:
        return torch.ones_like(completion_ids)
    is_eos = torch.isin(completion_ids, torch.tensor(list(eos_ids), device=completion_ids.device)).long()
    eos_before = is_eos.cumsum(dim=1) - is_eos  # number of EOS strictly before position t
    return (eos_before == 0).long()


def position_ids_from_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    return (attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0)


@torch.no_grad()
def sample_completions(
    model,
    prompt_ids: torch.Tensor,
    prompt_mask: torch.Tensor,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    eos_token_id,
    pad_token_id: int,
    do_sample: bool = True,
) -> RolloutBatch:
    """Sample ``group_size`` completions per prompt (contiguous groups)."""
    ids = prompt_ids.repeat_interleave(group_size, dim=0)
    mask = prompt_mask.repeat_interleave(group_size, dim=0)
    eos_ids = as_eos_list(eos_token_id)
    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        eos_token_id=eos_ids or None,
        pad_token_id=pad_token_id,
        do_sample=do_sample,
    )
    if do_sample:
        # top_k=0 / top_p=1 so the sampling distribution is exactly softmax(logits / T).
        gen_kwargs.update(temperature=temperature, top_k=0, top_p=1.0)
    else:
        gen_kwargs.update(temperature=None, top_k=None, top_p=None)
    out = model.generate(input_ids=ids, attention_mask=mask, **gen_kwargs)
    P = ids.shape[1]
    completion = out[:, P:]
    comp_mask = build_completion_mask(completion, eos_ids)
    # Anything after the first EOS is padding by construction; make it the pad token.
    completion = torch.where(comp_mask.bool(), completion, torch.full_like(completion, pad_token_id))
    full_ids = torch.cat([ids, completion], dim=1)
    full_mask = torch.cat([mask, comp_mask], dim=1)
    return RolloutBatch(full_ids, full_mask, P, completion, comp_mask, group_size)


def _forward_logits(model, input_ids, attention_mask, C):
    """Logits for the last C+1 positions only (prompt positions are never needed).

    Skipping the prompt's vocab projection is a large memory saving (V ~ 150k). Models that
    don't support ``logits_to_keep`` fall back to slicing the full output.
    """
    kwargs = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids_from_mask(attention_mask),
        use_cache=False,
    )
    try:
        return model(**kwargs, logits_to_keep=C + 1).logits
    except TypeError:
        return model(**kwargs).logits[:, -C - 1 :, :]


def compute_logprobs(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    num_completion_tokens: int,
    temperature: float = 1.0,
    return_entropy: bool = False,
):
    """Per-token log pi(token | prefix) for the last ``num_completion_tokens`` positions.

    Uses ``logit[token] - logsumexp(logits)`` rather than materialising a full
    (N, T, V) log-softmax tensor.  Returns (N, C) log-probs (and optional (N, C) entropy).
    """
    C = num_completion_tokens
    logits = _forward_logits(model, input_ids, attention_mask, C)[:, :-1, :]  # predict tokens -C..-1
    logits = logits.float()
    if temperature != 1.0:
        logits = logits / temperature
    targets = input_ids[:, -C:]
    lse = torch.logsumexp(logits, dim=-1)
    tok_logit = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    logp = tok_logit - lse
    if not return_entropy:
        return logp
    with torch.no_grad():
        probs = F.softmax(logits, dim=-1)
        entropy = lse - (probs * logits).sum(-1)
    return logp, entropy
