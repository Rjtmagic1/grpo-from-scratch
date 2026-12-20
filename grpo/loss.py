"""The GRPO objective, written out explicitly.

Notation (one prompt, a group of G sampled completions, token t of completion i):

    r_i        scalar reward of completion i (from a programmatic verifier)
    A_i        group-relative advantage = (r_i - mean_j r_j) / (std_j r_j + eps)
    rho_it     = pi_theta(o_it | ...) / pi_old(o_it | ...)       (importance ratio)
    L_it       = -min(rho_it * A_i,  clip(rho_it, 1-e_lo, 1+e_hi) * A_i)  + beta * KL_it
    KL_it      = exp(ref - logp) - (ref - logp) - 1               (Schulman's k3 estimator)

All tensors are laid out as (N, T) with N = B*G sequences; the G completions of a prompt
are *contiguous* rows. ``mask`` is 1 on real completion tokens (incl. the first EOS) and 0
on padding / anything after EOS.
"""
from __future__ import annotations

import torch

LOSS_TYPES = ("grpo", "dapo", "dr_grpo")


def group_advantages(
    rewards: torch.Tensor, group_size: int, scale_rewards: bool = True, eps: float = 1e-4
) -> torch.Tensor:
    """Group-relative advantages. ``rewards``: (B*G,) with contiguous groups -> (B*G,).

    A group whose rewards are all identical gets advantage exactly 0 (no learning signal),
    which is correct: nothing in that group is better than its siblings.
    """
    if rewards.numel() % group_size != 0:
        raise ValueError("number of rewards must be a multiple of group_size")
    r = rewards.float().view(-1, group_size)
    adv = r - r.mean(dim=1, keepdim=True)
    if scale_rewards:
        adv = adv / (r.std(dim=1, unbiased=False, keepdim=True) + eps)
    return adv.view(-1)


def kl_k3(logp: torch.Tensor, ref_logp: torch.Tensor) -> torch.Tensor:
    """Per-token k3 KL estimate: unbiased for KL(pi || ref) under samples from pi, always >= 0."""
    d = ref_logp - logp
    return torch.exp(d) - d - 1.0


def aggregate_loss(
    per_token: torch.Tensor,
    mask: torch.Tensor,
    loss_type: str = "grpo",
    num_seqs: int | None = None,
    num_tokens: float | None = None,
    max_len: int | None = None,
) -> torch.Tensor:
    """Reduce a (N, T) per-token loss to a scalar.

    The ``num_*`` arguments are the *global* normalisers; passing them lets several
    micro-batches be backpropagated separately and still sum to exactly the full-batch loss.

    grpo     per-sequence mean over tokens, then mean over sequences (original GRPO).
             Biased: long wrong answers are penalised less per token (length bias).
    dapo     sum over all tokens / total tokens (token-level; every token weighs the same).
    dr_grpo  sum / (num_seqs * max_len): constant normaliser, removes length bias (Dr. GRPO).
    """
    if loss_type not in LOSS_TYPES:
        raise ValueError(f"loss_type must be one of {LOSS_TYPES}")
    mask = mask.to(per_token.dtype)
    masked = per_token * mask
    n_seqs = per_token.shape[0] if num_seqs is None else num_seqs
    if loss_type == "grpo":
        per_seq = masked.sum(1) / mask.sum(1).clamp(min=1.0)
        return per_seq.sum() / n_seqs
    if loss_type == "dapo":
        denom = mask.sum().clamp(min=1.0) if num_tokens is None else num_tokens
        return masked.sum() / denom
    t = per_token.shape[1] if max_len is None else max_len
    return masked.sum() / (n_seqs * t)


def grpo_loss(
    logp: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    ref_logp: torch.Tensor | None = None,
    clip_eps: float = 0.2,
    clip_eps_high: float | None = None,
    beta: float = 0.0,
    loss_type: str = "grpo",
    **norm_kwargs,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Clipped surrogate + KL penalty. Returns (scalar loss, metrics).

    ``logp`` carries gradient; ``old_logp`` / ``ref_logp`` are treated as constants.
    ``advantages`` is (N,) and is broadcast across each sequence's tokens.
    """
    eps_hi = clip_eps if clip_eps_high is None else clip_eps_high
    adv = advantages.unsqueeze(1)  # (N, 1)

    ratio = torch.exp(logp - old_logp.detach())
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + eps_hi) * adv
    per_token = -torch.min(unclipped, clipped)

    kl = None
    if beta > 0.0:
        if ref_logp is None:
            raise ValueError("beta > 0 requires ref_logp")
        kl = kl_k3(logp, ref_logp.detach())
        per_token = per_token + beta * kl

    loss = aggregate_loss(per_token, mask, loss_type, **norm_kwargs)

    with torch.no_grad():
        m = mask.to(logp.dtype)
        n_tok = m.sum().clamp(min=1.0)
        was_clipped = ((adv > 0) & (ratio > 1 + eps_hi)) | ((adv < 0) & (ratio < 1 - clip_eps))
        metrics = {
            "ratio_mean": float((ratio * m).sum() / n_tok),
            "clip_frac": float((was_clipped.to(m.dtype) * m).sum() / n_tok),
        }
        if kl is not None:
            metrics["kl"] = float((kl * m).sum() / n_tok)
    return loss, metrics
