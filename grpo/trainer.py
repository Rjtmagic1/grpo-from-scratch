"""The GRPO training loop.

One optimisation step:

    1. sample B prompts, generate G completions each            (no grad, policy in eval mode)
    2. verify each completion -> scalar reward                   (programmatic, no reward model)
    3. group-normalise rewards -> advantages                     (loss.group_advantages)
    4. score completions under the sampling policy (old_logp) and the reference policy (ref_logp)
    5. for `inner_epochs` passes: shuffle, micro-batch, backprop the clipped objective
    6. one clipped-gradient optimiser step
"""
from __future__ import annotations

import os
import random
import time
from typing import Any

import numpy as np
import torch

from .config import GRPOConfig
from .evaluate import build_prompt, evaluate
from .logging_utils import MetricsLogger
from .loss import group_advantages, grpo_loss
from .rollout import RolloutBatch, compute_logprobs, sample_completions, tokenize_prompts
from .tasks.base import Task


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class PromptSampler:
    """Infinite shuffled stream of examples (reshuffles each epoch)."""

    def __init__(self, examples: list[dict[str, Any]], seed: int):
        self.examples = examples
        self.rng = random.Random(seed)
        self._order: list[int] = []

    def next(self, n: int) -> list[dict[str, Any]]:
        out = []
        for _ in range(n):
            if not self._order:
                self._order = list(range(len(self.examples)))
                self.rng.shuffle(self._order)
            out.append(self.examples[self._order.pop()])
        return out


class GRPOTrainer:
    def __init__(self, cfg: GRPOConfig, model, tokenizer, task: Task, device, ref_model=None,
                 train_examples=None, eval_examples=None):
        self.cfg, self.model, self.tok, self.task, self.device = cfg, model, tokenizer, task, device
        self.ref_model = ref_model
        self.uses_adapter_ref = cfg.use_lora and cfg.beta > 0
        self.eos = tokenizer.eos_token_id
        set_seed(cfg.seed)
        self.train_examples = train_examples or task.load("train", max(cfg.steps * cfg.prompts_per_step, 64), cfg.seed)
        self.eval_examples = eval_examples if eval_examples is not None else task.load("test", cfg.eval_examples, cfg.seed)
        self.sampler = PromptSampler(self.train_examples, cfg.seed)
        params = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.params = params
        self.logger = MetricsLogger(cfg.output_dir, cfg.to_dict(), cfg.wandb, cfg.wandb_project)

    # ------------------------------------------------------------------ helpers
    def _score(self, rb: RolloutBatch, which: str, return_entropy: bool = False):
        """Log-probs of rb under the current policy or the reference policy, in micro-batches."""
        cfg, C = self.cfg, rb.num_completion_tokens
        logps, ents = [], []
        N = rb.input_ids.shape[0]
        for i in range(0, N, cfg.micro_batch_size):
            sl = slice(i, i + cfg.micro_batch_size)
            ids, am = rb.input_ids[sl], rb.attention_mask[sl]
            if which == "ref" and self.uses_adapter_ref:
                with self.model.disable_adapter():
                    out = compute_logprobs(self.model, ids, am, C, cfg.temperature, return_entropy)
            elif which == "ref":
                out = compute_logprobs(self.ref_model, ids, am, C, cfg.temperature, return_entropy)
            else:
                out = compute_logprobs(self.model, ids, am, C, cfg.temperature, return_entropy)
            if return_entropy:
                logps.append(out[0]); ents.append(out[1])
            else:
                logps.append(out)
        logp = torch.cat(logps)
        return (logp, torch.cat(ents)) if return_entropy else logp

    def _rewards(self, rb: RolloutBatch, examples: list[dict[str, Any]]):
        G = self.cfg.group_size
        texts = self.tok.batch_decode(rb.completion_ids, skip_special_tokens=True)
        results = [self.task.score_completion(t, examples[i // G]) for i, t in enumerate(texts)]
        total = torch.tensor([r.total for r in results], device=self.device)
        correct = torch.tensor([r.correct for r in results], device=self.device)
        fmt = torch.tensor([r.format for r in results], device=self.device)
        return total, correct, fmt, texts

    # ------------------------------------------------------------------ one step
    def train_step(self) -> dict[str, float]:
        cfg = self.cfg
        t0 = time.time()
        examples = self.sampler.next(cfg.prompts_per_step)
        prompt_texts = [build_prompt(self.tok, self.task, ex) for ex in examples]
        p_ids, p_mask = tokenize_prompts(self.tok, prompt_texts, self.device)

        self.model.eval()  # no dropout while sampling / computing old log-probs
        rb = sample_completions(
            self.model, p_ids, p_mask, cfg.group_size, cfg.max_new_tokens, cfg.temperature,
            self.eos, self.tok.pad_token_id,
        )
        t_gen = time.time() - t0

        rewards, correct, fmt, _ = self._rewards(rb, examples)
        adv = group_advantages(rewards, cfg.group_size, cfg.scale_rewards)

        with torch.no_grad():
            old_logp, entropy = self._score(rb, "policy", return_entropy=True)
            ref_logp = self._score(rb, "ref") if cfg.beta > 0 else None

        # Global normalisers so micro-batch losses sum to the full-batch loss exactly.
        N = rb.input_ids.shape[0]
        mask = rb.completion_mask
        norm = dict(num_seqs=N, num_tokens=float(mask.sum().clamp(min=1)), max_len=mask.shape[1])

        self.model.train()
        stats: dict[str, list[float]] = {"kl": [], "clip_frac": [], "ratio_mean": []}
        total_loss = 0.0
        for _ in range(cfg.inner_epochs):
            perm = torch.randperm(N, device=self.device)
            self.optimizer.zero_grad(set_to_none=True)
            for i in range(0, N, cfg.micro_batch_size):
                idx = perm[i : i + cfg.micro_batch_size]
                logp = compute_logprobs(
                    self.model, rb.input_ids[idx], rb.attention_mask[idx],
                    rb.num_completion_tokens, cfg.temperature,
                )
                loss, m = grpo_loss(
                    logp, old_logp[idx], adv[idx], mask[idx],
                    ref_logp=None if ref_logp is None else ref_logp[idx],
                    clip_eps=cfg.clip_eps, clip_eps_high=cfg.clip_eps_high,
                    beta=cfg.beta, loss_type=cfg.loss_type, **norm,
                )
                loss.backward()
                total_loss += loss.item()
                for k, v in m.items():
                    stats[k].append(v)
            grad_norm = torch.nn.utils.clip_grad_norm_(self.params, cfg.max_grad_norm)
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

        r = rewards.view(-1, cfg.group_size)
        lens = mask.sum(1).float()
        mean = lambda xs: float(np.mean(xs)) if xs else 0.0  # noqa: E731
        return {
            "loss": total_loss / cfg.inner_epochs,
            "reward": rewards.mean().item(),
            "accuracy": correct.mean().item(),
            "format_rate": fmt.mean().item(),
            "reward_std_in_group": r.std(1, unbiased=False).mean().item(),
            "frac_groups_no_signal": (r.std(1, unbiased=False) < 1e-8).float().mean().item(),
            "completion_len": lens.mean().item(),
            "frac_truncated": (~(rb.completion_ids == self.eos).any(1)).float().mean().item(),
            "entropy": float((entropy * mask).sum() / mask.sum().clamp(min=1)),
            "grad_norm": float(grad_norm),
            "kl": mean(stats["kl"]),
            "clip_frac": mean(stats["clip_frac"]),
            "ratio_mean": mean(stats["ratio_mean"]),
            "time_gen_s": t_gen,
            "time_step_s": time.time() - t0,
        }

    # ------------------------------------------------------------------ loop
    def run_eval(self, step: int) -> dict[str, float]:
        res = evaluate(self.model, self.tok, self.task, self.eval_examples, self.device,
                       self.cfg.max_new_tokens, self.cfg.eval_batch_size, self.eos)
        res = {f"eval/{k}": v for k, v in res.items()}
        self.logger.log(step, res)
        print(f"[eval step {step}] " + "  ".join(f"{k}={v:.4f}" for k, v in res.items()), flush=True)
        return res

    def save(self, tag: str) -> None:
        path = os.path.join(self.cfg.output_dir, tag)
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)

    def train(self) -> None:
        cfg = self.cfg
        os.makedirs(cfg.output_dir, exist_ok=True)
        if cfg.eval_every > 0:
            self.run_eval(0)  # baseline BEFORE any update: everything is compared to this
        dead_steps = 0
        for step in range(1, cfg.steps + 1):
            metrics = self.train_step()
            dead_steps = dead_steps + 1 if metrics["frac_groups_no_signal"] > 0.999 else 0
            if dead_steps == 5:
                print("WARNING: 5 consecutive steps where every group had identical rewards -> zero gradient. "
                      "The model never produces rewarded behaviour; run scripts/inspect_samples.py and "
                      "consider an easier task, prefill, or reward shaping.", flush=True)
            if step % cfg.log_every == 0:
                self.logger.log(step, metrics)
                print(f"step {step:4d} | reward {metrics['reward']:.3f} acc {metrics['accuracy']:.3f} "
                      f"len {metrics['completion_len']:.0f} kl {metrics['kl']:.4f} "
                      f"ent {metrics['entropy']:.2f} | {metrics['time_step_s']:.1f}s", flush=True)
            if cfg.eval_every > 0 and step % cfg.eval_every == 0:
                self.run_eval(step)
            if cfg.save_every > 0 and step % cfg.save_every == 0:
                self.save(f"checkpoint-{step}")
        if cfg.eval_every > 0 and cfg.steps % cfg.eval_every != 0:
            self.run_eval(cfg.steps)
        self.save("final")
        self.logger.close()
