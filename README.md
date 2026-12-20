# grpo-from-scratch

A from-scratch implementation of **Group Relative Policy Optimization (GRPO)**, the RL algorithm behind
DeepSeek-R1-style reasoning training, written in plain PyTorch. Only the *model* comes from Hugging Face:
the objective, advantage estimation, rollout / log-prob bookkeeping, trainer, and verifiers are all in this
repo (no TRL, no RL library). It trains small LLMs (default: Qwen2.5-0.5B-Instruct + LoRA) on tasks with
**programmatically verifiable rewards**, so there is no reward model and no human labels.

## Project status (read this first)

| Component | Status |
|---|---|
| Loss, advantages, rollout, trainer, verifiers | Implemented |
| Unit + integration tests (40, CPU, ~15s) | Passing |
| End-to-end learning check on a tiny model | Passing: reward rises ~0.18 → ~1.0 for all three loss variants |
| LoRA with adapter-disabled reference policy | Implemented and tested on a tiny model |
| **Full training runs on Qwen2.5-0.5B (Countdown / GSM8K)** | **Not yet run. Results table below is empty on purpose** |
| Ablations | Scripted (`scripts/run_ablations.sh`), not yet run |

Hyperparameters in `configs/` are untuned starting points. I will not report numbers I have not measured.

## The algorithm

For each prompt `q`, sample a group of `G` completions `o_1..o_G` from the current policy and score each with
a verifier to get rewards `r_i`. Then:

```
A_i      = (r_i - mean(r)) / (std(r) + eps)                         group-relative advantage (no value network)
rho_it   = pi_theta(o_it | q, o_i,<t) / pi_old(o_it | q, o_i,<t)    importance ratio
L_it     = -min(rho_it * A_i, clip(rho_it, 1-e, 1+e) * A_i) + beta * KL_it
KL_it    = exp(ref - logp) - (ref - logp) - 1                       k3 estimator vs. a frozen reference policy
```

The group mean replaces PPO's learned value baseline; a completion is good if it beats its siblings. A group
where every completion gets the same reward has advantage 0 and contributes no gradient.

## What is implemented, and the design decisions that matter

| File | Contents |
|---|---|
| `grpo/loss.py` | Group advantages, clipped surrogate (optional asymmetric clip-higher), k3 KL, three loss normalisations |
| `grpo/rollout.py` | Left-padded batched sampling, EOS-aware completion masks, memory-lean log-prob computation |
| `grpo/trainer.py` | Full loop: sample → verify → advantages → old/ref log-probs → micro-batched updates → logging/eval/checkpoints |
| `grpo/tasks/` | Verifiable tasks: **Countdown** (procedural, exact-arithmetic AST verifier) and **GSM8K** |
| `grpo/evaluate.py` | Greedy pass@1 on a held-out split, with the pre-training baseline logged at step 0 |

Details that are easy to get silently wrong, and how they are handled here:

- **Sampler/trainer log-prob agreement.** Prompts are left-padded; HF `generate` derives `position_ids` from the
  attention mask, so the training forward pass must too. Sampling disables top-k/top-p so the policy being
  optimised is exactly `softmax(logits / T)`. A test compares the sampler's own scores to the trainer's recomputed
  log-probs under left padding; removing `position_ids` makes it fail.
- **EOS is part of the loss.** The mask includes the first EOS token (the model must learn *when to stop*) and
  excludes everything after it.
- **Loss aggregation is a real choice**, selectable via `loss_type`:
  `grpo` (per-sequence mean, original; has a length bias), `dapo` (token-level), `dr_grpo` (constant
  normaliser; combine with `scale_rewards: false` to match the Dr. GRPO paper's setup).
- **Micro-batching is exact.** Each micro-batch is normalised by *global* denominators, so summed micro-batch
  gradients equal the full-batch gradient (tested for all three loss types).
- **No extra reference model with LoRA.** The reference policy is the same network with the adapter disabled.
- **Safe verifiers.** Countdown answers are parsed with a restricted AST walker and evaluated with `Fraction`
  arithmetic: no `eval`, no float error, and each number must be used exactly once.

## Making a small model learn at all

A 0.5B model starts with ~0% on Countdown and rarely emits the required `<think>/<answer>` format. When *every*
sampled completion scores 0, all group advantages are 0 and the gradient is exactly zero: nothing can be learned.
I hit this on the first Colab run, so three standard mitigations are built in (all configurable and ablatable):

- **`prefill: "<think>"`**: the assistant turn starts inside the reasoning tag (the verifier sees prefill + completion).
- **Shaped reward**: small bonuses for the format, an `<answer>` block, and an expression that uses exactly the given numbers.
- **Easier default Countdown** (3 numbers ≤ 25; `countdown_n_numbers` / `countdown_max_number` to change).

`scripts/inspect_samples.py` prints real completions plus the fraction of groups with non-zero reward variance (the
usable-signal metric), and the trainer warns if 5 consecutive steps have no signal. Check it *before* a long run.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q                                         # ~15s on CPU, no GPU or downloads needed

python scripts/inspect_samples.py --task countdown   # look at real outputs + reward signal first
python scripts/evaluate.py --task countdown       # baseline accuracy of the untrained model
python scripts/train.py --config configs/countdown_mac.yaml        # Apple silicon (MPS)
python scripts/train.py --config configs/countdown_cuda.yaml       # 16-24GB CUDA GPU
python scripts/train.py --config configs/countdown_cuda.yaml --set beta=0 group_size=16
python scripts/plot.py runs/countdown_cuda --out docs/curves.png
bash scripts/run_ablations.sh                     # the full ablation suite
```

A Colab notebook is in `notebooks/colab_train.ipynb`.

## Verification

`tests/` covers the failure modes that make RL-for-LLM code wrong without crashing:

- advantages are zero-mean / unit-std per group and exactly 0 for identical rewards
- on-policy gradient equals `-A * grad(logp)`; ratio = 1 and KL = 0 at the first step
- clipping zeroes the gradient in exactly the four-quadrant cases PPO prescribes (and clip-higher widens the bound)
- masked (prompt / pad / post-EOS) tokens receive exactly zero gradient; the KL term pulls toward the reference
- sampler log-probs equal trainer log-probs under left padding; log-probs are invariant to the amount of padding
- verifier correctness, including rejection of malicious or malformed expressions
- **end-to-end:** on a tiny model and a toy task, reward climbs from ≈0.18 to ≈1.0 for `grpo`, `dapo` and
  `dr_grpo`, and also through the LoRA/adapter-reference path

I also mutation-tested the suite (dropping `position_ids`, flipping `min`→`max` in the clip, excluding EOS from the
mask) and confirmed the relevant tests fail each time.

![toy sanity check](docs/toy_sanity_check.png)
*Toy check on a tiny randomly-initialised GPT-2 and a character-level task. It validates that the pipeline
learns, not that it works on a real LLM.*

## Results

_To be filled in after the Qwen2.5-0.5B runs. Planned table:_

| Run | Held-out accuracy (greedy) | Format rate | Final KL |
|---|---|---|---|
| Base model (no training) | TBD | TBD | n/a |
| GRPO (default config) | TBD | TBD | TBD |

Planned ablations (see `scripts/run_ablations.sh`): KL coefficient, group size, loss normalisation
(GRPO vs DAPO vs Dr. GRPO), clip-higher, and multiple inner epochs.

## Limitations

- Sampling uses Hugging Face `generate`, which is slow; rollouts dominate step time. A vLLM backend with weight
  syncing is the obvious next step.
- Single-device only. LoRA by default; full fine-tuning works (`use_lora: false`) but needs more memory and keeps a
  frozen reference copy.
- Small models and short contexts; conclusions from 0.5B models may not transfer to larger ones.
- Reward shaping (format +0.10, `<answer>` tag +0.05, well-formed answer +0.10; max 0.25 vs 1.0 for a correct answer)
  can be gamed or distort learning. Its effect, and the `<think>` prefill, are worth ablating.

## Development note

This project was built with substantial AI assistance (Claude), with the tests above serving as the correctness
check. `docs/NOTES.md` is a guided walk-through of the code and the concepts behind it.

## References

- Shao et al., *DeepSeekMath* (2024), the GRPO algorithm
- DeepSeek-AI, *DeepSeek-R1* (2025)
- Liu et al., *Understanding R1-Zero-Like Training* (Dr. GRPO, 2025)
- Yu et al., *DAPO* (2025)
- Schulman et al., *Proximal Policy Optimization* (2017); Schulman, *Approximating KL Divergence* (k3 estimator)
