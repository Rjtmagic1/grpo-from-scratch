# Study notes: understanding this codebase

Work through these in order. For each, close the file and try to re-derive or re-write it from memory,
then diff against the repo. The goal is to be able to explain every line of `loss.py` and `rollout.py` at a whiteboard.

## 1. Policy gradient intuition (`loss.py`)
- REINFORCE: `grad J = E[ A * grad log pi(a) ]`. Raise the probability of actions with positive advantage.
- Why subtract a baseline? Variance reduction without changing the expected gradient.
- GRPO's trick: the baseline is the **mean reward of the other samples for the same prompt**. No critic network.
- Why divide by std? Normalises scale across prompts of different difficulty. Dr. GRPO argues this biases
  learning toward very easy / very hard prompts: see `scale_rewards`.

Self-check: What happens to the gradient if all G rewards are equal? (`test_identical_rewards_give_zero_advantage`)

## 2. PPO-style clipping (`grpo_loss`)
- `rho = pi_new / pi_old`. Clip stops a single batch from moving the policy too far.
- Why `min(unclipped, clipped)`? It is a pessimistic bound: clipping only removes the *incentive* to move further
  in the favourable direction. Work through the four sign/ratio cases in `test_clipping_gradient_behaviour`.
- With `inner_epochs: 1`, `rho == 1` exactly and clipping never triggers. It matters only when you reuse a batch.

Self-check: when A<0 and rho>1+eps, why is gradient *not* zero?

## 3. The KL penalty
- Keeps the policy near the reference (the starting model). Prevents collapse and reward hacking drift.
- k3 estimator `exp(d) - d - 1` with `d = ref_logp - logp`: unbiased for KL(pi||ref) under samples from pi,
  always non-negative, low variance.
- `beta = 0` removes the reference model entirely. Compare it in the ablations.

## 4. Rollouts and log-prob bookkeeping (`rollout.py`): where bugs live
- Why left-pad prompts? So the generated tokens align on the right and the completion slice is `[:, -C:]`.
- Why pass `position_ids` explicitly? Otherwise left-padded rows see shifted positions, and train/sample log-probs disagree.
- Why `logit[token] - logsumexp(logits)` instead of `log_softmax(...)`? Memory: avoids an (N, T, V) tensor (V≈150k).
- Why is the first EOS included in the mask?

Self-check: delete `position_ids` from `compute_logprobs` and see which tests fail, then explain why.

## 5. Loss normalisation (`aggregate_loss`)
- `grpo`: mean per sequence then mean over sequences → short sequences' tokens get a larger weight (length bias).
- `dapo`: all tokens weigh the same. `dr_grpo`: divide by a constant.
- Experiment to run: does the average completion length behave differently across the three? (This is a headline ablation.)

## 6. The trainer (`trainer.py`)
- Trace one `train_step()`. Where is each tensor produced, and does it carry gradients?
- Why is the policy in `eval()` for sampling and `train()` for the update?
- Why global normalisers for micro-batches? (`test_microbatch_losses_sum_to_full_batch`)

## Questions to be ready for
1. Why does GRPO not need a value function, and what do you give up?
2. What is the failure mode when most groups have zero reward variance? How would you fix it (curriculum, dynamic sampling)?
3. How could the format reward be exploited by the policy?
4. Why might completion length blow up during training, and which loss type mitigates it?
5. What changes if you go off-policy (`inner_epochs > 1`) or use stale rollouts from a vLLM server?
6. How would you extend this to multi-GPU?

## Suggested learning order for the ablations
Run `base`, then `no_kl` and `dr_grpo`. Look at: reward, held-out accuracy, KL, completion length, entropy, clip fraction.
Write what you observed *and what surprised you* in this file. That becomes your README "findings" section.
