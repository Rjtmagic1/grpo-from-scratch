import math

import pytest
import torch

from grpo.loss import aggregate_loss, group_advantages, grpo_loss, kl_k3


def test_advantages_zero_mean_unit_std_per_group():
    r = torch.tensor([1.0, 0.0, 0.0, 1.0, 5.0, 1.0, 2.0, 0.0])
    a = group_advantages(r, 4).view(2, 4)
    assert torch.allclose(a.mean(1), torch.zeros(2), atol=1e-6)
    assert torch.allclose(a.std(1, unbiased=False), torch.ones(2), atol=1e-3)


def test_identical_rewards_give_zero_advantage():
    a = group_advantages(torch.tensor([1.0] * 4 + [0.0] * 4), 4)
    assert torch.all(a == 0)


def test_dr_grpo_does_not_scale_by_std():
    r = torch.tensor([3.0, 1.0, 0.0, 0.0])
    a = group_advantages(r, 4, scale_rewards=False)
    assert torch.allclose(a, r - r.mean())


def test_groups_are_contiguous_and_independent():
    r = torch.tensor([1.0, 0.0, 100.0, 0.0])
    a = group_advantages(r, 2)
    # each pair normalised on its own -> (+1, -1) both times despite wildly different scales
    assert torch.allclose(a, torch.tensor([1.0, -1.0, 1.0, -1.0]), atol=1e-3)


def test_kl_k3_zero_when_equal_nonnegative_and_matches_formula():
    lp = torch.randn(3, 5) - 2
    assert torch.allclose(kl_k3(lp, lp), torch.zeros(3, 5))
    ref = torch.randn(3, 5) - 2
    k = kl_k3(lp, ref)
    assert (k >= 0).all()
    d = ref - lp
    assert torch.allclose(k, d.exp() - d - 1)


def test_on_policy_gradient_equals_advantage_weighted_logprob_gradient():
    """At rho = 1 (no clipping active) the surrogate's gradient is -A * grad(logp)."""
    torch.manual_seed(0)
    logp = (torch.randn(4, 6) - 2).requires_grad_(True)
    adv = torch.tensor([1.0, -0.5, 0.3, -0.8])
    mask = torch.ones(4, 6)
    loss, m = grpo_loss(logp, logp.detach().clone(), adv, mask, loss_type="dapo")
    loss.backward()
    expected = -adv.unsqueeze(1) * mask / mask.sum()
    assert torch.allclose(logp.grad, expected, atol=1e-6)
    assert m["clip_frac"] == 0 and abs(m["ratio_mean"] - 1) < 1e-6


def test_first_step_ratio_one_and_kl_zero():
    lp = torch.randn(2, 4) - 1
    _, m = grpo_loss(lp, lp, torch.tensor([1.0, -1.0]), torch.ones(2, 4), ref_logp=lp, beta=0.1)
    assert m["ratio_mean"] == pytest.approx(1.0) and m["kl"] == pytest.approx(0.0, abs=1e-7)


@pytest.mark.parametrize("adv_sign,ratio,expect_zero_grad", [
    (+1, 1.5, True),   # A>0, ratio above 1+eps: clipped, no gradient (stop pushing up)
    (+1, 0.5, False),  # A>0, ratio below 1-eps: min picks the unclipped term -> gradient flows
    (-1, 0.5, True),   # A<0, ratio below 1-eps: clipped
    (-1, 1.5, False),  # A<0, ratio above 1+eps: unclipped term is the pessimistic one -> gradient flows
    (+1, 1.1, False),  # inside the trust region: always gradient
])
def test_clipping_gradient_behaviour(adv_sign, ratio, expect_zero_grad):
    old = torch.zeros(1, 1)
    logp = torch.full((1, 1), math.log(ratio)).requires_grad_(True)
    loss, m = grpo_loss(logp, old, torch.tensor([float(adv_sign)]), torch.ones(1, 1), clip_eps=0.2)
    loss.backward()
    assert (logp.grad.abs().item() == 0.0) == expect_zero_grad


def test_clip_higher_widens_upper_bound():
    old = torch.zeros(1, 1)
    logp = torch.full((1, 1), math.log(1.25)).requires_grad_(True)
    loss, _ = grpo_loss(logp, old, torch.tensor([1.0]), torch.ones(1, 1), clip_eps=0.2, clip_eps_high=0.28)
    loss.backward()
    assert logp.grad.abs().item() > 0  # 1.25 is inside [0.8, 1.28]


def test_masked_tokens_get_zero_gradient():
    logp = (torch.randn(2, 5) - 1).requires_grad_(True)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]]).float()
    loss, _ = grpo_loss(logp, logp.detach() + 0.05, torch.tensor([1.0, -1.0]), mask,
                        ref_logp=logp.detach() + 0.1, beta=0.5)
    loss.backward()
    assert torch.all(logp.grad[mask == 0] == 0)
    assert torch.all(logp.grad[mask == 1] != 0)


def test_kl_term_pulls_policy_toward_reference():
    ref = torch.full((1, 3), -1.0)
    logp = torch.full((1, 3), -0.5).requires_grad_(True)  # policy more confident than ref
    loss, _ = grpo_loss(logp, logp.detach(), torch.zeros(1), torch.ones(1, 3), ref_logp=ref, beta=1.0)
    loss.backward()
    assert (logp.grad > 0).all()  # descending this gradient lowers logp, i.e. back toward ref


def test_aggregation_modes_numerics():
    pt = torch.tensor([[1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 0.0, 0.0]])
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]]).float()
    assert aggregate_loss(pt, mask, "grpo").item() == pytest.approx((1.0 + 2.0) / 2)
    assert aggregate_loss(pt, mask, "dapo").item() == pytest.approx((4 + 4) / 6)
    assert aggregate_loss(pt, mask, "dr_grpo").item() == pytest.approx((4 + 4) / (2 * 4))


@pytest.mark.parametrize("loss_type", ["grpo", "dapo", "dr_grpo"])
def test_microbatch_losses_sum_to_full_batch(loss_type):
    torch.manual_seed(1)
    N, T = 8, 6
    logp = torch.randn(N, T) - 1
    old, ref = logp + 0.1 * torch.randn(N, T), logp + 0.1 * torch.randn(N, T)
    adv = torch.randn(N)
    mask = (torch.arange(T).unsqueeze(0) < torch.randint(2, T + 1, (N, 1))).float()
    kw = dict(clip_eps=0.2, beta=0.04, loss_type=loss_type)
    full, _ = grpo_loss(logp, old, adv, mask, ref_logp=ref, **kw)
    norm = dict(num_seqs=N, num_tokens=float(mask.sum()), max_len=T)
    parts = sum(grpo_loss(logp[i:i+2], old[i:i+2], adv[i:i+2], mask[i:i+2], ref_logp=ref[i:i+2], **kw, **norm)[0]
                for i in range(0, N, 2))
    assert torch.allclose(full, parts, atol=1e-6)


def test_grpo_length_bias_vs_dr_grpo():
    """Same per-token loss, different lengths: original GRPO weights tokens of long
    sequences less; Dr. GRPO's constant normaliser weights all tokens equally."""
    pt = torch.ones(2, 10)
    mask = torch.zeros(2, 10); mask[0, :2] = 1; mask[1, :] = 1
    g_short = 1.0 / mask[0].sum() / 2
    g_long = 1.0 / mask[1].sum() / 2
    assert g_short > g_long  # per-token weight in 'grpo'
    x = torch.ones(2, 10, requires_grad=True)
    aggregate_loss(x, mask, "dr_grpo").backward()
    assert torch.allclose(x.grad[0, :2], x.grad[1, :2])  # equal per-token weight
