"""End-to-end sanity check: the full trainer should *measurably increase reward* on a toy task."""
import numpy as np
import torch

from grpo.config import GRPOConfig
from grpo.modeling import make_reference
from grpo.tasks.base import RewardResult, Task
from grpo.trainer import GRPOTrainer

from conftest import tiny_model, ToyTokenizer


class MoreAsTask(Task):
    """Reward = fraction of completion characters equal to 'a'. Trivially learnable."""
    name = "more_as"

    def load(self, split, n, seed=0):
        return [{"p": "ab" * (1 + i % 3)} for i in range(n)]

    def messages(self, ex):
        return [{"role": "user", "content": ex["p"]}]

    def score(self, completion, ex):
        r = completion.count("a") / max(len(completion), 1) if completion else 0.0
        return RewardResult(correct=float(r > 0.9), format=0.0, total=r)


def run(loss_type="grpo", beta=0.0, steps=40, seed=0):
    cfg = GRPOConfig(task="more_as", use_lora=False, steps=steps, prompts_per_step=4, group_size=8,
                     max_new_tokens=8, micro_batch_size=8, lr=3e-3, beta=beta, loss_type=loss_type,
                     eval_every=0, save_every=0, output_dir=f"/tmp/grpo_test_{loss_type}_{seed}", seed=seed)
    model = tiny_model(seed)
    ref = make_reference(model, False) if beta > 0 else None
    tr = GRPOTrainer(cfg, model, ToyTokenizer(), MoreAsTask(), "cpu", ref)
    hist = [tr.train_step() for _ in range(steps)]
    return hist


def test_reward_improves_with_each_loss_variant():
    for lt in ["grpo", "dapo", "dr_grpo"]:
        h = run(lt)
        early = np.mean([x["reward"] for x in h[:5]])
        late = np.mean([x["reward"] for x in h[-5:]])
        assert late > early + 0.2, f"{lt}: {early:.3f} -> {late:.3f}"


def test_kl_penalty_runs_and_reports_kl():
    h = run("grpo", beta=0.05, steps=15)
    assert h[0]["kl"] == 0.0 or h[0]["kl"] < 1e-6  # first step: policy == reference
    assert h[-1]["kl"] > 0.0
    assert all(np.isfinite(x["loss"]) for x in h)


def test_lora_adapter_as_reference_path():
    """LoRA run: reference policy == adapter disabled. KL starts at 0 and grows; reward improves."""
    from peft import LoraConfig, get_peft_model

    cfg = GRPOConfig(task="more_as", use_lora=True, steps=80, prompts_per_step=4, group_size=8,
                     max_new_tokens=8, micro_batch_size=8, lr=1e-2, beta=0.01,
                     eval_every=0, save_every=0, output_dir="/tmp/grpo_test_lora")
    base = tiny_model(0)
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, target_modules=["c_attn", "c_fc", "c_proj", "lm_head"],
                                            fan_in_fan_out=True, task_type="CAUSAL_LM"))
    tr = GRPOTrainer(cfg, model, ToyTokenizer(), MoreAsTask(), "cpu", ref_model=None)
    assert tr.uses_adapter_ref
    h = [tr.train_step() for _ in range(cfg.steps)]
    assert h[0]["kl"] < 1e-6  # LoRA B is zero-initialised -> policy == reference at step 0
    assert h[-1]["kl"] > 1e-4
    assert np.mean([x["reward"] for x in h[-5:]]) > np.mean([x["reward"] for x in h[:5]]) + 0.2
    # base weights untouched
    assert all(not p.requires_grad for n, p in model.named_parameters() if "lora_" not in n)
