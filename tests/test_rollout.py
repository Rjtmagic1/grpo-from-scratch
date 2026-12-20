import torch

from grpo.rollout import (build_completion_mask, compute_logprobs, position_ids_from_mask,
                          sample_completions, tokenize_prompts)

EOS = 1


def test_completion_mask_includes_first_eos_only():
    ids = torch.tensor([[5, 6, EOS, 7, 8], [5, 6, 7, 8, 9], [EOS, 5, 5, 5, 5], [5, EOS, EOS, 5, 5]])
    m = build_completion_mask(ids, [EOS])
    assert m.tolist() == [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0], [1, 1, 0, 0, 0]]


def test_completion_mask_multiple_eos_ids():
    ids = torch.tensor([[5, 9, 5, 5]])
    assert build_completion_mask(ids, [EOS, 9]).tolist() == [[1, 1, 0, 0]]


def test_position_ids_ignore_left_padding():
    am = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
    assert position_ids_from_mask(am).tolist() == [[0, 0, 0, 1, 2], [0, 1, 2, 3, 4]]


def test_trainer_logprobs_match_sampler_logprobs_with_left_padding(model, tok):
    """The key invariant: log-probs recomputed for training == log-probs the sampler used."""
    torch.manual_seed(0)
    ids, am = tokenize_prompts(tok, ["abc", "abcdefgh"], "cpu")  # different lengths -> left padding
    assert (am == 0).any()
    G, C = 3, 8
    gen = model.generate(
        input_ids=ids.repeat_interleave(G, 0), attention_mask=am.repeat_interleave(G, 0),
        max_new_tokens=C, do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
        pad_token_id=0, eos_token_id=None, output_scores=True, return_dict_in_generate=True,
    )
    P = ids.shape[1]
    comp = gen.sequences[:, P:]
    sampler_logp = torch.stack(
        [torch.log_softmax(s.float(), -1).gather(-1, comp[:, t:t+1]).squeeze(-1) for t, s in enumerate(gen.scores)], 1
    )
    full_mask = torch.cat([am.repeat_interleave(G, 0), torch.ones_like(comp)], 1)
    with torch.no_grad():
        trainer_logp = compute_logprobs(model, gen.sequences, full_mask, comp.shape[1], temperature=1.0)
    assert torch.allclose(sampler_logp, trainer_logp, atol=1e-4), (sampler_logp - trainer_logp).abs().max()


def test_logprobs_are_invariant_to_padding_amount(model, tok):
    ids, am = tokenize_prompts(tok, ["abc"], "cpu")
    comp = torch.tensor([[4, 5, 6]])
    base = torch.cat([ids, comp], 1), torch.cat([am, torch.ones(1, 3, dtype=am.dtype)], 1)
    padded = (torch.cat([torch.zeros(1, 5, dtype=ids.dtype), base[0]], 1),
              torch.cat([torch.zeros(1, 5, dtype=am.dtype), base[1]], 1))
    with torch.no_grad():
        a = compute_logprobs(model, *base, 3)
        b = compute_logprobs(model, *padded, 3)
    assert torch.allclose(a, b, atol=1e-4)


def test_temperature_scales_logits(model, tok):
    ids, am = tokenize_prompts(tok, ["abc"], "cpu")
    seq = torch.cat([ids, torch.tensor([[4, 5]])], 1)
    msk = torch.ones_like(seq)
    with torch.no_grad():
        lp1 = compute_logprobs(model, seq, msk, 2, temperature=1.0)
        lp2 = compute_logprobs(model, seq, msk, 2, temperature=0.5)
    assert not torch.allclose(lp1, lp2)


def test_sample_completions_shapes_groups_and_padding(model, tok):
    ids, am = tokenize_prompts(tok, ["abc", "abcdef"], "cpu")
    torch.manual_seed(0)
    rb = sample_completions(model, ids, am, group_size=4, max_new_tokens=10, temperature=1.0,
                            eos_token_id=1, pad_token_id=0)
    assert rb.input_ids.shape[0] == 8
    # contiguous groups: rows 0-3 share prompt 0, rows 4-7 share prompt 1
    assert torch.equal(rb.input_ids[0, :rb.prompt_len], rb.input_ids[3, :rb.prompt_len])
    assert not torch.equal(rb.input_ids[0, :rb.prompt_len], rb.input_ids[4, :rb.prompt_len])
    # tokens after first EOS are pad and masked out
    for row, m in zip(rb.completion_ids, rb.completion_mask):
        assert (row[m == 0] == 0).all()
    assert rb.attention_mask.shape == rb.input_ids.shape
