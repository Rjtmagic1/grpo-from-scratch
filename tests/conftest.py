import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

PAD, EOS = 0, 1
CHARS = "abcdefghij \n"


class ToyTokenizer:
    """Minimal char-level tokenizer implementing just the interface the library uses."""

    pad_token_id, eos_token_id, chat_template = PAD, EOS, None
    padding_side = "left"

    def _enc(self, s):
        return [2 + CHARS.index(c) for c in s]

    def __call__(self, texts, return_tensors="pt", padding=True, add_special_tokens=False):
        seqs = [self._enc(t) for t in texts]
        L = max(map(len, seqs))
        ids = torch.tensor([[PAD] * (L - len(s)) + s for s in seqs])
        mask = torch.tensor([[0] * (L - len(s)) + [1] * len(s) for s in seqs])
        return {"input_ids": ids, "attention_mask": mask}

    def batch_decode(self, ids, skip_special_tokens=True):
        return ["".join(CHARS[i - 2] for i in row.tolist() if i >= 2) for row in ids]


def tiny_model(seed=0):
    torch.manual_seed(seed)
    cfg = GPT2Config(vocab_size=2 + len(CHARS), n_layer=2, n_head=2, n_embd=64, n_positions=128,
                     bos_token_id=EOS, eos_token_id=EOS, pad_token_id=PAD,
                     resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    return GPT2LMHeadModel(cfg).eval()


@pytest.fixture
def model():
    return tiny_model()


@pytest.fixture
def tok():
    return ToyTokenizer()
