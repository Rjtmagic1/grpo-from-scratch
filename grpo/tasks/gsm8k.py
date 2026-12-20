"""GSM8K grade-school math. Requires the `datasets` package and network access to the HF hub."""
from __future__ import annotations

import re
from typing import Any

from .base import SYSTEM_PROMPT, RewardResult, Task, combine, extract_answer, has_valid_format

_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def parse_number(text: str) -> float | None:
    """Parse '$1,234.50', '18 dollars', '18.' ... into a float (first number found)."""
    cleaned = text.replace(",", "").replace("$", "").strip().rstrip(".")
    m = _NUM_RE.search(cleaned)
    return float(m.group()) if m else None


class GSM8KTask(Task):
    name = "gsm8k"

    def __init__(self, prefill: str = "<think>"):
        self.prefill = prefill

    def load(self, split: str, n: int, seed: int = 0) -> list[dict[str, Any]]:
        from datasets import load_dataset

        ds = load_dataset("openai/gsm8k", "main", split=split)
        ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
        out = []
        for row in ds:
            gold = parse_number(row["answer"].split("####")[-1])
            out.append({"question": row["question"], "gold": gold})
        return out

    def messages(self, example: dict[str, Any]) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": example["question"]},
        ]

    def score(self, completion: str, example: dict[str, Any]) -> RewardResult:
        answer = extract_answer(completion)
        pred = parse_number(answer) if answer is not None else None
        ok = pred is not None and abs(pred - example["gold"]) < 1e-4
        return combine(ok, has_valid_format(completion), tag=answer is not None, valid=pred is not None)
