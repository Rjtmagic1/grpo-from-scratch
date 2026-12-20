"""Task interface: a source of prompts plus a programmatic (verifiable) reward."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

SYSTEM_PROMPT = (
    "You are a helpful assistant. You first think about the reasoning process step by "
    "step inside <think> </think> tags, then give only the final answer inside "
    "<answer> </answer> tags."
)

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_FORMAT_RE = re.compile(r"<think>.*?</think>\s*<answer>.*?</answer>", re.DOTALL)


def extract_answer(text: str) -> str | None:
    """Return the contents of the *last* well-formed <answer> block, or None."""
    matches = _ANSWER_RE.findall(text)
    return matches[-1].strip() if matches else None


def has_valid_format(text: str) -> bool:
    return _FORMAT_RE.search(text) is not None


@dataclass
class RewardResult:
    correct: float  # 1.0 if the verifier accepts the answer
    format: float  # 1.0 if the <think>/<answer> structure is present
    total: float  # scalar actually optimised

    def as_dict(self) -> dict[str, float]:
        return {"correct": self.correct, "format": self.format, "total": self.total}


FORMAT_BONUS = 0.1  # small shaping reward; correctness dominates


def combine(correct: bool, fmt: bool) -> RewardResult:
    return RewardResult(float(correct), float(fmt), float(correct) + FORMAT_BONUS * float(fmt))


class Task:
    name: str = "base"

    def load(self, split: str, n: int, seed: int = 0) -> list[dict[str, Any]]:
        raise NotImplementedError

    def messages(self, example: dict[str, Any]) -> list[dict[str, str]]:
        raise NotImplementedError

    def score(self, completion: str, example: dict[str, Any]) -> RewardResult:
        raise NotImplementedError
