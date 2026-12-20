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


# Shaping rewards. Their sum (0.25) is far below the 1.0 for a correct answer, so correctness
# always dominates, but they give small models a gradient before they can solve anything.
FORMAT_BONUS = 0.10  # full <think>..</think><answer>..</answer> structure
TAG_BONUS = 0.05  # an <answer> block exists at all
VALID_BONUS = 0.10  # the answer is well-formed (task-specific: parses / uses the right numbers)


def combine(correct: bool, fmt: bool, tag: bool = False, valid: bool = False) -> RewardResult:
    total = float(correct) + FORMAT_BONUS * fmt + TAG_BONUS * tag + VALID_BONUS * valid
    return RewardResult(float(correct), float(fmt), total)


class Task:
    name: str = "base"
    # Text appended after the chat template's assistant header, i.e. the completion starts
    # *inside* it. "<think>" nudges small models into the reasoning format. Scoring sees
    # prefill + completion so the verifier gets the full text.
    prefill: str = ""

    def load(self, split: str, n: int, seed: int = 0) -> list[dict[str, Any]]:
        raise NotImplementedError

    def messages(self, example: dict[str, Any]) -> list[dict[str, str]]:
        raise NotImplementedError

    def score(self, completion: str, example: dict[str, Any]) -> RewardResult:
        raise NotImplementedError

    def score_completion(self, completion: str, example: dict[str, Any]) -> RewardResult:
        """Score text generated after the prompt (re-attaches the prefill)."""
        return self.score(self.prefill + completion, example)
