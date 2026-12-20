"""Countdown: combine the given numbers (each exactly once) with + - * / to hit a target.

Examples are generated procedurally (no download needed) and are guaranteed solvable.
The verifier parses the model's expression with a restricted AST walker and evaluates
it with exact rational arithmetic, so there is no ``eval`` and no float error.
"""
from __future__ import annotations

import ast
import random
from collections import Counter
from fractions import Fraction
from typing import Any

from .base import SYSTEM_PROMPT, RewardResult, Task, combine, extract_answer, has_valid_format

MAX_EXPR_LEN = 200


def safe_eval(expr: str) -> tuple[Fraction, list[int]]:
    """Evaluate +,-,*,/ and parentheses over integer literals. Returns (value, literals)."""
    if len(expr) > MAX_EXPR_LEN:
        raise ValueError("expression too long")
    tree = ast.parse(expr.strip(), mode="eval")
    used: list[int] = []

    def walk(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and type(node.value) is int:
            used.append(node.value)
            return Fraction(node.value)
        if isinstance(node, ast.BinOp):
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if right == 0:
                    raise ZeroDivisionError
                return left / right
        raise ValueError(f"disallowed syntax: {type(node).__name__}")

    return walk(tree), used


def evaluate_expression(expr: str, numbers: list[int]) -> Fraction | None:
    """Value of ``expr`` if it is a legal expression using each given number exactly once, else None."""
    try:
        value, used = safe_eval(expr)
    except (ValueError, SyntaxError, ZeroDivisionError, RecursionError):
        return None
    return value if Counter(used) == Counter(numbers) else None


def check_expression(expr: str, numbers: list[int], target: int) -> bool:
    value = evaluate_expression(expr, numbers)
    return value is not None and value == target


def generate_example(rng: random.Random, n_numbers: int = 4, max_number: int = 30) -> dict[str, Any]:
    """Build a random solvable instance by randomly combining the numbers."""
    while True:
        numbers = [rng.randint(1, max_number) for _ in range(n_numbers)]
        pool: list[tuple[Fraction, str]] = [(Fraction(x), str(x)) for x in numbers]
        while len(pool) > 1:
            i, j = rng.sample(range(len(pool)), 2)
            (a, ea), (b, eb) = pool[i], pool[j]
            ops = [("+", a + b), ("*", a * b)]
            if a - b > 0:
                ops.append(("-", a - b))
            if b != 0 and (a / b).denominator == 1:
                ops.append(("/", a / b))
            op, val = rng.choice(ops)
            pool = [p for k, p in enumerate(pool) if k not in (i, j)]
            pool.append((val, f"({ea} {op} {eb})"))
        value, solution = pool[0]
        if value.denominator == 1 and 1 <= value <= 999 and value not in numbers:
            return {"numbers": numbers, "target": int(value), "solution": solution}


class CountdownTask(Task):
    name = "countdown"

    def __init__(self, n_numbers: int = 3, max_number: int = 25, prefill: str = "<think>"):
        self.n_numbers = n_numbers
        self.max_number = max_number
        self.prefill = prefill

    def load(self, split: str, n: int, seed: int = 0) -> list[dict[str, Any]]:
        # Disjoint seed ranges keep train/test generation streams separate.
        offset = {"train": 0, "test": 10_000_019}[split]
        rng = random.Random(seed + offset)
        return [generate_example(rng, self.n_numbers, self.max_number) for _ in range(n)]

    def messages(self, example: dict[str, Any]) -> list[dict[str, str]]:
        nums = ", ".join(map(str, example["numbers"]))
        user = (
            f"Using the numbers [{nums}], create an equation that equals {example['target']}. "
            "You may use +, -, *, / and parentheses, and each number must be used exactly once. "
            "Put the equation (without '=') in <answer> </answer> tags, e.g. <answer>(1 + 2) * 3</answer>."
        )
        return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]

    def score(self, completion: str, example: dict[str, Any]) -> RewardResult:
        answer = extract_answer(completion)
        value = None if answer is None else evaluate_expression(answer, example["numbers"])
        ok = value is not None and value == example["target"]
        return combine(ok, has_valid_format(completion), tag=answer is not None, valid=value is not None)
