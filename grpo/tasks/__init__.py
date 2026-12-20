from .base import RewardResult, Task, extract_answer, has_valid_format
from .countdown import CountdownTask
from .gsm8k import GSM8KTask

TASKS = {"countdown": CountdownTask, "gsm8k": GSM8KTask}


def get_task(name: str, prefill: str = "<think>", n_numbers: int = 3, max_number: int = 25) -> Task:
    if name not in TASKS:
        raise ValueError(f"Unknown task {name!r}; choose from {sorted(TASKS)}")
    if name == "countdown":
        return CountdownTask(n_numbers=n_numbers, max_number=max_number, prefill=prefill)
    return TASKS[name](prefill=prefill)


__all__ = ["Task", "RewardResult", "TASKS", "get_task", "extract_answer", "has_valid_format"]
