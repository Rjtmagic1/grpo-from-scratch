from .base import RewardResult, Task, extract_answer, has_valid_format
from .countdown import CountdownTask
from .gsm8k import GSM8KTask

TASKS = {"countdown": CountdownTask, "gsm8k": GSM8KTask}


def get_task(name: str) -> Task:
    if name not in TASKS:
        raise ValueError(f"Unknown task {name!r}; choose from {sorted(TASKS)}")
    return TASKS[name]()


__all__ = ["Task", "RewardResult", "TASKS", "get_task", "extract_answer", "has_valid_format"]
