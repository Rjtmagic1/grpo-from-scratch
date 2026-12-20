import random

from grpo.tasks import get_task
from grpo.tasks.base import extract_answer, has_valid_format
from grpo.tasks.countdown import check_expression, generate_example
from grpo.tasks.gsm8k import GSM8KTask, parse_number


def test_extract_answer_takes_last_block():
    assert extract_answer("<answer>1</answer> blah <answer> 2 </answer>") == "2"
    assert extract_answer("no tags") is None
    assert extract_answer("<answer>unclosed") is None


def test_format_check():
    assert has_valid_format("<think>x</think>\n<answer>3</answer>")
    assert not has_valid_format("<answer>3</answer>")


def test_countdown_expression_rules():
    nums, target = [3, 5, 7, 2], 26
    assert check_expression("3 * 7 + 5", nums, 26) is False  # leaves out the 2
    assert check_expression("(3 * 7) + 5 + 2 - 2", nums, 26) is False  # 2 used twice, 3,5,7,2 once each broken
    assert check_expression("3 * 7 + 5 + 2 - 2 + 0", nums, 26) is False
    assert check_expression("(7 + 5) * 2 + 3 - 1", nums, 26) is False  # literal 1 not allowed
    assert check_expression("3 * 7 + 5 + 2", nums, 28) is True
    assert check_expression("3 * 7 + 5 + 2", nums, target) is False  # wrong value


def test_countdown_rejects_unsafe_and_malformed():
    for bad in ["__import__('os').system('x')", "2 ** 3", "3 +", "", "(1,2)", "1.5 + 2", "-3 + 5", "a + b",
                "7 / 0 + 1 + 2", "9" * 300]:
        assert check_expression(bad, [3, 5, 7, 2], 0) is False


def test_countdown_uses_exact_arithmetic():
    assert check_expression("(1 / 3) * 3 + 1", [1, 3, 3, 1], 2) is True


def test_generated_examples_are_solvable_and_deterministic():
    rng = random.Random(0)
    for _ in range(200):
        ex = generate_example(rng)
        assert check_expression(ex["solution"], ex["numbers"], ex["target"])
        assert 1 <= ex["target"] <= 999
    task = get_task("countdown")
    assert task.load("train", 5, 0) == task.load("train", 5, 0)
    assert task.load("train", 5, 0) != task.load("test", 5, 0)


def test_countdown_score_levels():
    task = get_task("countdown")
    ex = task.load("train", 1, 0)[0]
    good = f"<think>ok</think><answer>{ex['solution']}</answer>"
    assert task.score(good, ex).total == 1.1
    assert task.score(f"<answer>{ex['solution']}</answer>", ex).total == 1.0  # correct, no think
    assert task.score("<think>hmm</think><answer>1 + 1</answer>", ex).total == 0.1  # format only
    assert task.score("gibberish", ex).total == 0.0


def test_gsm8k_parsing_and_scoring():
    assert parse_number("$1,234.50") == 1234.5
    assert parse_number("18 dollars.") == 18.0
    assert parse_number("no number") is None
    t = GSM8KTask()
    ex = {"question": "q", "gold": 18.0}
    assert t.score("<think>..</think><answer>18</answer>", ex).correct == 1.0
    assert t.score("<think>..</think><answer>$18.00</answer>", ex).correct == 1.0
    assert t.score("<think>..</think><answer>19</answer>", ex).correct == 0.0
