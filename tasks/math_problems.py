"""Multi-step arithmetic word-problem benchmark with programmatically known answers."""

from __future__ import annotations

import random
import re
from typing import Any

NAMES = ["Alice", "Bob", "Carlos", "Diana", "Emma", "Frank"]
ITEMS = ["notebook", "pen", "book", "mug", "shirt", "backpack"]

TEMPLATE_SHOPPING = "shopping_discount_tax"
TEMPLATE_WORK_RATE = "work_rate"
TEMPLATE_EXPENSE_SPLIT = "expense_split"


class MathProblemsTask:
    """Generates multi-step arithmetic word problems, builds prompts, and scores outputs."""

    @staticmethod
    def generate_instances(n: int = 10, seed: int | None = 42) -> list[dict[str, Any]]:
        rng = random.Random(seed)
        instances = []
        for _ in range(n):
            template_type = rng.choice([TEMPLATE_SHOPPING, TEMPLATE_WORK_RATE, TEMPLATE_EXPENSE_SPLIT])
            if template_type == TEMPLATE_SHOPPING:
                instances.append(_make_shopping_instance(rng))
            elif template_type == TEMPLATE_WORK_RATE:
                instances.append(_make_work_rate_instance(rng))
            else:
                instances.append(_make_expense_split_instance(rng))
        return instances

    @staticmethod
    def build_task_prompt(problem_text: str) -> str:
        return problem_text

    @staticmethod
    def extract_answer(response_text: str) -> float | None:
        # 1. Last number preceded by a $ sign.
        matches = re.findall(r"\$\s*([\d,]+\.?\d*)", response_text)
        if matches:
            return _to_float(matches[-1])

        # 2. Last number followed by " days".
        matches = re.findall(r"([\d,]+\.?\d*)\s*days", response_text, re.IGNORECASE)
        if matches:
            return _to_float(matches[-1])

        # 3. Explicit "= $X", "= X days", "total: $X", "answer: X", "pay: $X" patterns.
        patterns = [
            r"=\s*\$?\s*([\d,]+\.?\d*)\s*(?:days)?",
            r"total[:\s]+\$?\s*([\d,]+\.?\d*)",
            r"answer[:\s]+\$?\s*([\d,]+\.?\d*)",
            r"pay[:\s]+\$?\s*([\d,]+\.?\d*)",
        ]
        for pattern in patterns:
            matches = re.findall(pattern, response_text, re.IGNORECASE)
            if matches:
                return _to_float(matches[-1])

        # 4. Fallback: last float/int anywhere in the response.
        matches = re.findall(r"-?[\d,]+\.?\d*", response_text)
        if matches:
            return _to_float(matches[-1])

        return None

    @staticmethod
    def evaluate(predicted: float | None, ground_truth: float) -> dict[str, Any]:
        if predicted is None:
            return {"exact_match": False, "error": None, "partial_score": 0.0}

        error = abs(predicted - ground_truth)
        exact_match = error < 0.05
        partial_score = max(0.0, 1.0 - error / max(ground_truth, 1))

        return {"exact_match": exact_match, "error": error, "partial_score": partial_score}


def _to_float(raw: str) -> float | None:
    cleaned = raw.replace(",", "").replace("$", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None


def _make_shopping_instance(rng: random.Random) -> dict[str, Any]:
    name = rng.choice(NAMES)
    item = rng.choice(ITEMS)
    price = round(rng.uniform(5, 50), 2)
    qty = rng.randint(2, 8)
    discount = rng.randint(5, 25)
    tax = rng.randint(5, 15)

    problem_text = (
        f"A store sells {item} for ${price:.2f} each. {name} buys {qty} {item}s "
        f"and gets a {discount}% discount on the total. Then a {tax}% sales tax "
        f"is added. How much does {name} pay in total? Give the final answer in dollars."
    )

    subtotal = price * qty
    after_discount = subtotal * (1 - discount / 100)
    final = after_discount * (1 + tax / 100)

    return {
        "problem_text": problem_text,
        "correct_answer": round(final, 2),
        "template_type": TEMPLATE_SHOPPING,
    }


def _make_work_rate_instance(rng: random.Random) -> dict[str, Any]:
    name1, name2 = rng.sample(NAMES, 2)
    days1 = rng.randint(3, 10)
    days2 = rng.randint(4, 12)

    problem_text = (
        f"{name1} can complete a job in {days1} days. {name2} can complete the "
        f"same job in {days2} days. If they work together, how many days will "
        f"it take to finish the job? Round to 1 decimal place."
    )

    correct = 1 / (1 / days1 + 1 / days2)

    return {
        "problem_text": problem_text,
        "correct_answer": round(correct, 1),
        "template_type": TEMPLATE_WORK_RATE,
    }


def _make_expense_split_instance(rng: random.Random) -> dict[str, Any]:
    name = rng.choice(NAMES)
    n_people = rng.randint(3, 6)
    bill = round(rng.uniform(60, 200), 2)
    coupon = round(rng.uniform(10, 30), 2)
    tip = rng.randint(10, 20)

    problem_text = (
        f"A group of {n_people} friends go to dinner. The bill is ${bill:.2f}. "
        f"{name} has a coupon for ${coupon:.2f} off. They split the remaining "
        f"bill equally, then each adds a {tip}% tip on their share. "
        f"How much does each person pay? Round to 2 decimal places."
    )

    correct = ((bill - coupon) / n_people) * (1 + tip / 100)

    return {
        "problem_text": problem_text,
        "correct_answer": round(correct, 2),
        "template_type": TEMPLATE_EXPENSE_SPLIT,
    }
