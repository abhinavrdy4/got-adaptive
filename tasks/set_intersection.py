"""Set-intersection benchmark, modeled after the GoT (AAAI 2024) paper's task."""

from __future__ import annotations

import random
import re
from typing import Any


class SetIntersectionTask:
    """Generates set-intersection instances, builds prompts, and scores outputs."""

    @staticmethod
    def generate_instances(n: int = 10, set_size: int = 8, max_val: int = 20) -> list[dict[str, Any]]:
        instances = []
        for _ in range(n):
            pool = list(range(1, max_val + 1))
            set_a = sorted(random.sample(pool, set_size))
            set_b = sorted(random.sample(pool, set_size))
            correct = sorted(set(set_a) & set(set_b))
            instances.append({
                "set_a": set_a,
                "set_b": set_b,
                "correct_output": correct,
            })
        return instances

    @staticmethod
    def build_task_prompt(set_a: list[int], set_b: list[int]) -> str:
        return (
            f"Find all elements that appear in BOTH of these sets:\n"
            f"Set A: {set_a}\n"
            f"Set B: {set_b}\n"
            f"Show your reasoning step by step, then give the final list of "
            f"common elements (in ascending order) as a bracketed list, e.g. [a, b, c]. "
            f"If there are no common elements, give an empty list []."
        )

    @staticmethod
    def extract_answer(response_text: str) -> list[int] | None:
        """Find the final bracketed list of common elements in a model response."""
        bracket_matches = re.findall(r"\[([^\[\]]*)\]", response_text)
        for candidate in reversed(bracket_matches):
            numbers = re.findall(r"-?\d+", candidate)
            if numbers:
                return sorted(int(x) for x in numbers)
            if candidate.strip() == "":
                return []

        for line in reversed(response_text.strip().splitlines()):
            line = line.strip()
            numbers = re.findall(r"-?\d+", line)
            if numbers:
                return sorted(int(x) for x in numbers)

        return None

    @staticmethod
    def evaluate(predicted: list[int] | None, ground_truth: list[int]) -> dict[str, Any]:
        if predicted is None:
            return {"exact_match": False}
        return {"exact_match": sorted(predicted) == sorted(ground_truth)}
