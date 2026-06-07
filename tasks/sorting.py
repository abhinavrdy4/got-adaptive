"""Sorting benchmark, modeled after the GoT (AAAI 2024) paper's sorting task."""

from __future__ import annotations

import random
import re
from typing import Any


class SortingTask:
    """Generates sorting instances, builds prompts, and scores model outputs."""

    @staticmethod
    def generate_instances(
        n: int = 20, list_size: int = 8, max_val: int = 100, seed: int | None = None
    ) -> list[dict[str, Any]]:
        rng = random.Random(seed)
        instances = []
        for _ in range(n):
            input_list = [rng.randint(0, max_val) for _ in range(list_size)]
            instances.append({
                "input_list": input_list,
                "correct_output": sorted(input_list),
            })
        return instances

    @staticmethod
    def build_task_prompt(input_list: list[int]) -> str:
        return (
            f"Sort this list in ascending order: {input_list}. "
            f"Show your reasoning step by step."
        )

    @staticmethod
    def extract_answer(response_text: str) -> list[int] | None:
        """Find the final sorted list in a model response. Looks for the last
        bracketed list `[a, b, c]`, falling back to the last line that looks
        like comma-separated numbers."""
        bracket_matches = re.findall(r"\[([^\[\]]*)\]", response_text)
        for candidate in reversed(bracket_matches):
            numbers = re.findall(r"-?\d+", candidate)
            if numbers:
                return [int(x) for x in numbers]

        for line in reversed(response_text.strip().splitlines()):
            line = line.strip()
            if not line:
                continue
            numbers = re.findall(r"-?\d+", line)
            if len(numbers) >= 2:
                return [int(x) for x in numbers]

        return None

    @staticmethod
    def evaluate(predicted: list[int] | None, ground_truth: list[int]) -> dict[str, Any]:
        if predicted is None:
            return {
                "exact_match": False,
                "inversions": _max_inversions(len(ground_truth)),
                "partial_score": 0.0,
            }

        exact_match = predicted == ground_truth
        inversions = _count_inversions(predicted, ground_truth)
        partial_score = _partial_score(predicted, ground_truth)

        return {
            "exact_match": exact_match,
            "inversions": inversions,
            "partial_score": partial_score,
        }


def _count_inversions(predicted: list[int], ground_truth: list[int]) -> int:
    """Counts pairwise order disagreements between predicted and the correctly
    sorted ground truth, i.e. the number of adjacent-swap operations away from
    sorted order. Lower is better; 0 means perfectly sorted relative order."""
    n = len(predicted)
    inversions = 0
    for i in range(n):
        for j in range(i + 1, n):
            if predicted[i] > predicted[j]:
                inversions += 1
    return inversions


def _max_inversions(n: int) -> int:
    return n * (n - 1) // 2


def _partial_score(predicted: list[int], ground_truth: list[int]) -> float:
    """Fraction of positions where predicted matches the ground truth sorted list."""
    if not ground_truth:
        return 1.0
    n = min(len(predicted), len(ground_truth))
    correct = sum(1 for i in range(n) if predicted[i] == ground_truth[i])
    return correct / len(ground_truth)
