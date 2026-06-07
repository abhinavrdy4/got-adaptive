"""Keyword-counting benchmark: count letter occurrences in long generated paragraphs."""

from __future__ import annotations

import random
import re
from typing import Any

WORDS = [
    "the", "there", "these", "three", "where", "here", "were", "before",
    "more", "over", "under", "people", "every", "even", "never", "between",
    "time", "with", "have", "this", "from", "they", "will", "been", "when",
    "their", "other", "would", "after", "while", "those", "some", "then",
    "could", "most", "made", "come", "give", "take", "name", "place",
    "because", "become", "large", "small", "house", "write", "together",
]

PARAGRAPH_LENGTH = 400
TARGET_LETTER = "e"


class KeywordCountingTask:
    """Generates long paragraphs and asks how often a target letter appears."""

    @staticmethod
    def generate_instances(n: int = 8, seed: int | None = 42) -> list[dict[str, Any]]:
        rng = random.Random(seed)
        instances = []
        for _ in range(n):
            words = rng.choices(WORDS, k=PARAGRAPH_LENGTH)
            paragraph = " ".join(words)
            instances.append({
                "paragraph": paragraph,
                "target_letter": TARGET_LETTER,
                "correct_count": paragraph.count(TARGET_LETTER),
                "word_count": len(words),
            })
        return instances

    @staticmethod
    def build_task_prompt(paragraph: str, target_letter: str) -> str:
        return (
            f"Carefully count how many times the letter '{target_letter}' appears "
            f"in the following text. Go through systematically word by word.\n"
            f"Text:\n\n{paragraph}\n\nFinal answer (just the number):"
        )

    @staticmethod
    def build_chunk_prompts(paragraph: str, target_letter: str, n_chunks: int = 3) -> list[str]:
        words = paragraph.split()
        chunk_size = len(words) // n_chunks
        prompts = []
        for i in range(n_chunks):
            start = i * chunk_size
            end = (i + 1) * chunk_size if i < n_chunks - 1 else len(words)
            chunk = " ".join(words[start:end])
            prompts.append(
                f"Count occurrences of '{target_letter}' in this text portion ONLY. "
                f"Be careful and systematic. Text portion:\n\n{chunk}\n\nCount:"
            )
        return prompts

    @staticmethod
    def extract_answer(response_text: str) -> int | None:
        matches = re.findall(r"-?\d+", response_text)
        if not matches:
            return None
        return int(matches[-1])

    @staticmethod
    def evaluate(predicted: int | None, ground_truth: int) -> dict[str, Any]:
        if predicted is None:
            return {"exact_match": False, "error": None, "partial_score": 0.0}

        error = abs(predicted - ground_truth)
        exact_match = error == 0
        partial_score = max(0.0, 1.0 - error / max(ground_truth, 1))

        return {"exact_match": exact_match, "error": error, "partial_score": partial_score}
