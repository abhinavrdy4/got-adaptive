"""Thin wrapper around the OpenAI chat completion API."""

from __future__ import annotations

import os

from dotenv import load_dotenv
from openai import OpenAI


class OpenAILLM:
    """Wraps an OpenAI chat model with helpers used across GoT operations."""

    def __init__(self, model: str = "gpt-4o-mini", api_key: str | None = None):
        load_dotenv()
        self.model = model
        self.client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))

    def call(self, prompt: str, system: str = "") -> str:
        """Single chat completion call. Returns the assistant message text."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
        )
        return response.choices[0].message.content or ""

    def estimate_uncertainty(self, prompt: str, n_samples: int = 2) -> float:
        """Sample the LLM n_samples times on the same prompt and use word-level
        Jaccard similarity between responses as an inverse proxy for uncertainty.

        Returns 1 - avg_similarity, in [0, 1]. 0 = certain (responses agree),
        1 = uncertain (responses disagree).
        """
        if n_samples < 2:
            raise ValueError("n_samples must be >= 2 to compare responses")

        responses = [self.call(prompt) for _ in range(n_samples)]
        word_sets = [set(r.lower().split()) for r in responses]

        similarities = []
        for i in range(len(word_sets)):
            for j in range(i + 1, len(word_sets)):
                a, b = word_sets[i], word_sets[j]
                union = a | b
                if not union:
                    similarities.append(1.0)
                else:
                    similarities.append(len(a & b) / len(union))

        avg_similarity = sum(similarities) / len(similarities)
        return 1.0 - avg_similarity
