"""Chain-of-Thought baseline: a single LLM call with step-by-step prompting."""

from __future__ import annotations

from typing import Any

from got.llm import OpenAILLM


class ChainOfThought:
    """Simple single-shot Chain-of-Thought baseline for comparison against GoT."""

    def __init__(self, llm: OpenAILLM):
        self.llm = llm

    def run(self, task_prompt: str) -> dict[str, Any]:
        prompt = f"{task_prompt}\n\nLet's think step by step."

        reasoning = self.llm.call(
            prompt,
            system="You are a careful step-by-step reasoner.",
        )

        return {
            "answer": reasoning,
            "reasoning": reasoning,
            "total_llm_calls": 1,
        }
