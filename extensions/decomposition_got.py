"""GoT-style extension that decomposes a counting task into independent chunks."""

from __future__ import annotations

from typing import Any

from got.llm import OpenAILLM
from tasks.keyword_counting import KeywordCountingTask


class DecompositionGoT:
    """Splits a paragraph into n_chunks, counts the target letter in each chunk
    independently, sums the partial counts, and asks the LLM to sanity-check
    the total before committing to a final answer."""

    def __init__(self, llm: OpenAILLM, n_chunks: int = 3):
        self.llm = llm
        self.n_chunks = n_chunks

    def run(self, paragraph: str, target_letter: str) -> dict[str, Any]:
        word_count = len(paragraph.split())

        chunk_prompts = KeywordCountingTask.build_chunk_prompts(
            paragraph, target_letter, n_chunks=self.n_chunks
        )

        chunk_counts: list[int] = []
        for chunk_prompt in chunk_prompts:
            response = self.llm.call(chunk_prompt)
            count = KeywordCountingTask.extract_answer(response)
            chunk_counts.append(count if count is not None else 0)

        candidate_sum = sum(chunk_counts)

        verify_prompt = (
            f"I counted {chunk_counts} occurrences in each of {self.n_chunks} portions. "
            f"Total: {candidate_sum}. Does this seem reasonable for a {word_count}-word "
            f"text where the target letter is common? Reply with just the final count."
        )
        verify_response = self.llm.call(verify_prompt)
        final_count = KeywordCountingTask.extract_answer(verify_response)
        if final_count is None:
            final_count = candidate_sum

        return {
            "best_answer": str(final_count),
            "chunk_counts": chunk_counts,
            "candidate_sum": candidate_sum,
            "final_count": final_count,
            "total_llm_calls": self.n_chunks + 1,
        }
