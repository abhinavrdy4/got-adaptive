"""Compare CoT vs base GoT vs DecompositionGoT on the keyword-counting task."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from dotenv import load_dotenv
from tqdm import tqdm

from baselines.cot import ChainOfThought
from extensions.decomposition_got import DecompositionGoT
from got.controller import GoTController
from got.llm import OpenAILLM
from tasks.keyword_counting import KeywordCountingTask

ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = ROOT / "results" / "counting_results.json"
CHART_PATH = ROOT / "results" / "counting_chart.png"

NUM_INSTANCES = 8
GOT_MAX_DEPTH = 2
GOT_BRANCHING = 2
DECOMP_N_CHUNKS = 3


def main() -> None:
    load_dotenv(ROOT / ".env")
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not found. Add it to .env")

    llm = OpenAILLM()
    cot = ChainOfThought(llm)
    got = GoTController(llm, max_depth=GOT_MAX_DEPTH, branching_factor=GOT_BRANCHING)
    decomp = DecompositionGoT(llm, n_chunks=DECOMP_N_CHUNKS)

    instances = KeywordCountingTask.generate_instances(n=NUM_INSTANCES)
    results = []

    for i, instance in enumerate(tqdm(instances, desc="Running counting experiment")):
        paragraph = instance["paragraph"]
        target_letter = instance["target_letter"]
        ground_truth = instance["correct_count"]
        prompt = KeywordCountingTask.build_task_prompt(paragraph, target_letter)

        cot_result = cot.run(prompt)
        cot_answer = KeywordCountingTask.extract_answer(cot_result["answer"])
        cot_eval = KeywordCountingTask.evaluate(cot_answer, ground_truth)

        got_result = got.run(prompt, initial_thought=f"Text to analyze ({instance['word_count']} words):\n{paragraph}")
        got_answer = KeywordCountingTask.extract_answer(got_result["best_answer"])
        got_eval = KeywordCountingTask.evaluate(got_answer, ground_truth)

        decomp_result = decomp.run(paragraph, target_letter)
        decomp_answer = KeywordCountingTask.extract_answer(decomp_result["best_answer"])
        decomp_eval = KeywordCountingTask.evaluate(decomp_answer, ground_truth)

        print(
            f"Instance {i}: correct={ground_truth} | "
            f"CoT={cot_answer} (err={cot_eval['error']}) | "
            f"GoT={got_answer} (err={got_eval['error']}) | "
            f"Decomp={decomp_answer} (err={decomp_eval['error']})"
        )

        results.append({
            "instance_id": i,
            "word_count": instance["word_count"],
            "correct_count": ground_truth,
            "cot": {
                "raw_answer": cot_result["answer"],
                "parsed_answer": cot_answer,
                "evaluation": cot_eval,
                "total_llm_calls": cot_result["total_llm_calls"],
            },
            "got": {
                "raw_answer": got_result["best_answer"],
                "parsed_answer": got_answer,
                "evaluation": got_eval,
                "total_llm_calls": got_result["total_llm_calls"],
                "stats": got_result["stats"],
            },
            "decomposition": {
                "raw_answer": decomp_result["best_answer"],
                "parsed_answer": decomp_answer,
                "evaluation": decomp_eval,
                "chunk_counts": decomp_result["chunk_counts"],
                "candidate_sum": decomp_result["candidate_sum"],
                "total_llm_calls": decomp_result["total_llm_calls"],
            },
        })

    print_summary(results)
    save_results(results)
    draw_error_chart(results)


def print_summary(results: list[dict[str, Any]]) -> None:
    n = len(results)
    avg_cot_err = sum(r["cot"]["evaluation"]["error"] or 0 for r in results) / n
    avg_got_err = sum(r["got"]["evaluation"]["error"] or 0 for r in results) / n
    avg_decomp_err = sum(r["decomposition"]["evaluation"]["error"] or 0 for r in results) / n

    print("\nSummary (lower avg error = better):")
    print(f"  Avg CoT error             : {avg_cot_err:.2f}")
    print(f"  Avg GoT error             : {avg_got_err:.2f}")
    print(f"  Avg DecompositionGoT error: {avg_decomp_err:.2f}")


def save_results(results: list[dict[str, Any]]) -> None:
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nFull results saved to {RESULTS_PATH}")


def draw_error_chart(results: list[dict[str, Any]]) -> None:
    instance_ids = [r["instance_id"] for r in results]
    cot_errors = [r["cot"]["evaluation"]["error"] or 0 for r in results]
    got_errors = [r["got"]["evaluation"]["error"] or 0 for r in results]
    decomp_errors = [r["decomposition"]["evaluation"]["error"] or 0 for r in results]

    x = list(range(len(instance_ids)))
    width = 0.25

    plt.figure(figsize=(11, 6))
    plt.bar([i - width for i in x], cot_errors, width=width, label="CoT", color="#1f77b4")
    plt.bar(x, got_errors, width=width, label="GoT", color="#2ca02c")
    plt.bar([i + width for i in x], decomp_errors, width=width, label="DecompositionGoT", color="#ff7f0e")
    plt.xticks(x, [str(i) for i in instance_ids])
    plt.xlabel("Instance")
    plt.ylabel("Absolute error from correct count")
    plt.title("Letter-counting absolute error — CoT vs GoT vs DecompositionGoT")
    plt.legend()
    plt.tight_layout()
    plt.savefig(CHART_PATH, dpi=150)
    plt.close()
    print(f"Saved counting error chart to {CHART_PATH}")


if __name__ == "__main__":
    main()
