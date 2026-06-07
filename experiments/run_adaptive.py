"""Compare CoT vs base GoT vs AdaptivePruningGoT on sorting."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from dotenv import load_dotenv
from tqdm import tqdm

from baselines.cot import ChainOfThought
from extensions.adaptive_pruning_got import AdaptivePruningGoT
from got.controller import GoTController
from got.llm import OpenAILLM
from tasks.sorting import SortingTask

ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = ROOT / "results" / "adaptive_results.json"
CHART_PATH = ROOT / "results" / "adaptive_chart.png"

NUM_INSTANCES = 10
LIST_SIZE = 6
SEED = 42

GOT_MAX_DEPTH = 3
GOT_BRANCHING = 2
GOT_PRUNE_THRESHOLD = 0.4
MIN_SURVIVORS = 2


def main() -> None:
    load_dotenv(ROOT / ".env")
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not found. Add it to .env")

    llm = OpenAILLM()
    cot = ChainOfThought(llm)
    got = GoTController(llm, max_depth=GOT_MAX_DEPTH, branching_factor=GOT_BRANCHING, prune_threshold=GOT_PRUNE_THRESHOLD)
    adaptive = AdaptivePruningGoT(
        llm,
        max_depth=GOT_MAX_DEPTH,
        branching_factor=GOT_BRANCHING,
        prune_threshold=GOT_PRUNE_THRESHOLD,
        min_survivors=MIN_SURVIVORS,
    )

    instances = SortingTask.generate_instances(n=NUM_INSTANCES, list_size=LIST_SIZE, seed=SEED)
    results = []

    for i, instance in enumerate(tqdm(instances, desc="Running adaptive-pruning comparison")):
        input_list = instance["input_list"]
        ground_truth = instance["correct_output"]
        prompt = SortingTask.build_task_prompt(input_list)
        initial_thought = f"Input list to sort: {input_list}"

        cot_result = cot.run(prompt)
        cot_answer = SortingTask.extract_answer(cot_result["answer"])
        cot_eval = SortingTask.evaluate(cot_answer, ground_truth)

        got_result = got.run(prompt, initial_thought=initial_thought)
        got_answer = SortingTask.extract_answer(got_result["best_answer"])
        got_eval = SortingTask.evaluate(got_answer, ground_truth)

        adaptive_result = adaptive.run(prompt, initial_thought=initial_thought)
        adaptive_answer = SortingTask.extract_answer(adaptive_result["best_answer"])
        adaptive_eval = SortingTask.evaluate(adaptive_answer, ground_truth)

        print(
            f"Instance {i}: CoT={cot_eval['partial_score']:.2f} | "
            f"GoT={got_eval['partial_score']:.2f} (calls={got_result['total_llm_calls']}) | "
            f"Adaptive={adaptive_eval['partial_score']:.2f} (calls={adaptive_result['total_llm_calls']})"
        )

        results.append({
            "instance_id": i,
            "input_list": input_list,
            "ground_truth": ground_truth,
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
            "adaptive": {
                "raw_answer": adaptive_result["best_answer"],
                "parsed_answer": adaptive_answer,
                "evaluation": adaptive_eval,
                "total_llm_calls": adaptive_result["total_llm_calls"],
                "stats": adaptive_result["stats"],
            },
        })

    print_table(results)
    print_summary(results)
    save_results(results)
    draw_score_chart(results)


def print_table(results: list[dict[str, Any]]) -> None:
    print("\n" + "=" * 88)
    print(
        f"{'instance':>8} | {'CoT score':>9} | {'GoT score':>9} | {'Adaptive score':>14} | "
        f"{'GoT calls':>9} | {'Adaptive calls':>14}"
    )
    print("-" * 88)
    for r in results:
        print(
            f"{r['instance_id']:>8} | {r['cot']['evaluation']['partial_score']:>9.3f} | "
            f"{r['got']['evaluation']['partial_score']:>9.3f} | "
            f"{r['adaptive']['evaluation']['partial_score']:>14.3f} | "
            f"{r['got']['total_llm_calls']:>9} | {r['adaptive']['total_llm_calls']:>14}"
        )
    print("=" * 88)


def print_summary(results: list[dict[str, Any]]) -> None:
    n = len(results)
    avg_cot_score = sum(r["cot"]["evaluation"]["partial_score"] for r in results) / n
    avg_got_score = sum(r["got"]["evaluation"]["partial_score"] for r in results) / n
    avg_adaptive_score = sum(r["adaptive"]["evaluation"]["partial_score"] for r in results) / n

    avg_got_calls = sum(r["got"]["total_llm_calls"] for r in results) / n
    avg_adaptive_calls = sum(r["adaptive"]["total_llm_calls"] for r in results) / n

    print("\nSummary:")
    print(f"  Avg CoT score      : {avg_cot_score:.3f}")
    print(f"  Avg GoT score      : {avg_got_score:.3f}  (avg calls: {avg_got_calls:.1f})")
    print(f"  Avg Adaptive score : {avg_adaptive_score:.3f}  (avg calls: {avg_adaptive_calls:.1f})")


def save_results(results: list[dict[str, Any]]) -> None:
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nFull results saved to {RESULTS_PATH}")


def draw_score_chart(results: list[dict[str, Any]]) -> None:
    instance_ids = [r["instance_id"] for r in results]
    cot_scores = [r["cot"]["evaluation"]["partial_score"] for r in results]
    got_scores = [r["got"]["evaluation"]["partial_score"] for r in results]
    adaptive_scores = [r["adaptive"]["evaluation"]["partial_score"] for r in results]

    x = list(range(len(instance_ids)))
    width = 0.25

    plt.figure(figsize=(11, 6))
    plt.bar([i - width for i in x], cot_scores, width=width, label="CoT", color="#1f77b4")
    plt.bar(x, got_scores, width=width, label="GoT", color="#2ca02c")
    plt.bar([i + width for i in x], adaptive_scores, width=width, label="AdaptivePruningGoT", color="#9467bd")
    plt.xticks(x, [str(i) for i in instance_ids])
    plt.xlabel("Instance")
    plt.ylabel("Partial score")
    plt.title("Sorting partial score — CoT vs GoT vs AdaptivePruningGoT")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.savefig(CHART_PATH, dpi=150)
    plt.close()
    print(f"Saved adaptive comparison chart to {CHART_PATH}")


if __name__ == "__main__":
    main()
