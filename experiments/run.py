"""Compare Chain-of-Thought vs Graph-of-Thoughts on several benchmarks."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from tqdm import tqdm

from baselines.cot import ChainOfThought
from got.controller import GoTController
from got.llm import OpenAILLM
from tasks.math_problems import MathProblemsTask
from tasks.set_intersection import SetIntersectionTask
from tasks.sorting import SortingTask

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"

NUM_INSTANCES = 10
LIST_SIZE = 6
HARD_LIST_SIZE = 12
GOT_MAX_DEPTH = 3
GOT_BRANCHING = 2


def _require_api_key() -> None:
    load_dotenv(ROOT / ".env")
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not found. Add it to .env")


def _make_runners() -> tuple[ChainOfThought, GoTController]:
    llm = OpenAILLM()
    cot = ChainOfThought(llm)
    got = GoTController(llm, max_depth=GOT_MAX_DEPTH, branching_factor=GOT_BRANCHING)
    return cot, got


# ---------------------------------------------------------------------------
# Sorting experiments (default + hard variant)
# ---------------------------------------------------------------------------

def _run_sorting_like(
    *,
    n: int,
    list_size: int,
    results_filename: str,
    desc: str,
) -> list[dict]:
    _require_api_key()
    cot, got = _make_runners()

    instances = SortingTask.generate_instances(n=n, list_size=list_size)
    results = []

    for i, instance in enumerate(tqdm(instances, desc=desc)):
        input_list = instance["input_list"]
        ground_truth = instance["correct_output"]
        prompt = SortingTask.build_task_prompt(input_list)

        cot_result = cot.run(prompt)
        cot_answer = SortingTask.extract_answer(cot_result["answer"])
        cot_eval = SortingTask.evaluate(cot_answer, ground_truth)

        got_result = got.run(prompt, initial_thought=f"Input list to sort: {input_list}")
        got_answer = SortingTask.extract_answer(got_result["best_answer"])
        got_eval = SortingTask.evaluate(got_answer, ground_truth)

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
                "graph": got_result["graph_dict"],
            },
        })

    print_comparison_table(results)
    print_summary(results)
    save_results(results, results_filename)
    return results


def run_sorting_experiment() -> list[dict]:
    """Default sorting experiment: list_size=6, 10 instances."""
    return _run_sorting_like(
        n=NUM_INSTANCES,
        list_size=LIST_SIZE,
        results_filename="experiment_results.json",
        desc="Running sorting experiment",
    )


def run_hard_experiment() -> list[dict]:
    """Harder sorting experiment: longer lists (list_size=12), 10 instances."""
    return _run_sorting_like(
        n=NUM_INSTANCES,
        list_size=HARD_LIST_SIZE,
        results_filename="hard_experiment_results.json",
        desc="Running hard sorting experiment",
    )


# ---------------------------------------------------------------------------
# Set-intersection experiment
# ---------------------------------------------------------------------------

def run_set_intersection_experiment() -> list[dict]:
    """Set-intersection experiment: 10 pairs of 8-element sets (values 1-20).
    Metric is exact match — did the model find all and only the common elements."""
    _require_api_key()
    cot, got = _make_runners()

    instances = SetIntersectionTask.generate_instances(n=10, set_size=8, max_val=20)
    results = []

    for i, instance in enumerate(tqdm(instances, desc="Running set-intersection experiment")):
        set_a = instance["set_a"]
        set_b = instance["set_b"]
        ground_truth = instance["correct_output"]
        prompt = SetIntersectionTask.build_task_prompt(set_a, set_b)

        cot_result = cot.run(prompt)
        cot_answer = SetIntersectionTask.extract_answer(cot_result["answer"])
        cot_eval = SetIntersectionTask.evaluate(cot_answer, ground_truth)

        got_result = got.run(
            prompt,
            initial_thought=f"Set A: {set_a}\nSet B: {set_b}",
        )
        got_answer = SetIntersectionTask.extract_answer(got_result["best_answer"])
        got_eval = SetIntersectionTask.evaluate(got_answer, ground_truth)

        results.append({
            "instance_id": i,
            "set_a": set_a,
            "set_b": set_b,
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
                "graph": got_result["graph_dict"],
            },
        })

    print_set_intersection_table(results)
    print_set_intersection_summary(results)
    save_results(results, "set_intersection_results.json")
    return results


def print_set_intersection_table(results: list[dict]) -> None:
    print("\n" + "=" * 52)
    print(f"{'instance':>8} | {'CoT match':>10} | {'GoT match':>10} | {'GoT calls':>10}")
    print("-" * 52)
    for r in results:
        cot_match = r["cot"]["evaluation"]["exact_match"]
        got_match = r["got"]["evaluation"]["exact_match"]
        got_calls = r["got"]["total_llm_calls"]
        print(f"{r['instance_id']:>8} | {str(cot_match):>10} | {str(got_match):>10} | {got_calls:>10}")
    print("=" * 52)


def print_set_intersection_summary(results: list[dict]) -> None:
    n = len(results)
    cot_acc = sum(r["cot"]["evaluation"]["exact_match"] for r in results) / n
    got_acc = sum(r["got"]["evaluation"]["exact_match"] for r in results) / n
    avg_got_calls = sum(r["got"]["total_llm_calls"] for r in results) / n

    print("\nSummary:")
    print(f"  CoT exact-match accuracy : {cot_acc:.3f}")
    print(f"  GoT exact-match accuracy : {got_acc:.3f}")
    print(f"  Avg GoT LLM calls        : {avg_got_calls:.1f}")


# ---------------------------------------------------------------------------
# Math word-problem experiment
# ---------------------------------------------------------------------------

def run_math_experiment() -> list[dict]:
    """Math word-problem experiment: 10 multi-step arithmetic problems with
    programmatically known correct answers (shopping/work-rate/expense-split)."""
    _require_api_key()
    cot, got = _make_runners()

    instances = MathProblemsTask.generate_instances(n=NUM_INSTANCES, seed=42)
    results = []

    for i, instance in enumerate(tqdm(instances, desc="Running math experiment")):
        problem_text = instance["problem_text"]
        ground_truth = instance["correct_answer"]
        template_type = instance["template_type"]
        prompt = MathProblemsTask.build_task_prompt(problem_text)

        cot_result = cot.run(prompt)
        cot_answer = MathProblemsTask.extract_answer(cot_result["answer"])
        cot_eval = MathProblemsTask.evaluate(cot_answer, ground_truth)

        got_result = got.run(prompt, initial_thought=f"Problem: {problem_text}")
        got_answer = MathProblemsTask.extract_answer(got_result["best_answer"])
        got_eval = MathProblemsTask.evaluate(got_answer, ground_truth)

        results.append({
            "instance_id": i,
            "problem_text": problem_text,
            "template_type": template_type,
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
                "graph": got_result["graph_dict"],
            },
        })

    print_math_comparison_table(results)
    print_math_summary(results)
    save_results(results, "math_results.json")
    return results


def print_math_comparison_table(results: list[dict]) -> None:
    print("\n" + "=" * 92)
    print(
        f"{'instance':>8} | {'template':>20} | {'correct_answer':>14} | "
        f"{'CoT score':>10} | {'GoT score':>10} | {'GoT calls':>10}"
    )
    print("-" * 92)
    for r in results:
        cot_score = r["cot"]["evaluation"]["partial_score"]
        got_score = r["got"]["evaluation"]["partial_score"]
        got_calls = r["got"]["total_llm_calls"]
        print(
            f"{r['instance_id']:>8} | {r['template_type']:>20} | {r['ground_truth']:>14.2f} | "
            f"{cot_score:>10.2f} | {got_score:>10.2f} | {got_calls:>10}"
        )
    print("=" * 92)


def print_math_summary(results: list[dict]) -> None:
    n = len(results)
    avg_cot = sum(r["cot"]["evaluation"]["partial_score"] for r in results) / n
    avg_got = sum(r["got"]["evaluation"]["partial_score"] for r in results) / n
    avg_got_calls = sum(r["got"]["total_llm_calls"] for r in results) / n

    print("\nSummary:")
    print(f"  Avg CoT partial score : {avg_cot:.3f}")
    print(f"  Avg GoT partial score : {avg_got:.3f}")
    print(f"  Avg GoT LLM calls     : {avg_got_calls:.1f}")


# ---------------------------------------------------------------------------
# Shared reporting / persistence helpers
# ---------------------------------------------------------------------------

def print_comparison_table(results: list[dict]) -> None:
    print("\n" + "=" * 64)
    print(f"{'instance':>8} | {'CoT score':>10} | {'GoT score':>10} | {'GoT calls':>10}")
    print("-" * 64)
    for r in results:
        cot_score = r["cot"]["evaluation"]["partial_score"]
        got_score = r["got"]["evaluation"]["partial_score"]
        got_calls = r["got"]["total_llm_calls"]
        print(f"{r['instance_id']:>8} | {cot_score:>10.2f} | {got_score:>10.2f} | {got_calls:>10}")
    print("=" * 64)


def print_summary(results: list[dict]) -> None:
    n = len(results)
    avg_cot = sum(r["cot"]["evaluation"]["partial_score"] for r in results) / n
    avg_got = sum(r["got"]["evaluation"]["partial_score"] for r in results) / n
    avg_got_calls = sum(r["got"]["total_llm_calls"] for r in results) / n

    print("\nSummary:")
    print(f"  Avg CoT partial score : {avg_cot:.3f}")
    print(f"  Avg GoT partial score : {avg_got:.3f}")
    print(f"  Avg GoT LLM calls     : {avg_got_calls:.1f}")


def save_results(results: list[dict], filename: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / filename
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nFull results saved to {path}")


EXPERIMENTS = {
    "sorting": run_sorting_experiment,
    "hard": run_hard_experiment,
    "set_intersection": run_set_intersection_experiment,
    "math": run_math_experiment,
}


def main() -> None:
    if len(sys.argv) <= 1:
        # Default: run the two core comparisons (sorting + math).
        run_sorting_experiment()
        run_math_experiment()
        return

    name = sys.argv[1]
    if name == "all":
        for runner in EXPERIMENTS.values():
            runner()
        return
    if name not in EXPERIMENTS:
        raise SystemExit(f"Unknown experiment '{name}'. Choose from: {', '.join(EXPERIMENTS)}, all")
    EXPERIMENTS[name]()


if __name__ == "__main__":
    main()
