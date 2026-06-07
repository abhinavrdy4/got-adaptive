"""4-way comparison: CoT vs base GoT vs UncertaintyGoT vs DebateGoT on sorting."""

# Full 4-way ablation — slow due to uncertainty sampling. Use n=3 for a quick test.

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from tqdm import tqdm

from baselines.cot import ChainOfThought
from extensions.debate_got import DebateGoT
from extensions.uncertainty_got import UncertaintyGoT
from got.controller import GoTController
from got.llm import OpenAILLM
from tasks.sorting import SortingTask

ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = ROOT / "results" / "extension_results.json"

NUM_INSTANCES = 10
LIST_SIZE = 6
SEED = 42

GOT_MAX_DEPTH = 3
GOT_BRANCHING = 2
GOT_PRUNE_THRESHOLD = 0.4


def main() -> None:
    load_dotenv(ROOT / ".env")
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not found. Add it to .env")

    llm = OpenAILLM()

    methods: dict[str, Any] = {
        "CoT": ChainOfThought(llm),
        "GoT": GoTController(
            llm, max_depth=GOT_MAX_DEPTH, branching_factor=GOT_BRANCHING, prune_threshold=GOT_PRUNE_THRESHOLD
        ),
        "UncertaintyGoT": UncertaintyGoT(
            llm, max_depth=GOT_MAX_DEPTH, branching_factor=GOT_BRANCHING, prune_threshold=GOT_PRUNE_THRESHOLD
        ),
        "DebateGoT": DebateGoT(
            llm, max_depth=GOT_MAX_DEPTH, branching_factor=GOT_BRANCHING, prune_threshold=GOT_PRUNE_THRESHOLD
        ),
    }

    instances = SortingTask.generate_instances(n=NUM_INSTANCES, list_size=LIST_SIZE, seed=SEED)

    # records[method_name] -> list of per-instance result dicts
    records: dict[str, list[dict[str, Any]]] = {name: [] for name in methods}

    for i, instance in enumerate(tqdm(instances, desc="Running 4-way comparison")):
        input_list = instance["input_list"]
        ground_truth = instance["correct_output"]
        prompt = SortingTask.build_task_prompt(input_list)
        initial_thought = f"Input list to sort: {input_list}"

        for name, runner in methods.items():
            if name == "CoT":
                out = runner.run(prompt)
                answer_text = out["answer"]
                total_calls = out["total_llm_calls"]
                extra = {}
            else:
                out = runner.run(prompt, initial_thought=initial_thought)
                answer_text = out["best_answer"]
                total_calls = out["total_llm_calls"]
                extra = {"stats": out["stats"]}

            parsed = SortingTask.extract_answer(answer_text)
            evaluation = SortingTask.evaluate(parsed, ground_truth)

            records[name].append({
                "instance_id": i,
                "input_list": input_list,
                "ground_truth": ground_truth,
                "raw_answer": answer_text,
                "parsed_answer": parsed,
                "evaluation": evaluation,
                "total_llm_calls": total_calls,
                **extra,
            })

    comparison = build_comparison(records)
    print_comparison_table(comparison)
    save_results(records, comparison)


def build_comparison(records: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Computes avg score / avg llm calls and win/tie/loss counts vs CoT for each method."""
    cot_scores = [r["evaluation"]["partial_score"] for r in records["CoT"]]

    comparison = []
    for name, recs in records.items():
        scores = [r["evaluation"]["partial_score"] for r in recs]
        avg_score = sum(scores) / len(scores)
        avg_calls = sum(r["total_llm_calls"] for r in recs) / len(recs)

        wins = ties = losses = 0
        if name != "CoT":
            for cot_s, method_s in zip(cot_scores, scores):
                if method_s > cot_s:
                    wins += 1
                elif method_s == cot_s:
                    ties += 1
                else:
                    losses += 1

        comparison.append({
            "method": name,
            "avg_score": avg_score,
            "avg_llm_calls": avg_calls,
            "wins_vs_cot": wins,
            "ties_vs_cot": ties,
            "losses_vs_cot": losses,
        })

    return comparison


def print_comparison_table(comparison: list[dict[str, Any]]) -> None:
    print("\n" + "=" * 86)
    print(
        f"{'method':>16} | {'avg_score':>10} | {'avg_llm_calls':>13} | "
        f"{'wins_vs_cot':>11} | {'ties_vs_cot':>11} | {'losses_vs_cot':>13}"
    )
    print("-" * 86)
    for row in comparison:
        print(
            f"{row['method']:>16} | {row['avg_score']:>10.3f} | {row['avg_llm_calls']:>13.1f} | "
            f"{row['wins_vs_cot']:>11} | {row['ties_vs_cot']:>11} | {row['losses_vs_cot']:>13}"
        )
    print("=" * 86)


def save_results(records: dict[str, list[dict[str, Any]]], comparison: list[dict[str, Any]]) -> None:
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump({"comparison": comparison, "records": records}, f, indent=2)
    print(f"\nFull results saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
