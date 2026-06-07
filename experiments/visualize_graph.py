"""Visualize a GoT reasoning graph and compare CoT vs GoT scores."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx

ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = ROOT / "results" / "experiment_results.json"
MATH_RESULTS_PATH = ROOT / "results" / "math_results.json"
GRAPH_PNG_PATH = ROOT / "results" / "reasoning_graph.png"
CHART_PNG_PATH = ROOT / "results" / "comparison_chart.png"
MATH_CHART_PNG_PATH = ROOT / "results" / "math_comparison_chart.png"

PRUNED_COLOR = "#d62728"     # red
HIGH_SCORE_COLOR = "#2ca02c"  # green
NORMAL_COLOR = "#7f7f7f"      # gray
HIGH_SCORE_THRESHOLD = 0.7


def load_results(path: Path = RESULTS_PATH) -> list[dict[str, Any]]:
    with open(path) as f:
        return json.load(f)


def find_worst_got_instance(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Returns the result entry whose GoT partial_score is lowest."""
    return min(results, key=lambda r: r["got"]["evaluation"]["partial_score"])


def draw_reasoning_graph(instance: dict[str, Any]) -> None:
    graph_dict = instance["got"]["graph"]
    nodes = graph_dict["nodes"]

    g = nx.DiGraph()
    node_colors = []
    labels = {}

    for node in nodes:
        g.add_node(node["id"])
        labels[node["id"]] = _truncate(node["content"], 30)
        node_colors.append(_node_color(node))

    for node in nodes:
        for child_id in node["children_ids"]:
            g.add_edge(node["id"], child_id)

    pos = _layered_layout(g, nodes)

    plt.figure(figsize=(14, 9))
    nx.draw(
        g,
        pos,
        labels=labels,
        node_color=node_colors,
        node_size=2200,
        font_size=7,
        arrows=True,
        edge_color="#999999",
        with_labels=True,
    )
    plt.title(
        f"Worst GoT reasoning graph — instance {instance['instance_id']} "
        f"(GoT partial score = {instance['got']['evaluation']['partial_score']:.2f})"
    )
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(GRAPH_PNG_PATH, dpi=150)
    plt.close()
    print(f"Saved reasoning graph to {GRAPH_PNG_PATH}")


def _node_color(node: dict[str, Any]) -> str:
    if node["is_pruned"]:
        return PRUNED_COLOR
    if node["score"] >= HIGH_SCORE_THRESHOLD:
        return HIGH_SCORE_COLOR
    return NORMAL_COLOR


def _truncate(text: str, max_len: int) -> str:
    text = " ".join(text.split())
    if len(text) <= max_len:
        return text
    return text[: max_len - 1].rstrip() + "…"


def _layered_layout(g: nx.DiGraph, nodes: list[dict[str, Any]]) -> dict[str, tuple[float, float]]:
    """Lay nodes out left-to-right by depth, stacked vertically within a depth."""
    by_depth: dict[int, list[str]] = {}
    depth_of = {n["id"]: n["depth"] for n in nodes}
    for node_id, depth in depth_of.items():
        by_depth.setdefault(depth, []).append(node_id)

    pos = {}
    for depth, node_ids in by_depth.items():
        count = len(node_ids)
        for i, node_id in enumerate(node_ids):
            y = (i - (count - 1) / 2.0)
            pos[node_id] = (float(depth), float(y))
    return pos


def draw_comparison_chart(
    results: list[dict[str, Any]],
    output_path: Path = CHART_PNG_PATH,
    title: str = "CoT vs GoT — partial score per instance",
) -> None:
    instance_ids = [r["instance_id"] for r in results]
    cot_scores = [r["cot"]["evaluation"]["partial_score"] for r in results]
    got_scores = [r["got"]["evaluation"]["partial_score"] for r in results]

    x = range(len(instance_ids))
    width = 0.35

    plt.figure(figsize=(10, 6))
    plt.bar([i - width / 2 for i in x], cot_scores, width=width, label="CoT", color="#1f77b4")
    plt.bar([i + width / 2 for i in x], got_scores, width=width, label="GoT", color="#2ca02c")
    plt.xticks(list(x), [str(i) for i in instance_ids])
    plt.xlabel("Instance")
    plt.ylabel("Partial score")
    plt.title(title)
    plt.ylim(0, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved comparison chart to {output_path}")


def main() -> None:
    results = load_results(RESULTS_PATH)
    worst = find_worst_got_instance(results)
    draw_reasoning_graph(worst)
    draw_comparison_chart(results, CHART_PNG_PATH, "CoT vs GoT — partial score per instance (sorting)")

    if MATH_RESULTS_PATH.exists():
        math_results = load_results(MATH_RESULTS_PATH)
        draw_comparison_chart(
            math_results,
            MATH_CHART_PNG_PATH,
            "CoT vs GoT — partial score per instance (math word problems)",
        )
    else:
        print(f"Skipping math comparison chart — {MATH_RESULTS_PATH} not found")


if __name__ == "__main__":
    main()
