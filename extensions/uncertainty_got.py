"""GoT variant that adapts branching factor to the model's self-reported uncertainty."""

from __future__ import annotations

from typing import Any

from got.controller import GoTController
from got.graph import ThoughtGraph, ThoughtNode
from got.operations import aggregate, generate, score

CONFIDENT_THRESHOLD = 0.3
CONFUSED_THRESHOLD = 0.6

UNCERTAINTY_BRANCHES = {
    "confident": 1,   # uncertainty < 0.3 -> go deeper, don't branch
    "normal": 2,      # 0.3 <= uncertainty <= 0.6 -> normal branching
    "confused": 3,    # uncertainty > 0.6 -> explore more
}


class UncertaintyGoT(GoTController):
    """Before expanding a leaf, estimates the model's uncertainty about it and
    chooses the branching factor accordingly: confident -> 1, normal -> 2,
    confused -> 3. Everything else mirrors GoTController."""

    def _uncertainty_tier(self, uncertainty: float) -> str:
        if uncertainty < CONFIDENT_THRESHOLD:
            return "confident"
        if uncertainty <= CONFUSED_THRESHOLD:
            return "normal"
        return "confused"

    def run(self, task_prompt: str, initial_thought: str) -> dict[str, Any]:
        graph = ThoughtGraph()
        total_llm_calls = 0
        tier_counts = {"confident": 0, "normal": 0, "confused": 0}
        stats: dict[str, Any] = {"depth_stats": [], "uncertainty_tiers": tier_counts}

        root = ThoughtNode(content=initial_thought, depth=0)
        graph.add_node(root)

        score(graph, root.id, self.llm, task_prompt)
        total_llm_calls += 1

        depth = 0
        while depth < self.max_depth:
            leaves = [n for n in graph.get_leaves() if n.depth == depth]
            if not leaves:
                break
            if len(leaves) == 1 and depth > 0:
                break

            new_node_ids: list[str] = []
            for leaf in leaves:
                uncertainty = self.llm.estimate_uncertainty(f"{task_prompt}\n{leaf.content}")
                total_llm_calls += 2  # estimate_uncertainty samples the LLM twice

                tier = self._uncertainty_tier(uncertainty)
                tier_counts[tier] += 1
                n_branches = UNCERTAINTY_BRANCHES[tier]

                children = generate(
                    graph, leaf.id, self.llm, task_prompt, n_branches=n_branches
                )
                total_llm_calls += 1
                new_node_ids.extend(c.id for c in children)

            for nid in new_node_ids:
                score(graph, nid, self.llm, task_prompt)
                total_llm_calls += 1

            pruned = self._should_prune(graph, new_node_ids, self.llm, task_prompt)

            stats["depth_stats"].append({
                "depth": depth + 1,
                "expanded_from": len(leaves),
                "generated": len(new_node_ids),
                "pruned": pruned,
            })

            depth += 1

        final_leaves = [n for n in graph.get_leaves() if n.depth == depth or n.depth == self.max_depth]
        if not final_leaves:
            final_leaves = graph.get_leaves()

        best_answer_node = None
        if len(final_leaves) > 1:
            top_two = sorted(final_leaves, key=lambda n: n.score, reverse=True)[:2]
            best_answer_node = aggregate(
                graph, [n.id for n in top_two], self.llm, task_prompt
            )
            total_llm_calls += 1
            score(graph, best_answer_node.id, self.llm, task_prompt)
            total_llm_calls += 1
        elif final_leaves:
            best_answer_node = final_leaves[0]

        if best_answer_node is None:
            best_answer_node = graph.get_best_leaf() or root

        stats["total_nodes"] = len(graph.nodes)
        stats["active_nodes"] = len(graph.get_active_nodes())
        stats["final_depth_reached"] = depth

        return {
            "best_answer": best_answer_node.content,
            "graph_dict": graph.to_dict(),
            "total_llm_calls": total_llm_calls,
            "stats": stats,
        }
