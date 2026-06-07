"""Controller that orchestrates the Graph-of-Thoughts reasoning loop."""

from __future__ import annotations

from typing import Any

from got.graph import ThoughtGraph, ThoughtNode
from got.llm import OpenAILLM
from got.operations import aggregate, generate, score


class GoTController:
    """Drives the generate -> score -> prune -> aggregate loop over a ThoughtGraph."""

    def __init__(
        self,
        llm: OpenAILLM,
        max_depth: int = 4,
        branching_factor: int = 2,
        prune_threshold: float = 0.4,
    ):
        self.llm = llm
        self.max_depth = max_depth
        self.branching_factor = branching_factor
        self.prune_threshold = prune_threshold

    def _should_prune(
        self,
        graph: ThoughtGraph,
        node_ids: list[str],
        llm: OpenAILLM,
        task_context: str,
    ) -> int:
        """Decide which freshly-scored nodes to prune. Base policy: prune any
        node whose score falls below `prune_threshold`. Returns the number of
        nodes pruned. Subclasses can override to use a smarter policy."""
        pruned = 0
        for nid in node_ids:
            node = graph.get_node(nid)
            if node.score < self.prune_threshold:
                graph.prune_node(nid)
                pruned += 1
        return pruned

    def run(self, task_prompt: str, initial_thought: str) -> dict[str, Any]:
        graph = ThoughtGraph()
        total_llm_calls = 0
        stats: dict[str, Any] = {"depth_stats": []}

        root = ThoughtNode(content=initial_thought, depth=0)
        graph.add_node(root)

        # Score the root so it can be a candidate leaf if nothing expands.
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
                children = generate(
                    graph, leaf.id, self.llm, task_prompt, n_branches=self.branching_factor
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
