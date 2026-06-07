"""GoT variant that resolves close pruning calls via an LLM debate between nodes."""

from __future__ import annotations

from typing import Any

from got.controller import GoTController
from got.graph import ThoughtGraph
from got.llm import OpenAILLM

CLOSE_SCORE_MARGIN = 0.2


class DebateGoT(GoTController):
    """When two same-depth nodes have scores within CLOSE_SCORE_MARGIN of each
    other and at least one would be pruned by the raw threshold, instead of
    pruning by score alone, asks the LLM to judge which reasoning is better and
    keeps the winner. Nodes that aren't part of a close pair are pruned by the
    normal score-threshold rule."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.debate_count = 0
        self.debate_log: list[dict[str, Any]] = []
        self._debate_llm_calls = 0

    def debate(
        self,
        node_a,
        node_b,
        llm: OpenAILLM,
        task_context: str,
    ) -> tuple[Any, Any, str]:
        """Asks the LLM to judge which of two thoughts is more correct.
        Returns (winner_node, loser_node, reason)."""
        prompt = (
            f"Node A says: {node_a.content}\n"
            f"Node B says: {node_b.content}\n"
            f"For the task of {task_context}, which reasoning is more correct "
            f"and why? Answer with just 'A' or 'B' and one sentence reason."
        )

        response = llm.call(
            prompt,
            system="You are an impartial judge comparing two lines of reasoning.",
        )
        self._debate_llm_calls += 1

        normalized = response.strip().upper()
        if normalized.startswith("B"):
            return node_b, node_a, response.strip()
        return node_a, node_b, response.strip()

    def _should_prune(
        self,
        graph: ThoughtGraph,
        node_ids: list[str],
        llm: OpenAILLM,
        task_context: str,
    ) -> int:
        nodes = [graph.get_node(nid) for nid in node_ids]
        decided: set[str] = set()
        pruned = 0

        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                node_a, node_b = nodes[i], nodes[j]
                if node_a.id in decided or node_b.id in decided:
                    continue

                close = abs(node_a.score - node_b.score) <= CLOSE_SCORE_MARGIN
                would_prune = (
                    node_a.score < self.prune_threshold
                    or node_b.score < self.prune_threshold
                )
                if not (close and would_prune):
                    continue

                winner, loser, reason = self.debate(node_a, node_b, llm, task_context)
                graph.prune_node(loser.id)
                decided.add(node_a.id)
                decided.add(node_b.id)
                pruned += 1
                self.debate_count += 1
                self.debate_log.append({
                    "node_a_id": node_a.id,
                    "node_b_id": node_b.id,
                    "winner_id": winner.id,
                    "loser_id": loser.id,
                    "reason": reason,
                })

        for node in nodes:
            if node.id in decided:
                continue
            if node.score < self.prune_threshold:
                graph.prune_node(node.id)
                pruned += 1

        return pruned

    def run(self, task_prompt: str, initial_thought: str) -> dict[str, Any]:
        self.debate_count = 0
        self.debate_log = []
        self._debate_llm_calls = 0

        result = super().run(task_prompt, initial_thought)

        result["total_llm_calls"] += self._debate_llm_calls
        result["stats"]["debate_count"] = self.debate_count
        result["stats"]["debate_log"] = self.debate_log

        return result
