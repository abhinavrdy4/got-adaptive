"""GoT extension that adaptively relaxes its pruning threshold to guarantee
a minimum number of surviving nodes at each depth."""

from __future__ import annotations

from got.controller import GoTController
from got.graph import ThoughtGraph
from got.llm import OpenAILLM


class AdaptivePruningGoT(GoTController):
    """Prunes with `prune_threshold`, then — if too few nodes survive — backs
    the threshold off by `threshold_step` and retries, down to a floor of 0.1,
    until at least `min_survivors` nodes remain active."""

    def __init__(
        self,
        llm: OpenAILLM,
        max_depth: int = 4,
        branching_factor: int = 2,
        prune_threshold: float = 0.4,
        min_survivors: int = 2,
        threshold_step: float = 0.1,
    ):
        super().__init__(llm, max_depth=max_depth, branching_factor=branching_factor, prune_threshold=prune_threshold)
        self.min_survivors = min_survivors
        self.threshold_step = threshold_step

    def _should_prune(
        self,
        graph: ThoughtGraph,
        node_ids: list[str],
        llm: OpenAILLM,
        task_context: str,
    ) -> int:
        threshold = self.prune_threshold

        while True:
            pruned_ids = [nid for nid in node_ids if graph.get_node(nid).score < threshold]
            survivors = len(node_ids) - len(pruned_ids)

            if survivors >= self.min_survivors or threshold <= 0.1:
                break
            threshold = round(threshold - self.threshold_step, 10)
            threshold = max(threshold, 0.1)

        for nid in pruned_ids:
            graph.prune_node(nid)
            graph.get_node(nid).metadata["pruned_at_threshold"] = threshold

        return len(pruned_ids)
