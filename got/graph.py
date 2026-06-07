"""Graph-of-Thoughts data structures."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4


@dataclass
class ThoughtNode:
    content: str
    score: float = 0.0
    depth: int = 0
    parent_ids: list[str] = field(default_factory=list)
    children_ids: list[str] = field(default_factory=list)
    is_pruned: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: str(uuid4()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "score": self.score,
            "depth": self.depth,
            "parent_ids": list(self.parent_ids),
            "children_ids": list(self.children_ids),
            "is_pruned": self.is_pruned,
            "metadata": dict(self.metadata),
        }


class ThoughtGraph:
    """Mutable directed graph of ThoughtNodes."""

    def __init__(self):
        self.nodes: dict[str, ThoughtNode] = {}

    def add_node(self, node: ThoughtNode) -> str:
        self.nodes[node.id] = node
        for parent_id in node.parent_ids:
            parent = self.nodes.get(parent_id)
            if parent is not None and node.id not in parent.children_ids:
                parent.children_ids.append(node.id)
        return node.id

    def get_node(self, id: str) -> ThoughtNode:
        return self.nodes[id]

    def get_active_nodes(self) -> list[ThoughtNode]:
        return [n for n in self.nodes.values() if not n.is_pruned]

    def get_leaves(self) -> list[ThoughtNode]:
        return [
            n for n in self.nodes.values()
            if not n.is_pruned and not n.children_ids
        ]

    def prune_node(self, id: str) -> None:
        self.nodes[id].is_pruned = True

    def get_path_to_root(self, id: str) -> list[ThoughtNode]:
        """Returns the path from the root ancestor to the given node (inclusive),
        following the first parent at each step."""
        path = [self.nodes[id]]
        current = self.nodes[id]
        while current.parent_ids:
            current = self.nodes[current.parent_ids[0]]
            path.append(current)
        path.reverse()
        return path

    def to_dict(self) -> dict[str, Any]:
        return {"nodes": [n.to_dict() for n in self.nodes.values()]}

    def get_best_leaf(self) -> ThoughtNode | None:
        leaves = self.get_leaves()
        if not leaves:
            return None
        return max(leaves, key=lambda n: n.score)
