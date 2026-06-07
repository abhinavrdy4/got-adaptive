"""Core Graph-of-Thoughts operations: generate, score, aggregate, validate."""

from __future__ import annotations

import re

from got.graph import ThoughtGraph, ThoughtNode
from got.llm import OpenAILLM


def _build_context_block(task_context: str) -> str:
    return f"Task:\n{task_context}\n" if task_context else ""


def generate(
    graph: ThoughtGraph,
    node_id: str,
    llm: OpenAILLM,
    task_context: str,
    n_branches: int = 2,
) -> list[ThoughtNode]:
    """Ask the LLM for n_branches distinct next reasoning steps from the given
    node's content, parse them as a numbered list, and add them as children."""
    node = graph.get_node(node_id)

    prompt = (
        f"{_build_context_block(task_context)}"
        f"Current reasoning so far:\n{node.content}\n\n"
        f"Propose {n_branches} distinct, concrete next reasoning steps that "
        f"continue this line of thought toward solving the task. "
        f"Each step should take a different approach or angle.\n"
        f"Format your answer as a numbered list:\n"
        f"1. <first next step>\n"
        f"2. <second next step>\n"
        f"...\n"
        f"Do not include anything other than the numbered list."
    )

    response = llm.call(
        prompt,
        system="You are a careful step-by-step reasoner generating candidate next steps.",
    )

    branches = _parse_numbered_list(response, n_branches)

    new_nodes = []
    for branch_text in branches:
        child = ThoughtNode(
            content=branch_text,
            depth=node.depth + 1,
            parent_ids=[node.id],
        )
        graph.add_node(child)
        new_nodes.append(child)

    return new_nodes


def _parse_numbered_list(text: str, expected: int) -> list[str]:
    """Parse a numbered list like '1. foo\n2. bar' into ['foo', 'bar'].
    Falls back to splitting non-empty lines if no numbering is found."""
    pattern = re.compile(r"^\s*\d+[.)]\s*(.+)$", re.MULTILINE)
    matches = [m.strip() for m in pattern.findall(text)]

    if not matches:
        matches = [line.strip() for line in text.splitlines() if line.strip()]

    if not matches:
        matches = [text.strip()]

    # Pad by repeating the last item if the LLM produced fewer than requested.
    while len(matches) < expected:
        matches.append(matches[-1])

    return matches[:expected]


def score(
    graph: ThoughtGraph,
    node_id: str,
    llm: OpenAILLM,
    task_context: str,
) -> float:
    """Ask the LLM to rate a thought from 0.0 (way off track) to 1.0 (correct
    and making great progress). Parses a float out of the response, stores it
    on the node, and returns it."""
    node = graph.get_node(node_id)

    prompt = (
        f"{_build_context_block(task_context)}"
        f"Reasoning step to evaluate:\n{node.content}\n\n"
        f"Rate how correct and how much progress this reasoning step makes "
        f"toward solving the task, on a scale from 0.0 (incorrect / no progress) "
        f"to 1.0 (correct and significant progress).\n"
        f"Respond with ONLY a single number between 0.0 and 1.0."
    )

    response = llm.call(
        prompt,
        system="You are a strict evaluator of reasoning quality. Respond with only a number.",
    )

    value = _parse_float(response)
    node.score = value
    return value


def _parse_float(text: str) -> float:
    match = re.search(r"(\d*\.?\d+)", text)
    if not match:
        return 0.0
    try:
        value = float(match.group(1))
    except ValueError:
        return 0.0
    return max(0.0, min(1.0, value))


def aggregate(
    graph: ThoughtGraph,
    node_ids: list[str],
    llm: OpenAILLM,
    task_context: str,
) -> ThoughtNode:
    """Ask the LLM to synthesize multiple thought contents into a single best
    combined thought, and add it as a new node with all given nodes as parents."""
    nodes = [graph.get_node(nid) for nid in node_ids]

    contents_block = "\n\n".join(
        f"Thought {i + 1}:\n{n.content}" for i, n in enumerate(nodes)
    )

    prompt = (
        f"{_build_context_block(task_context)}"
        f"Here are several candidate reasoning paths:\n\n{contents_block}\n\n"
        f"Synthesize these into a single best combined thought that captures "
        f"the strongest ideas from each and moves toward a final answer to the task. "
        f"Respond with only the synthesized thought."
    )

    response = llm.call(
        prompt,
        system="You are an expert at combining partial reasoning into a coherent whole.",
    )

    max_depth = max(n.depth for n in nodes)
    new_node = ThoughtNode(
        content=response.strip(),
        depth=max_depth + 1,
        parent_ids=list(node_ids),
    )
    graph.add_node(new_node)
    return new_node


def validate(
    graph: ThoughtGraph,
    node_id: str,
    llm: OpenAILLM,
    task_context: str,
) -> bool:
    """Ask the LLM a yes/no question about whether the thought is on the right
    track, and parse the boolean answer."""
    node = graph.get_node(node_id)

    prompt = (
        f"{_build_context_block(task_context)}"
        f"Reasoning step to check:\n{node.content}\n\n"
        f"Is this reasoning step on the right track toward correctly solving "
        f"the task? Answer with only 'yes' or 'no'."
    )

    response = llm.call(
        prompt,
        system="You are a strict validator. Respond with only 'yes' or 'no'.",
    )

    normalized = response.strip().lower()
    return normalized.startswith("y")
