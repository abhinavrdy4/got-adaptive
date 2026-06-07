# got-adaptive: Adaptive Graph of Thoughts

## Overview

Graph of Thoughts (GoT) is a prompting framework that models an LLM's reasoning
as an explicit graph of "thoughts" — intermediate steps that can be generated,
scored, refined, pruned, and merged — rather than the single chain that Chain-of-
Thought (CoT) produces. This repo implements a working GoT pipeline (graph data
structure, generate/score/aggregate/validate operations, and a controller that
drives the expand-score-prune loop) and benchmarks it against a CoT baseline on
sorting and set-intersection tasks. On top of the base implementation, it adds
two adaptive extensions that let the controller change its own behavior at
run time based on signals from the model itself: **uncertainty-driven branching**
(branch more when the model is unsure, less when it's confident) and
**adversarial debate pruning** (when two candidate thoughts score too close to
call, have the model argue it out instead of pruning on a raw threshold).

## Paper

Graph of Thoughts: Solving Elaborate Problems with Large Language Models
Besta et al., AAAI 2024. arXiv: [2308.09687](https://arxiv.org/abs/2308.09687)

## Project Structure

- **`got/`** — Core GoT implementation: `llm.py` (OpenAI chat wrapper +
  uncertainty estimation), `graph.py` (`ThoughtNode` / `ThoughtGraph` data
  structures), `operations.py` (`generate`, `score`, `aggregate`, `validate`),
  and `controller.py` (`GoTController`, the expand → score → prune → aggregate
  loop).
- **`baselines/`** — Reference methods to compare GoT against, currently
  `cot.py` (single-shot Chain-of-Thought with a "let's think step by step"
  prompt).
- **`tasks/`** — Benchmark task definitions: instance generation, prompt
  building, answer extraction, and evaluation metrics. Includes `sorting.py`
  (GoT paper's sorting benchmark) and `set_intersection.py`.
- **`extensions/`** — Adaptive subclasses of `GoTController` that change
  controller behavior based on model feedback: `uncertainty_got.py`
  (`UncertaintyGoT`) and `debate_got.py` (`DebateGoT`).
- **`experiments/`** — Runnable scripts that wire tasks, baselines, GoT, and
  extensions together, print comparison tables, and persist results:
  `run.py` (CoT vs base GoT), `run_extensions.py` (4-way ablation), and
  `visualize_graph.py` (plots).
- **`results/`** — JSON result dumps and generated PNG charts/graphs from the
  experiment scripts.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # then add your key
```

Add your key to `.env`:

```
OPENAI_API_KEY=your_key_here
```

## Running Experiments

```bash
PYTHONPATH=. python3 experiments/run.py             # base CoT vs GoT
PYTHONPATH=. python3 experiments/run_extensions.py  # ablation study
PYTHONPATH=. python3 experiments/visualize_graph.py # generate plots
```

## Extensions Implemented

1. **Uncertainty-Driven Expansion (Path 1)** — Before expanding a leaf, the
   controller samples the LLM twice on the same prompt and measures Jaccard
   disagreement between the responses as an uncertainty proxy. Confident nodes
   (`uncertainty < 0.3`) branch once and go deeper; uncertain nodes (`> 0.6`)
   branch into 3 to explore more alternatives; everything in between uses the
   normal branching factor.

2. **Adversarial Debate Pruning (Path 4)** — When pruning, if two same-depth
   nodes score within 0.2 of each other and at least one would normally be cut,
   the controller has the LLM directly compare both thoughts and pick the
   stronger one ("A or B and why") instead of trusting the raw scores. The
   debate's winner survives, the loser is pruned, and every debate and its
   outcome is logged in `stats`.

## Key Results

TABLE_HERE

## Key Finding

On simple, well-specified tasks like sorting short lists, plain CoT often
matches or beats base GoT despite GoT making many more LLM calls. The reason is
that GoT's advantage comes from exploring multiple reasoning paths and pruning
bad ones — but that machinery only pays off when a single chain of thought is
likely to go wrong, i.e. on problems with real branching complexity (long lists,
ambiguous merges, multi-step combinatorics). For a 6-element sort, one careful
CoT pass is usually enough to get it right, so GoT's extra generate/score/prune
overhead buys little beyond cost. This motivates the adaptive extensions in this
repo: instead of always paying for a wide graph search, the controller should
size its exploration to the model's actual uncertainty about the problem,
spending extra calls only where the task is hard enough to need them.
