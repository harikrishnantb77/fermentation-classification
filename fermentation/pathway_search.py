"""
Pathway Search Algorithm
─────────────────────────
  BFS and A* search for multi-step reaction pathways.

  Given a start compound and target compound, iteratively apply
  reaction rules from the ReactionRuleEngine to discover a pathway
  of ≤ MAX_STEPS reactions.

  Scoring:
    • Tanimoto similarity to target
    • Reaction type likelihood (NN confidence)
    • Pathway length penalty

  Outputs ranked pathways with full step-by-step details.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

from .constants import MAX_STEPS, N_BITS
from .features import mol_fingerprint, tanimoto_similarity
from .rule_engine import ReactionRule, ReactionRuleEngine
from .validation import canonical, smiles_match


# ── Data structures ───────────────────────────────────────────────────────────
@dataclass
class PathwayStep:
    """One step in a predicted pathway."""
    step_number:   int
    reaction_type: str
    enzyme:        str
    reactant:      str      # canonical SMILES
    products:      list[str]
    rule_id:       str


@dataclass
class Pathway:
    """A complete predicted pathway from start → target."""
    steps:      list[PathwayStep]
    score:      float
    found:      bool        # whether we reached the target
    similarity: float       # final Tanimoto to target
    length:     int

    def __lt__(self, other: Pathway) -> bool:
        return self.score > other.score  # higher is better


@dataclass(order=True)
class _SearchState:
    """Internal state for the priority queue (A* search)."""
    priority:  float
    compound:  str        = field(compare=False)
    steps:     list       = field(compare=False, default_factory=list)
    visited:   frozenset  = field(compare=False, default_factory=frozenset)
    depth:     int        = field(compare=False, default=0)


# ── Scoring ───────────────────────────────────────────────────────────────────
def pathway_score(similarity: float, length: int,
                  reaction_confidence: float = 1.0) -> float:
    """
    Combined score for ranking pathways.
      similarity:          Tanimoto similarity to target (0–1)
      length:              number of steps (fewer is better)
      reaction_confidence: average NN confidence across steps
    """
    length_penalty = 1.0 / (1.0 + 0.15 * length)
    return similarity * length_penalty * reaction_confidence


# ── BFS Search ────────────────────────────────────────────────────────────────
def bfs_search(
    start_smiles:  str,
    target_smiles: str,
    rule_engine:   ReactionRuleEngine,
    max_steps:     int = MAX_STEPS,
    max_results:   int = 5,
) -> list[Pathway]:
    """
    Breadth-first search through the reaction rule graph.

    Returns up to `max_results` pathways, ranked by score.
    """
    start = canonical(start_smiles)
    target = canonical(target_smiles)
    if start is None or target is None:
        return []

    target_fp = mol_fingerprint(target)

    # Check direct match
    if start == target:
        return [Pathway(steps=[], score=1.0, found=True,
                        similarity=1.0, length=0)]

    found_pathways: list[Pathway] = []

    # BFS queue: (compound_smiles, steps_so_far, visited_set)
    queue: list[tuple[str, list[PathwayStep], set[str]]] = [
        (start, [], {start})
    ]

    for depth in range(max_steps):
        next_queue: list[tuple[str, list[PathwayStep], set[str]]] = []

        for current, steps, visited in queue:
            # Get all applicable rules for current compound
            transformations = rule_engine.get_products_for_compound(current)

            for t in transformations:
                rule: ReactionRule = t["rule"]
                products: list[str] = t["products"]

                # Filter products: pick "main" product (largest molecule)
                main_products = [p for p in products if p not in visited]
                if not main_products:
                    continue

                for product in main_products:
                    if product in visited:
                        continue

                    step = PathwayStep(
                        step_number=depth + 1,
                        reaction_type=rule.reaction_type,
                        enzyme=rule.enzyme_desc,
                        reactant=current,
                        products=[product],
                        rule_id=rule.rid,
                    )
                    new_steps = steps + [step]
                    new_visited = visited | {product}

                    # Check if we found the target
                    if product == target:
                        sim = 1.0
                        score = pathway_score(sim, len(new_steps))
                        found_pathways.append(Pathway(
                            steps=new_steps, score=score,
                            found=True, similarity=sim,
                            length=len(new_steps),
                        ))
                        if len(found_pathways) >= max_results:
                            found_pathways.sort(key=lambda p: p.score,
                                                reverse=True)
                            return found_pathways[:max_results]
                    else:
                        # Continue searching
                        next_queue.append((product, new_steps, new_visited))

        queue = next_queue
        if not queue:
            break

    # If no exact match found, return best-effort pathways
    if not found_pathways:
        # Score all terminal states
        best_effort: list[Pathway] = []
        for current, steps, _ in queue[:100]:  # limit expansion
            fp = mol_fingerprint(current)
            sim = tanimoto_similarity(fp, target_fp)
            score = pathway_score(sim, len(steps))
            best_effort.append(Pathway(
                steps=steps, score=score,
                found=False, similarity=sim,
                length=len(steps),
            ))
        best_effort.sort(key=lambda p: p.score, reverse=True)
        return best_effort[:max_results]

    found_pathways.sort(key=lambda p: p.score, reverse=True)
    return found_pathways[:max_results]


# ── A* Search ─────────────────────────────────────────────────────────────────
def astar_search(
    start_smiles:  str,
    target_smiles: str,
    rule_engine:   ReactionRuleEngine,
    max_steps:     int = MAX_STEPS,
    max_results:   int = 5,
    max_expansions: int = 5000,
) -> list[Pathway]:
    """
    A* search using Tanimoto similarity as heuristic.

    More efficient than BFS for targeted search — prioritizes
    states that are chemically closer to the target.
    """
    start = canonical(start_smiles)
    target = canonical(target_smiles)
    if start is None or target is None:
        return []

    target_fp = mol_fingerprint(target)

    if start == target:
        return [Pathway(steps=[], score=1.0, found=True,
                        similarity=1.0, length=0)]

    found_pathways: list[Pathway] = []

    # Priority queue: lower priority = better (negate similarity)
    start_fp = mol_fingerprint(start)
    start_sim = tanimoto_similarity(start_fp, target_fp)
    initial = _SearchState(
        priority=-(start_sim),
        compound=start,
        steps=[],
        visited=frozenset({start}),
        depth=0,
    )
    pq: list[_SearchState] = [initial]
    expansions = 0

    while pq and expansions < max_expansions:
        state = heapq.heappop(pq)
        expansions += 1

        if state.depth >= max_steps:
            continue

        transformations = rule_engine.get_products_for_compound(state.compound)

        for t in transformations:
            rule: ReactionRule = t["rule"]
            products: list[str] = t["products"]

            for product in products:
                if product in state.visited:
                    continue

                step = PathwayStep(
                    step_number=state.depth + 1,
                    reaction_type=rule.reaction_type,
                    enzyme=rule.enzyme_desc,
                    reactant=state.compound,
                    products=[product],
                    rule_id=rule.rid,
                )
                new_steps = list(state.steps) + [step]

                if product == target:
                    score = pathway_score(1.0, len(new_steps))
                    found_pathways.append(Pathway(
                        steps=new_steps, score=score,
                        found=True, similarity=1.0,
                        length=len(new_steps),
                    ))
                    if len(found_pathways) >= max_results:
                        found_pathways.sort(key=lambda p: p.score,
                                            reverse=True)
                        return found_pathways[:max_results]
                else:
                    fp = mol_fingerprint(product)
                    sim = tanimoto_similarity(fp, target_fp)
                    new_state = _SearchState(
                        priority=-(sim),       # negate for min-heap
                        compound=product,
                        steps=new_steps,
                        visited=state.visited | {product},
                        depth=state.depth + 1,
                    )
                    heapq.heappush(pq, new_state)

    # Return best-effort
    if not found_pathways and pq:
        for state in sorted(pq)[:max_results]:
            fp = mol_fingerprint(state.compound)
            sim = tanimoto_similarity(fp, target_fp)
            score = pathway_score(sim, len(state.steps))
            found_pathways.append(Pathway(
                steps=state.steps, score=score,
                found=False, similarity=sim,
                length=len(state.steps),
            ))

    found_pathways.sort(key=lambda p: p.score, reverse=True)
    return found_pathways[:max_results]
