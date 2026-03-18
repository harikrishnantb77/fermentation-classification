"""
Chemically-Validated Pathway Search
─────────────────────────────────────
  BFS and A* search for multi-step reaction pathways
  WITH chemical validation at every expansion step.

  Every candidate product is checked for:
    1. NOT a cofactor  (rule engine already filters these)
    2. Carbon conservation consistent with reaction type
    3. MW ratio within bounds
    4. Structural similarity ≥ threshold
    5. Valid SMILES with correct valence

  Only candidates passing ALL checks are added to the frontier.
  This prevents chemically impossible pathways.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

from .constants import MAX_STEPS, MIN_BEST_EFFORT_SIMILARITY
from .features import mol_fingerprint, tanimoto_similarity, count_carbons, molecular_weight
from .rule_engine import ReactionRule, ReactionRuleEngine
from .validation import (
    canonical, smiles_match,
    validate_pathway_step,
)


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class PathwayStep:
    """One step in a predicted pathway."""
    step_number:   int
    reaction_type: str
    enzyme:        str
    reactant:      str          # canonical SMILES of the main compound
    product:       str          # canonical SMILES of the main product
    rule_id:       str
    carbon_in:     int = 0      # carbon count of reactant
    carbon_out:    int = 0      # carbon count of product
    similarity:    float = 0.0  # Tanimoto(reactant, product)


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
                  avg_step_sim: float = 1.0) -> float:
    """
    Combined score for ranking pathways.
      similarity:    Tanimoto similarity of final product to target (0–1)
      length:        number of steps (fewer is better)
      avg_step_sim:  average Tanimoto between consecutive step compounds
    """
    length_penalty = 1.0 / (1.0 + 0.15 * length)
    return similarity * length_penalty * (0.5 + 0.5 * avg_step_sim)


# ── BFS Search (chemically validated) ────────────────────────────────────────

def bfs_search(
    start_smiles:  str,
    target_smiles: str,
    rule_engine:   ReactionRuleEngine,
    max_steps:     int = MAX_STEPS,
    max_results:   int = 5,
) -> list[Pathway]:
    """
    Breadth-first search through the reaction rule graph.
    Every expansion is validated for chemical plausibility.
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

    # BFS queue: (compound, steps_so_far, visited_set)
    queue: list[tuple[str, list[PathwayStep], set[str]]] = [
        (start, [], {start})
    ]

    for depth in range(max_steps):
        next_queue: list[tuple[str, list[PathwayStep], set[str]]] = []

        for current, steps, visited in queue:
            # Get MAIN products only (cofactors already filtered)
            transformations = rule_engine.get_main_products_for_compound(current)

            for t in transformations:
                product: str   = t["product"]
                rule: ReactionRule = t["rule"]
                sim_to_input: float = t["similarity"]

                if product in visited:
                    continue

                # ── CHEMICAL VALIDATION ───────────────────────────────
                valid, reasons = validate_pathway_step(
                    current, product, rule.reaction_type)
                if not valid:
                    continue  # rejected — skip this candidate
                # ─────────────────────────────────────────────────────

                step = PathwayStep(
                    step_number=depth + 1,
                    reaction_type=rule.reaction_type,
                    enzyme=rule.enzyme_desc,
                    reactant=current,
                    product=product,
                    rule_id=rule.rid,
                    carbon_in=count_carbons(current),
                    carbon_out=count_carbons(product),
                    similarity=sim_to_input,
                )
                new_steps = steps + [step]
                new_visited = visited | {product}

                if product == target:
                    avg_sim = sum(s.similarity for s in new_steps) / len(new_steps)
                    score = pathway_score(1.0, len(new_steps), avg_sim)
                    found_pathways.append(Pathway(
                        steps=new_steps, score=score,
                        found=True, similarity=1.0,
                        length=len(new_steps),
                    ))
                    if len(found_pathways) >= max_results:
                        found_pathways.sort(key=lambda p: p.score, reverse=True)
                        return found_pathways[:max_results]
                else:
                    next_queue.append((product, new_steps, new_visited))

        queue = next_queue
        if not queue:
            break

    # Best-effort: return the closest pathways to the target
    if not found_pathways:
        best_effort: list[Pathway] = []
        for current, steps, _ in queue[:200]:
            fp = mol_fingerprint(current)
            sim = tanimoto_similarity(fp, target_fp)
            if sim < MIN_BEST_EFFORT_SIMILARITY:
                continue
            avg_step_sim = (sum(s.similarity for s in steps) / len(steps)
                           if steps else 0)
            score = pathway_score(sim, len(steps), avg_step_sim)
            best_effort.append(Pathway(
                steps=steps, score=score,
                found=False, similarity=sim,
                length=len(steps),
            ))
        best_effort.sort(key=lambda p: p.score, reverse=True)
        return best_effort[:max_results]

    found_pathways.sort(key=lambda p: p.score, reverse=True)
    return found_pathways[:max_results]


# ── A* Search (chemically validated) ─────────────────────────────────────────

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
    Every expansion is validated for chemical plausibility.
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

        transformations = rule_engine.get_main_products_for_compound(state.compound)

        for t in transformations:
            product: str   = t["product"]
            rule: ReactionRule = t["rule"]
            sim_to_input: float = t["similarity"]

            if product in state.visited:
                continue

            # ── CHEMICAL VALIDATION ───────────────────────────────
            valid, reasons = validate_pathway_step(
                state.compound, product, rule.reaction_type)
            if not valid:
                continue  # rejected
            # ─────────────────────────────────────────────────────

            step = PathwayStep(
                step_number=state.depth + 1,
                reaction_type=rule.reaction_type,
                enzyme=rule.enzyme_desc,
                reactant=state.compound,
                product=product,
                rule_id=rule.rid,
                carbon_in=count_carbons(state.compound),
                carbon_out=count_carbons(product),
                similarity=sim_to_input,
            )
            new_steps = list(state.steps) + [step]

            if product == target:
                avg_sim = sum(s.similarity for s in new_steps) / len(new_steps)
                score = pathway_score(1.0, len(new_steps), avg_sim)
                found_pathways.append(Pathway(
                    steps=new_steps, score=score,
                    found=True, similarity=1.0,
                    length=len(new_steps),
                ))
                if len(found_pathways) >= max_results:
                    found_pathways.sort(key=lambda p: p.score, reverse=True)
                    return found_pathways[:max_results]
            else:
                fp = mol_fingerprint(product)
                sim = tanimoto_similarity(fp, target_fp)
                new_state = _SearchState(
                    priority=-(sim),
                    compound=product,
                    steps=new_steps,
                    visited=state.visited | {product},
                    depth=state.depth + 1,
                )
                heapq.heappush(pq, new_state)

    # Best-effort
    if not found_pathways and pq:
        for state in sorted(pq)[:max_results]:
            fp = mol_fingerprint(state.compound)
            sim = tanimoto_similarity(fp, target_fp)
            if sim < MIN_BEST_EFFORT_SIMILARITY:
                continue
            avg_step_sim = (sum(s.similarity for s in state.steps) / len(state.steps)
                           if state.steps else 0)
            score = pathway_score(sim, len(state.steps), avg_step_sim)
            found_pathways.append(Pathway(
                steps=state.steps, score=score,
                found=False, similarity=sim,
                length=len(state.steps),
            ))

    found_pathways.sort(key=lambda p: p.score, reverse=True)
    return found_pathways[:max_results]
