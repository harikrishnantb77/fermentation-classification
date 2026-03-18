#!/usr/bin/env python3
"""
Main Orchestrator & CLI
────────────────────────
  Ties together all modules:
    1. Data pipeline   → load & validate
    2. Reaction model  → train MLP, predict reaction types
    3. Rule engine     → extract templates
    4. Pathway search  → BFS / A* multi-step discovery
    5. Confidence gate → direct prediction vs pathway search

Usage:
  python -m fermentation.main train                       # full training
  python -m fermentation.main predict "SMI1" "SMI2"      # predict reaction
  python -m fermentation.main search "SMI1" "SMI2"       # pathway search
  python -m fermentation.main demo                        # run demos
"""

import os
import sys
import time

from .constants import (
    PATHWAY_NAMES, CONFIDENCE_THRESHOLD, MODEL_DIR, MAX_STEPS,
)
from .data_pipeline import (
    load_all_reactions, split_dataset,
    build_compound_library, build_reaction_type_encoder,
)
from .reaction_model import ReactionPredictor
from .rule_engine import ReactionRuleEngine
from .pathway_search import bfs_search, astar_search, Pathway, PathwayStep
from .validation import canonical

os.makedirs(MODEL_DIR, exist_ok=True)

W = 70  # output width


# ══════════════════════════════════════════════════════════════════════════════
#  PRINTING
# ══════════════════════════════════════════════════════════════════════════════
def print_header(title: str) -> None:
    print("\n" + "=" * W)
    print(f"  {title}")
    print("=" * W)


def print_section(title: str) -> None:
    print(f"\n  ── {title} {'─' * (W - 6 - len(title))}")


def print_pathway(pathway: Pathway, reactant: str, target: str) -> None:
    """Pretty-print a pathway in the required output format."""
    print()
    print("─" * W)
    if pathway.found:
        print(f"  Pathway Found ✓  ({pathway.length} steps, "
              f"score={pathway.score:.4f})")
    else:
        print(f"  Pathway NOT Found — Best Effort  ({pathway.length} steps, "
              f"similarity={pathway.similarity:.4f})")
    print("─" * W)
    print(f"  Start  : {reactant[:80]}")
    print(f"  Target : {target[:80]}")
    print()

    for step in pathway.steps:
        print(f"  Step {step.step_number}")
        print(f"    Reaction Type : {step.reaction_type}")
        print(f"    Enzyme        : {step.enzyme[:70]}")
        print(f"    Reactant      : {step.reactant[:80]}")
        print(f"    Product       : {step.product[:80]}")
        print(f"    Rule ID       : {step.rule_id}")
        print(f"    Carbon        : {step.carbon_in}C → {step.carbon_out}C "
              f"(Δ={step.carbon_out - step.carbon_in:+d})")
        print(f"    Step Sim      : {step.similarity:.4f}")
        print()
    print("─" * W)


# ══════════════════════════════════════════════════════════════════════════════
#  TRAINING
# ══════════════════════════════════════════════════════════════════════════════
def run_training() -> tuple[ReactionPredictor, ReactionRuleEngine]:
    print_header("Fermentation Pathway Prediction — Training Pipeline")

    # ── Step 1: Load data ─────────────────────────────────────────────────────
    print_section("Step 1: Loading & Validating Dataset")
    all_rxns = load_all_reactions()
    valid_count = sum(1 for r in all_rxns if r.valid)
    print(f"\n  Total reactions : {len(all_rxns)}")
    print(f"  Valid reactions : {valid_count}")

    # Show reaction type distribution
    types: dict[str, int] = {}
    for r in all_rxns:
        if r.valid:
            types[r.reaction_type] = types.get(r.reaction_type, 0) + 1
    print(f"\n  Reaction type distribution:")
    for t, n in sorted(types.items(), key=lambda x: -x[1]):
        print(f"    {t:25s} {n:4d}")

    # Compound library
    compounds = build_compound_library(all_rxns)
    print(f"\n  Unique compounds: {len(compounds)}")

    # Show cofactor filtering stats
    from .validation import is_cofactor
    n_cofactors = sum(1 for c in compounds if is_cofactor(c))
    print(f"  Cofactors identified: {n_cofactors}")
    print(f"  Main metabolites: {len(compounds) - n_cofactors}")

    # ── Step 2: Split dataset ─────────────────────────────────────────────────
    print_section("Step 2: Train / Validation / Test Split")
    train_set, val_set, test_set = split_dataset(all_rxns)
    print(f"  Train : {len(train_set)}")
    print(f"  Val   : {len(val_set)}")
    print(f"  Test  : {len(test_set)}")

    # ── Step 3: Train reaction predictor ──────────────────────────────────────
    print_section("Step 3: Training MLP Reaction Predictor")
    predictor = ReactionPredictor()
    t0 = time.time()
    train_metrics = predictor.train(train_set)
    elapsed = time.time() - t0
    print(f"  Training time  : {elapsed:.1f}s")
    print(f"  Train accuracy : {train_metrics['train_accuracy']:.4f}")
    print(f"  Mean confidence: {train_metrics['mean_confidence']:.4f}")
    print(f"  Classes ({train_metrics['n_classes']}): {train_metrics['classes']}")

    # Evaluate on validation set
    val_metrics = predictor.evaluate(val_set)
    print(f"\n  Validation accuracy    : {val_metrics['accuracy']:.4f}")
    print(f"  Validation top-3 acc   : {val_metrics['top3_accuracy']:.4f}")
    print(f"  Validation mean conf   : {val_metrics['mean_confidence']:.4f}")

    # Evaluate on test set
    test_metrics = predictor.evaluate(test_set)
    print(f"\n  Test accuracy          : {test_metrics['accuracy']:.4f}")
    print(f"  Test top-3 accuracy    : {test_metrics['top3_accuracy']:.4f}")
    print(f"  Test mean confidence   : {test_metrics['mean_confidence']:.4f}")

    predictor.save()

    # ── Step 4: Build reaction rule engine ────────────────────────────────────
    print_section("Step 4: Building Reaction Rule Engine")
    engine = ReactionRuleEngine()
    n_rules = engine.build_from_reactions(all_rxns)
    print(f"\n{engine.summary()}")
    engine.save()

    print_header("Training Complete")
    return predictor, engine


# ══════════════════════════════════════════════════════════════════════════════
#  PREDICTION (with confidence gate)
# ══════════════════════════════════════════════════════════════════════════════
def predict_reaction(
    reactant_smiles: str,
    product_smiles: str,
    predictor: ReactionPredictor,
    engine: ReactionRuleEngine,
    search_mode: str = "astar",
) -> None:
    """
    Full prediction pipeline with confidence-based decision:
      1. Run MLP to predict reaction type
      2. If confidence >= threshold → accept direct prediction
      3. If confidence < threshold → trigger pathway search
    """
    print_header("Reaction / Pathway Prediction")
    print(f"  Reactant : {reactant_smiles[:80]}")
    print(f"  Product  : {product_smiles[:80]}")

    # ── Direct prediction ─────────────────────────────────────────────────────
    print_section("Direct Reaction Prediction (MLP)")
    result = predictor.predict(
        [reactant_smiles], [product_smiles])

    print(f"  Predicted type : {result['reaction_type']}")
    print(f"  Confidence     : {result['confidence']:.4f}")
    print(f"  Threshold      : {CONFIDENCE_THRESHOLD}")

    top3 = sorted(result["all_probabilities"].items(),
                  key=lambda x: -x[1])[:3]
    print(f"  Top-3 predictions:")
    for rtype, prob in top3:
        marker = " ◄" if rtype == result["reaction_type"] else ""
        print(f"    {rtype:25s} {prob:.4f}{marker}")

    # ── Confidence gate ───────────────────────────────────────────────────────
    if result["high_confidence"]:
        print(f"\n  ✓ HIGH CONFIDENCE — accepting direct prediction")
        print(f"  Result: {result['reaction_type']}")
        return

    print(f"\n  ✗ LOW CONFIDENCE — triggering multi-step pathway search")

    # ── Pathway search ────────────────────────────────────────────────────────
    print_section(f"Pathway Search ({search_mode.upper()}, max {MAX_STEPS} steps)")

    if search_mode == "bfs":
        pathways = bfs_search(reactant_smiles, product_smiles, engine)
    else:
        pathways = astar_search(reactant_smiles, product_smiles, engine)

    if not pathways:
        print("  No pathways found.")
        return

    print(f"  Found {len(pathways)} pathway(s)")
    for i, pw in enumerate(pathways):
        print(f"\n  ── Pathway {i+1} of {len(pathways)} ──")
        print_pathway(pw, reactant_smiles, product_smiles)


# ══════════════════════════════════════════════════════════════════════════════
#  SEARCH ONLY (skip MLP)
# ══════════════════════════════════════════════════════════════════════════════
def search_only(
    reactant_smiles: str,
    product_smiles: str,
    engine: ReactionRuleEngine,
    search_mode: str = "astar",
) -> None:
    print_header(f"Pathway Search ({search_mode.upper()})")
    print(f"  Reactant : {reactant_smiles[:80]}")
    print(f"  Product  : {product_smiles[:80]}")

    if search_mode == "bfs":
        pathways = bfs_search(reactant_smiles, product_smiles, engine)
    else:
        pathways = astar_search(reactant_smiles, product_smiles, engine)

    if not pathways:
        print("\n  No pathways found.")
        return

    print(f"\n  Found {len(pathways)} pathway(s)")
    for i, pw in enumerate(pathways):
        print_pathway(pw, reactant_smiles, product_smiles)


# ══════════════════════════════════════════════════════════════════════════════
#  DEMO
# ══════════════════════════════════════════════════════════════════════════════
def run_demo() -> None:
    """Train + run demo predictions."""
    predictor, engine = run_training()

    print_header("Demo — Example Predictions")

    demos = [
        # (name, reactant, product)
        ("Pyruvate → Acetaldehyde (decarboxylation)",
         "CC(=O)C(=O)[O-]", "CC=O"),

        ("Pyruvate → PEP (phosphorylation)",
         "CC(=O)C(=O)[O-]", "C=C(C(=O)O)OP(=O)(O)O"),

        ("Ethanol → Acetaldehyde (oxidation)",
         "CCO", "CC=O"),

        ("Glucose-6P → Fructose-6P (isomerization, multi-step test)",
         "C(C1C(C(C(C(O1)O)O)O)O)OP(=O)(O)O",
         "C(C1C(C(C(O1)(CO)O)O)O)OP(=O)(O)O"),
    ]

    for name, reactant, product in demos:
        print(f"\n{'=' * W}")
        print(f"  DEMO: {name}")
        predict_reaction(reactant, product, predictor, engine)


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════
def main() -> None:
    args = sys.argv[1:]

    if not args or args[0] == "demo":
        run_demo()

    elif args[0] == "train":
        run_training()

    elif args[0] == "predict" and len(args) >= 3:
        predictor = ReactionPredictor()
        predictor.load()
        engine = ReactionRuleEngine.load()
        predict_reaction(args[1], args[2], predictor, engine)

    elif args[0] == "search" and len(args) >= 3:
        engine = ReactionRuleEngine.load()
        search_only(args[1], args[2], engine)

    else:
        print("Usage:")
        print("  python -m fermentation.main train")
        print("  python -m fermentation.main predict 'SMILES1' 'SMILES2'")
        print("  python -m fermentation.main search  'SMILES1' 'SMILES2'")
        print("  python -m fermentation.main demo")


if __name__ == "__main__":
    main()
