#!/usr/bin/env python3
"""
Demo Test Cases — Fermentation Pathway Prediction
══════════════════════════════════════════════════
Runs a series of test cases to demonstrate both:
  1. Direct reaction prediction (MLP)
  2. Multi-step pathway search (A* / BFS)

Usage:
  python demo_test.py
"""

import sys
import os
import time

# Ensure the project root is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fermentation.data_pipeline import load_all_reactions, split_dataset
from fermentation.reaction_model import ReactionPredictor
from fermentation.rule_engine import ReactionRuleEngine
from fermentation.pathway_search import bfs_search, astar_search
from fermentation.features import mol_fingerprint, tanimoto_similarity
from fermentation.validation import canonical, is_valid_smiles
from fermentation.constants import CONFIDENCE_THRESHOLD

W = 70


def header(title):
    print("\n" + "=" * W)
    print(f"  {title}")
    print("=" * W)


def section(title):
    print(f"\n  ── {title} {'─' * max(1, W - 6 - len(title))}")


def result_line(label, value, indent=4):
    print(f"{' ' * indent}{label:30s} {value}")


def print_pathway_compact(pw, idx=1):
    status = "✓ FOUND" if pw.found else "✗ best-effort"
    print(f"    Pathway {idx}: {status}  |  "
          f"{pw.length} steps  |  score={pw.score:.4f}  |  "
          f"sim={pw.similarity:.4f}")
    for step in pw.steps:
        print(f"      Step {step.step_number}: {step.reaction_type:20s} "
              f"[{step.rule_id}]  {step.enzyme[:50]}")
        print(f"               {step.reactant[:60]}")
        print(f"            →  {step.products[0][:60] if step.products else 'N/A'}")


# ══════════════════════════════════════════════════════════════════════════════
#  TEST CASES
# ══════════════════════════════════════════════════════════════════════════════
TEST_CASES = [
    # ── Glycolysis pathway ────────────────────────────────────────────────────
    {
        "name": "Glucose → Glucose-6-Phosphate (Hexokinase, phosphorylation)",
        "reactant": "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
        "product":  "O=P(O)(O)OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
        "expected_type": "phosphorylation",
    },
    {
        "name": "Glucose-6P → Fructose-6P (Isomerase)",
        "reactant": "C(C1C(C(C(C(O1)O)O)O)O)OP(=O)(O)O",
        "product":  "C(C1C(C(C(O1)(CO)O)O)O)OP(=O)(O)O",
        "expected_type": "isomerization",
    },
    {
        "name": "Fructose-6P → Fructose-1,6-bisP (PFK, phosphorylation)",
        "reactant": "C(C1C(C(C(O1)(CO)O)O)O)OP(=O)(O)O",
        "product":  "C(C1C(C(C(O1)(COP(=O)(O)O)O)O)O)OP(=O)(O)O",
        "expected_type": "phosphorylation",
    },

    # ── Pyruvate metabolism ───────────────────────────────────────────────────
    {
        "name": "Pyruvate → Acetaldehyde (Decarboxylation)",
        "reactant": "CC(=O)C(=O)[O-]",
        "product":  "CC=O",
        "expected_type": "decarboxylation",
    },
    {
        "name": "Pyruvate → PEP (Phosphorylation)",
        "reactant": "CC(=O)C(=O)[O-]",
        "product":  "C=C(C(=O)O)OP(=O)(O)O",
        "expected_type": "phosphorylation",
    },
    {
        "name": "Ethanol → Acetaldehyde (NAD+ oxidation)",
        "reactant": "CCO",
        "product":  "CC=O",
        "expected_type": "oxidation",
    },
    {
        "name": "Lactate → Pyruvate (Oxidation)",
        "reactant": "CC(C(=O)[O-])O",
        "product":  "CC(=O)C(=O)[O-]",
        "expected_type": "oxidation",
    },

    # ── Multi-step tests (compounds far apart) ───────────────────────────────
    {
        "name": "Glucose → Fructose-1,6-bisP (multi-step glycolysis)",
        "reactant": "C(C1C(C(C(C(O1)O)O)O)O)O",
        "product":  "C(C1C(C(C(O1)(COP(=O)(O)O)O)O)O)OP(=O)(O)O",
        "expected_type": "multi-step",
    },
    {
        "name": "Pyruvate → Succinate (multi-step, TCA-adjacent)",
        "reactant": "CC(=O)C(=O)[O-]",
        "product":  "C(CC(=O)[O-])C(=O)[O-]",
        "expected_type": "multi-step",
    },
    {
        "name": "Oxaloacetate → PEP (decarboxylation + phosphorylation)",
        "reactant": "C(C(=O)C(=O)O)C(=O)O",
        "product":  "C=C(C(=O)O)OP(=O)(O)O",
        "expected_type": "decarboxylation",
    },
]


def run_tests():
    # ══════════════════════════════════════════════════════════════════════════
    #  SETUP
    # ══════════════════════════════════════════════════════════════════════════
    header("Fermentation Pathway Prediction — Test Suite")

    section("Loading dataset")
    all_rxns = load_all_reactions()
    valid = sum(1 for r in all_rxns if r.valid)
    print(f"    {len(all_rxns)} reactions loaded, {valid} valid")

    section("Training MLP predictor")
    predictor = ReactionPredictor()
    metrics = predictor.train([r for r in all_rxns if r.valid])
    print(f"    Accuracy: {metrics['train_accuracy']:.4f}  |  "
          f"Confidence: {metrics['mean_confidence']:.4f}  |  "
          f"Classes: {metrics['n_classes']}")

    section("Building rule engine")
    engine = ReactionRuleEngine()
    n = engine.build_from_reactions(all_rxns)
    print(f"    {n} rules extracted")

    # ══════════════════════════════════════════════════════════════════════════
    #  RUN TESTS
    # ══════════════════════════════════════════════════════════════════════════
    header(f"Running {len(TEST_CASES)} Test Cases")

    passed = 0
    failed = 0
    search_found = 0

    for i, tc in enumerate(TEST_CASES, 1):
        print(f"\n{'─' * W}")
        print(f"  Test {i}/{len(TEST_CASES)}: {tc['name']}")
        print(f"{'─' * W}")
        print(f"    Reactant : {tc['reactant'][:65]}")
        print(f"    Product  : {tc['product'][:65]}")
        print(f"    Expected : {tc['expected_type']}")

        # Validate inputs
        r_valid = is_valid_smiles(tc["reactant"])
        p_valid = is_valid_smiles(tc["product"])
        print(f"    Reactant valid: {r_valid}  |  Product valid: {p_valid}")

        if not r_valid or not p_valid:
            print(f"    ✗ SKIP — invalid SMILES")
            failed += 1
            continue

        # ── Direct prediction ─────────────────────────────────────────────
        pred = predictor.predict([tc["reactant"]], [tc["product"]])
        print(f"\n    MLP Prediction:")
        print(f"      Type       : {pred['reaction_type']}")
        print(f"      Confidence : {pred['confidence']:.4f}")
        print(f"      High conf  : {pred['high_confidence']}")

        # Show top-3
        top3 = sorted(pred["all_probabilities"].items(),
                       key=lambda x: -x[1])[:3]
        for rt, prob in top3:
            marker = " ◄" if rt == pred["reaction_type"] else ""
            print(f"        {rt:25s} {prob:.4f}{marker}")

        # ── Check if direct prediction is correct ─────────────────────────
        if tc["expected_type"] != "multi-step":
            if pred["reaction_type"] == tc["expected_type"]:
                print(f"\n    ✓ CORRECT — direct prediction matches expected type")
                passed += 1
            elif tc["expected_type"] in [t for t, _ in top3]:
                print(f"\n    ~ PARTIAL — expected type in top-3 but not top-1")
                passed += 0.5
            else:
                print(f"\n    ✗ WRONG — predicted '{pred['reaction_type']}', "
                      f"expected '{tc['expected_type']}'")
                failed += 1

        # ── Pathway search (always run for demonstration) ─────────────────
        print(f"\n    Pathway Search (A*):")
        t0 = time.time()
        pathways = astar_search(tc["reactant"], tc["product"], engine)
        elapsed = time.time() - t0

        if pathways:
            print(f"      Found {len(pathways)} pathway(s) in {elapsed:.3f}s")
            print_pathway_compact(pathways[0], idx=1)
            if pathways[0].found:
                search_found += 1
                if tc["expected_type"] == "multi-step":
                    passed += 1
        else:
            print(f"      No pathways found ({elapsed:.3f}s)")
            if tc["expected_type"] == "multi-step":
                failed += 1

    # ══════════════════════════════════════════════════════════════════════════
    #  SUMMARY
    # ══════════════════════════════════════════════════════════════════════════
    header("Test Summary")
    total = len(TEST_CASES)
    print(f"    Total tests       : {total}")
    print(f"    Passed            : {passed}")
    print(f"    Failed            : {failed}")
    print(f"    Pathways found    : {search_found}/{total}")
    print(f"    Pass rate         : {passed/total*100:.1f}%")
    print(f"    Search success    : {search_found/total*100:.1f}%")
    print()


if __name__ == "__main__":
    run_tests()
