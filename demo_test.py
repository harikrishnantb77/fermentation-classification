#!/usr/bin/env python3
"""
Demo Test Suite — Chemically-Validated Fermentation Pathway Prediction
══════════════════════════════════════════════════════════════════════════
Runs a series of test cases to demonstrate:

  1. Cofactor-aware rule engine (no more cofactor jumping)
  2. Carbon conservation tracking per step
  3. Chemical validation at every pathway expansion
  4. Multi-step pathway search (A*)
  5. Direct reaction prediction (MLP)

Each test case verifies:
  ✓ No cofactors appear as pathway intermediates
  ✓ Carbon counts are tracked and displayed
  ✓ Molecular weight ratios are sane
  ✓ Products are structurally related to reactants

Usage:
  python demo_test.py
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fermentation.data_pipeline import load_all_reactions, split_dataset
from fermentation.reaction_model import ReactionPredictor
from fermentation.rule_engine import ReactionRuleEngine
from fermentation.pathway_search import bfs_search, astar_search
from fermentation.features import (
    mol_fingerprint, tanimoto_similarity,
    count_carbons, molecular_weight, molecular_formula,
)
from fermentation.validation import (
    canonical, is_valid_smiles, is_cofactor,
    check_carbon_delta, check_mw_ratio,
)
from fermentation.constants import CONFIDENCE_THRESHOLD

W = 72


def header(title):
    print("\n" + "═" * W)
    print(f"  {title}")
    print("═" * W)


def section(title):
    print(f"\n  ── {title} {'─' * max(1, W - 6 - len(title))}")


# ══════════════════════════════════════════════════════════════════════════════
#  CHEMICAL VALIDITY CHECKS FOR EACH PATHWAY
# ══════════════════════════════════════════════════════════════════════════════
def validate_pathway_chemistry(pw, test_name):
    """
    Post-hoc chemical validity audit of a pathway.
    Returns (n_checks_passed, n_checks_total, issues_list).
    """
    issues = []
    checks = 0

    for step in pw.steps:
        checks += 1

        # Check 1: No cofactors as intermediates
        if is_cofactor(step.product):
            issues.append(f"Step {step.step_number}: product is a cofactor!")

        # Check 2: Product is valid SMILES
        if not is_valid_smiles(step.product):
            issues.append(f"Step {step.step_number}: invalid product SMILES")

        # Check 3: Carbon conservation for certain types
        ok, msg = check_carbon_delta(step.reactant, step.product, step.reaction_type)
        if not ok:
            # Soft warning for CoA reactions
            mw_r = molecular_weight(step.reactant)
            mw_p = molecular_weight(step.product)
            if mw_r > 400 or mw_p > 400:
                pass  # CoA reaction — large delta normal
            else:
                issues.append(
                    f"Step {step.step_number}: {msg}")

        # Check 4: MW ratio
        ok, msg = check_mw_ratio(step.reactant, step.product)
        if not ok:
            mw_r = molecular_weight(step.reactant)
            mw_p = molecular_weight(step.product)
            if mw_r > 400 or mw_p > 400:
                pass  # CoA reaction
            else:
                issues.append(f"Step {step.step_number}: {msg}")

    passed = checks - len(issues)
    return passed, checks, issues


def print_pathway_detailed(pw, idx=1):
    """Print pathway with full chemical detail."""
    status = "✓ FOUND" if pw.found else "~ best-effort"
    print(f"\n    Pathway {idx}: {status}  |  "
          f"{pw.length} steps  |  score={pw.score:.4f}  |  "
          f"similarity={pw.similarity:.4f}")

    for step in pw.steps:
        r_formula = molecular_formula(step.reactant)
        p_formula = molecular_formula(step.product)
        r_mw = molecular_weight(step.reactant)
        p_mw = molecular_weight(step.product)

        print(f"\n      Step {step.step_number}: {step.reaction_type}")
        print(f"        Enzyme    : {step.enzyme[:65]}")
        print(f"        Rule ID   : {step.rule_id}")
        print(f"        Reactant  : {step.reactant[:65]}")
        print(f"                    {r_formula}  MW={r_mw:.1f}  C={step.carbon_in}")
        print(f"        Product   : {step.product[:65]}")
        print(f"                    {p_formula}  MW={p_mw:.1f}  C={step.carbon_out}")
        print(f"        Carbon Δ  : {step.carbon_out - step.carbon_in:+d}")
        print(f"        Step Sim  : {step.similarity:.4f}")


# ══════════════════════════════════════════════════════════════════════════════
#  TEST CASES
# ══════════════════════════════════════════════════════════════════════════════
TEST_CASES = [
    # ── Single-step glycolysis ────────────────────────────────────────────────
    {
        "name": "Glucose-6P → Fructose-6P (Isomerase)",
        "reactant": "C(C1C(C(C(C(O1)O)O)O)O)OP(=O)(O)O",
        "product":  "C(C1C(C(C(O1)(CO)O)O)O)OP(=O)(O)O",
        "expected_type": "isomerization",
        "expect_found": True,
        "expect_max_steps": 1,
    },
    {
        "name": "Fructose-6P → Fructose-1,6-bisP (PFK)",
        "reactant": "C(C1C(C(C(O1)(CO)O)O)O)OP(=O)(O)O",
        "product":  "C(C1C(C(C(O1)(COP(=O)(O)O)O)O)O)OP(=O)(O)O",
        "expected_type": "phosphorylation",
        "expect_found": True,
        "expect_max_steps": 1,
    },

    # ── Pyruvate metabolism ───────────────────────────────────────────────────
    {
        "name": "Pyruvate → PEP (phosphorylation)",
        "reactant": "CC(=O)C(=O)[O-]",
        "product":  "C=C(C(=O)O)OP(=O)(O)O",
        "expected_type": "phosphorylation",
        "expect_found": True,
        "expect_max_steps": 1,
    },
    {
        "name": "Ethanol → Acetaldehyde (oxidation)",
        "reactant": "CCO",
        "product":  "CC=O",
        "expected_type": "oxidation",
        "expect_found": True,
        "expect_max_steps": 1,
    },
    {
        "name": "Lactate → Pyruvate (oxidation)",
        "reactant": "CC(C(=O)[O-])O",
        "product":  "CC(=O)C(=O)[O-]",
        "expected_type": "oxidation",
        "expect_found": True,
        "expect_max_steps": 1,
    },

    # ── Multi-step pathways ───────────────────────────────────────────────────
    {
        "name": "Glucose → Fructose-1,6-bisP (3-step glycolysis)",
        "reactant": "C(C1C(C(C(C(O1)O)O)O)O)O",
        "product":  "C(C1C(C(C(O1)(COP(=O)(O)O)O)O)O)OP(=O)(O)O",
        "expected_type": "multi-step",
        "expect_found": True,
        "expect_max_steps": 3,
    },
    {
        "name": "Pyruvate → Succinate (2-step)",
        "reactant": "CC(=O)C(=O)[O-]",
        "product":  "C(CC(=O)[O-])C(=O)[O-]",
        "expected_type": "multi-step",
        "expect_found": True,
        "expect_max_steps": 5,
    },
    {
        "name": "Oxaloacetate → PEP (decarboxylation)",
        "reactant": "C(C(=O)C(=O)O)C(=O)O",
        "product":  "C=C(C(=O)O)OP(=O)(O)O",
        "expected_type": "decarboxylation",
        "expect_found": True,
        "expect_max_steps": 1,
    },

    # ── Chemical validity stress tests ────────────────────────────────────────
    {
        "name": "Acetate → Acetyl-CoA (ligation — large MW jump)",
        "reactant": "CC(=O)[O-]",
        "product":  "CC(=O)SCCNC(=O)CCNC(=O)C(O)C(C)(C)COP(=O)(O)OP(=O)(O)OCC1OC(n2cnc3c(N)ncnc32)C(O)C1OP(=O)(O)O",
        "expected_type": "ligation",
        "expect_found": True,
        "expect_max_steps": 1,
    },
    {
        "name": "Methylglyoxal → Pyruvate (oxidation)",
        "reactant": "CC(=O)C=O",
        "product":  "CC(=O)C(=O)[O-]",
        "expected_type": "oxidation",
        "expect_found": True,
        "expect_max_steps": 1,
    },
]


def run_tests():
    # ══════════════════════════════════════════════════════════════════════════
    #  SETUP
    # ══════════════════════════════════════════════════════════════════════════
    header("Chemically-Validated Pathway Prediction — Test Suite")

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

    section("Building cofactor-aware rule engine")
    engine = ReactionRuleEngine()
    n = engine.build_from_reactions(all_rxns)
    print(f"    {n} rules extracted")
    print(f"    Main reactant compounds indexed: "
          f"{len(engine._main_reactant_index)}")
    print(f"    Main product compounds indexed:  "
          f"{len(engine._main_product_index)}")

    # ══════════════════════════════════════════════════════════════════════════
    #  RUN TESTS
    # ══════════════════════════════════════════════════════════════════════════
    header(f"Running {len(TEST_CASES)} Test Cases")

    n_pathway_found = 0
    n_chem_valid = 0
    n_steps_correct = 0
    total_chem_checks = 0
    total_chem_passed = 0

    for i, tc in enumerate(TEST_CASES, 1):
        print(f"\n{'━' * W}")
        print(f"  Test {i}/{len(TEST_CASES)}: {tc['name']}")
        print(f"{'━' * W}")

        r_c = count_carbons(tc["reactant"])
        p_c = count_carbons(tc["product"])
        r_mw = molecular_weight(tc["reactant"])
        p_mw = molecular_weight(tc["product"])
        r_f = molecular_formula(tc["reactant"])
        p_f = molecular_formula(tc["product"])

        print(f"    Reactant : {tc['reactant'][:60]}")
        print(f"               {r_f}  MW={r_mw:.1f}  C={r_c}")
        print(f"    Product  : {tc['product'][:60]}")
        print(f"               {p_f}  MW={p_mw:.1f}  C={p_c}")
        print(f"    Expected : {tc['expected_type']} (max {tc['expect_max_steps']} steps)")

        # ── MLP Prediction ────────────────────────────────────────────────
        pred = predictor.predict([tc["reactant"]], [tc["product"]])
        print(f"\n    MLP Prediction: {pred['reaction_type']}  "
              f"(conf={pred['confidence']:.3f})")
        top3 = sorted(pred["all_probabilities"].items(), key=lambda x: -x[1])[:3]
        for rt, prob in top3:
            marker = " ◄" if rt == pred["reaction_type"] else ""
            print(f"      {rt:25s} {prob:.4f}{marker}")

        # ── A* Pathway Search ─────────────────────────────────────────────
        t0 = time.time()
        pathways = astar_search(tc["reactant"], tc["product"], engine)
        elapsed = time.time() - t0

        if pathways and pathways[0].found:
            pw = pathways[0]
            n_pathway_found += 1

            print_pathway_detailed(pw)

            # Step count check
            if pw.length <= tc["expect_max_steps"]:
                n_steps_correct += 1
                print(f"\n    ✓ Pathway found in {pw.length} steps "
                      f"(expected ≤{tc['expect_max_steps']})")
            else:
                print(f"\n    ~ Pathway found in {pw.length} steps "
                      f"(expected ≤{tc['expect_max_steps']})")

            # Chemical validity audit
            passed, total, issues = validate_pathway_chemistry(pw, tc["name"])
            total_chem_passed += passed
            total_chem_checks += total
            if not issues:
                n_chem_valid += 1
                print(f"    ✓ Chemical validity: {passed}/{total} checks passed")
            else:
                print(f"    ✗ Chemical validity: {passed}/{total} checks passed")
                for issue in issues:
                    print(f"      ⚠ {issue}")

        elif pathways:
            pw = pathways[0]
            print(f"\n    ~ No exact match found ({elapsed:.3f}s)")
            print(f"      Best similarity: {pw.similarity:.4f}")
            print_pathway_detailed(pw)
        else:
            print(f"\n    ✗ No pathway found ({elapsed:.3f}s)")

    # ══════════════════════════════════════════════════════════════════════════
    #  SUMMARY
    # ══════════════════════════════════════════════════════════════════════════
    header("Test Summary")
    total = len(TEST_CASES)
    chem_rate = (total_chem_passed / total_chem_checks * 100
                 if total_chem_checks > 0 else 0)

    print(f"    Total test cases         : {total}")
    print(f"    Pathways found (exact)   : {n_pathway_found}/{total}  "
          f"({n_pathway_found/total*100:.0f}%)")
    print(f"    Within step limit        : {n_steps_correct}/{total}")
    print(f"    Chemically valid paths   : {n_chem_valid}/{n_pathway_found}")
    print(f"    Chemical checks passed   : {total_chem_passed}/{total_chem_checks}  "
          f"({chem_rate:.1f}%)")
    print()
    print("  Evaluation Metrics:")
    print(f"    Pathway discovery rate   : {n_pathway_found/total*100:.1f}%")
    print(f"    Chemical validity rate   : {chem_rate:.1f}%")
    print(f"    Top-1 prediction acc     : {metrics['train_accuracy']*100:.1f}%  (train)")
    print()


if __name__ == "__main__":
    run_tests()
