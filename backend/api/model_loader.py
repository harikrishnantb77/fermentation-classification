"""
Model loading & inference utilities.

All heavy imports (rdkit, openbabel, sklearn, numpy) are deferred so Django
can start even if they are not installed in the current Python env.
Errors are returned as friendly JSON when an API is called without the
required libraries.
"""
import os
import sys
import pickle
import warnings

from django.conf import settings

# ── Make the parent project importable ────────────────────────────────────────
PROJECT_ROOT = str(settings.PROJECT_ROOT)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ── Pathway name map ─────────────────────────────────────────────────────────
PATHWAY_NAMES = {
    1: "Glycolysis",
    2: "Pyruvate Metabolism",
    3: "Propanoate Metabolism",
    4: "Butanoate Metabolism",
}

PATHWAY_DESCRIPTIONS = {
    1: "The metabolic pathway that converts glucose into pyruvate, releasing energy.",
    2: "Metabolism of pyruvate, the end product of glycolysis, into various compounds.",
    3: "Metabolic breakdown and synthesis of propanoate (propionate) and related compounds.",
    4: "Metabolism of butanoate (butyrate) and related short-chain fatty acids.",
}

# ── Lazy-loaded fingerprint function ──────────────────────────────────────────
N_BITS_RF = 1024  # train.py uses 1024-bit fingerprints

_fp_backend = None  # will be set on first call
_mol_fp_func = None


def _init_fp():
    """Import rdkit or openbabel on first use."""
    global _fp_backend, _mol_fp_func
    if _mol_fp_func is not None:
        return True

    import numpy as np

    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import AllChem, DataStructs

        RDLogger.DisableLog("rdApp.*")
        _fp_backend = "RDKit (Morgan ECFP4)"

        def _mol_fp(smiles, n_bits=N_BITS_RF):
            try:
                mol = Chem.MolFromSmiles(smiles)
                if mol is None:
                    return np.zeros(n_bits, dtype=np.float32)
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits)
                arr = np.zeros(n_bits, dtype=np.float32)
                DataStructs.ConvertToNumpyArray(fp, arr)
                return arr
            except Exception:
                return np.zeros(n_bits, dtype=np.float32)

        _mol_fp_func = _mol_fp
        print(f"[FP Backend] {_fp_backend}")
        return True

    except ImportError:
        pass

    try:
        from openbabel import pybel
        _fp_backend = "OpenBabel (FP2)"

        def _mol_fp(smiles, n_bits=N_BITS_RF):
            try:
                mol = pybel.readstring("smi", smiles)
                fp = mol.calcfp("FP2")
                arr = np.zeros(n_bits, dtype=np.float32)
                for bit in fp.bits:
                    if bit < n_bits:
                        arr[bit] = 1.0
                return arr
            except Exception:
                return np.zeros(n_bits, dtype=np.float32)

        _mol_fp_func = _mol_fp
        print(f"[FP Backend] {_fp_backend}")
        return True

    except ImportError:
        pass

    _fp_backend = "UNAVAILABLE"
    print("[WARNING] Neither rdkit nor openbabel is installed. "
          "Install one of them: pip install rdkit  OR  conda install -c conda-forge rdkit")
    return False


def mol_fp(smiles, n_bits=N_BITS_RF):
    import numpy as np
    if not _init_fp():
        return np.zeros(n_bits, dtype=np.float32)
    return _mol_fp_func(smiles, n_bits)


def reaction_fp(rxn, n_bits=N_BITS_RF):
    """Compute difference fingerprint for a reaction SMILES 'A.B >> C.D'."""
    import numpy as np
    react_str, prod_str = rxn.split(">>")
    react_fp_arr = np.zeros(n_bits, dtype=np.float32)
    prod_fp_arr = np.zeros(n_bits, dtype=np.float32)

    for r in react_str.split("."):
        r = r.strip()
        if r:
            react_fp_arr += mol_fp(r, n_bits)
    for p in prod_str.split("."):
        p = p.strip()
        if p:
            prod_fp_arr += mol_fp(p, n_bits)
    return prod_fp_arr - react_fp_arr


# ═══════════════════════════════════════════════════════════════════════════════
#  PubChem: name ↔ SMILES conversion
# ═══════════════════════════════════════════════════════════════════════════════

_smiles_cache = {}   # name → smiles
_name_cache = {}     # smiles → name

# Local fallback map to avoid PubChem/network dependency for common demo inputs.
LOCAL_NAME_TO_SMILES = {
    "glucose": "OC[C@H]1O[C@@H](O)[C@H](O)[C@H](O)[C@H]1O",
    "fructose": "C(C1C(C(C(O1)(CO)O)O)O)O",
    "pyruvate": "CC(=O)C(=O)[O-]",
    "acetaldehyde": "CC=O",
    "ethanol": "CCO",
    "succinate": "C(CC(=O)[O-])C(=O)[O-]",
    "lactate": "CC(C(=O)[O-])O",
}


def name_to_smiles(name):
    """Convert a molecule name to SMILES using PubChem."""
    import pubchempy as pcp
    name_lower = name.strip().lower()
    if name_lower in _smiles_cache:
        return _smiles_cache[name_lower]

    # Try local fallback first for reliability and speed.
    if name_lower in LOCAL_NAME_TO_SMILES:
        smiles = LOCAL_NAME_TO_SMILES[name_lower]
        _smiles_cache[name_lower] = smiles
        _name_cache[smiles] = name
        return smiles

    try:
        compounds = pcp.get_compounds(name, "name")
        if compounds:
            smiles = compounds[0].smiles or compounds[0].isomeric_smiles or compounds[0].canonical_smiles
            _smiles_cache[name_lower] = smiles
            _name_cache[smiles] = compounds[0].iupac_name or name
            return smiles
    except Exception as e:
        print(f"[PubChem] Error resolving '{name}': {e}")
    return None


def smiles_to_name(smiles):
    """Convert a SMILES string to a human-readable name using PubChem."""
    import pubchempy as pcp
    if smiles in _name_cache:
        return _name_cache[smiles]
    try:
        compounds = pcp.get_compounds(smiles, "smiles")
        if compounds:
            name = (
                compounds[0].iupac_name
                or (compounds[0].synonyms[0] if compounds[0].synonyms else None)
                or smiles
            )
            _name_cache[smiles] = name
            return name
    except Exception as e:
        print(f"[PubChem] Error resolving SMILES '{smiles[:60]}': {e}")
    _name_cache[smiles] = smiles
    return smiles


# ═══════════════════════════════════════════════════════════════════════════════
#  Random Forest Classifier
# ═══════════════════════════════════════════════════════════════════════════════

_rf_model = None


def _load_rf_model():
    global _rf_model
    if _rf_model is not None:
        return _rf_model

    if not _init_fp():
        return None

    import numpy as np
    from sklearn.ensemble import RandomForestClassifier

    data_dir = os.path.join(PROJECT_ROOT, "SMILES")
    X, y = [], []

    for set_id in range(1, 5):
        filepath = os.path.join(data_dir, f"{set_id}.txt")
        if not os.path.exists(filepath):
            continue
        with open(filepath, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(" ", 1)
                if len(parts) < 2:
                    continue
                rest = parts[1]
                if ";" in rest:
                    _, rxn = rest.rsplit(";", 1)
                else:
                    rxn = rest
                rxn = rxn.strip()
                if ">>" not in rxn:
                    continue
                fp = reaction_fp(rxn)
                X.append(fp)
                y.append(set_id)

    if not X:
        print("[WARNING] No training data found for RF classifier")
        return None

    X = np.array(X)
    y = np.array(y)
    model = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42)
    model.fit(X, y)
    _rf_model = model
    print(f"[RF Classifier] Trained on {len(X)} reactions ({_fp_backend})")
    return _rf_model


# ═══════════════════════════════════════════════════════════════════════════════
#  Transformer Array (multi-step pathway search)
# ═══════════════════════════════════════════════════════════════════════════════

_transformer_model = None


class _TransformerUnpickler(pickle.Unpickler):
    """Resolves legacy pickles saved from transformer.py as __main__."""

    def find_class(self, module, name):
        if module == "__main__" and name in {"TransformerArray", "ReactionTransformer"}:
            import transformer
            return getattr(transformer, name)
        return super().find_class(module, name)


def _load_transformer_model():
    global _transformer_model
    if _transformer_model is not None:
        return _transformer_model

    model_file = os.path.join(PROJECT_ROOT, "transformer_models", "transformers.pkl")
    if not os.path.exists(model_file):
        print(f"[WARNING] Transformer model not found at {model_file}")
        return None

    try:
        with open(model_file, "rb") as fh:
            _transformer_model = pickle.load(fh)
    except AttributeError:
        with open(model_file, "rb") as fh:
            _transformer_model = _TransformerUnpickler(fh).load()
    print(f"[Transformer Array] Loaded from {model_file}")
    return _transformer_model


def get_rf_model():
    return _load_rf_model()


def get_transformer_model():
    return _load_transformer_model()


# ═══════════════════════════════════════════════════════════════════════════════
#  Fermentation detailed pipeline (MLP + rule engine + validated A*)
# ═══════════════════════════════════════════════════════════════════════════════

_fer_predictor = None
_fer_engine = None
_fer_stack_ready = False


def _load_fermentation_stack():
    """Lazy-load fermentation predictor + rule engine for detailed search."""
    global _fer_predictor, _fer_engine, _fer_stack_ready

    if _fer_stack_ready and _fer_predictor is not None and _fer_engine is not None:
        return _fer_predictor, _fer_engine, None

    try:
        from fermentation.data_pipeline import load_all_reactions
        from fermentation.reaction_model import ReactionPredictor, MODEL_PATH as FER_MODEL_PATH
        from fermentation.rule_engine import ReactionRuleEngine, RULES_PATH as FER_RULES_PATH
    except Exception as exc:
        return None, None, f"Unable to import fermentation modules: {exc}"

    data_dir = os.path.join(PROJECT_ROOT, "SMILES")
    model_path = os.path.join(PROJECT_ROOT, FER_MODEL_PATH)
    rules_path = os.path.join(PROJECT_ROOT, FER_RULES_PATH)

    all_rxns = load_all_reactions(data_dir=data_dir)
    valid_rxns = [r for r in all_rxns if r.valid]

    predictor = ReactionPredictor()
    if os.path.exists(model_path):
        try:
            from sklearn.exceptions import InconsistentVersionWarning
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                predictor.load(model_path)

            has_version_mismatch = any(
                issubclass(w.category, InconsistentVersionWarning)
                for w in caught
            )
            if has_version_mismatch:
                predictor.train(valid_rxns)
                predictor.save(model_path)
        except Exception:
            predictor.train(valid_rxns)
            predictor.save(model_path)
    else:
        predictor.train(valid_rxns)
        predictor.save(model_path)

    if os.path.exists(rules_path):
        try:
            engine = ReactionRuleEngine.load(rules_path)
        except Exception:
            engine = ReactionRuleEngine()
            engine.build_from_reactions(all_rxns)
            engine.save(rules_path)
    else:
        engine = ReactionRuleEngine()
        engine.build_from_reactions(all_rxns)
        engine.save(rules_path)

    _fer_predictor = predictor
    _fer_engine = engine
    _fer_stack_ready = True
    return _fer_predictor, _fer_engine, None


def _molecule_meta(smiles):
    """Return formula, exact MW, and carbon count for a SMILES string."""
    from fermentation.features import molecular_formula, molecular_weight, count_carbons
    return {
        "formula": molecular_formula(smiles),
        "mw": round(float(molecular_weight(smiles)), 1),
        "carbons": int(count_carbons(smiles)),
    }


def _validate_pathway_steps(steps):
    """Run chemical sanity checks similar to demo_test.py output."""
    from fermentation.validation import (
        is_cofactor, is_valid_smiles,
        check_carbon_delta, check_mw_ratio,
    )
    from fermentation.features import molecular_weight

    total = 0
    passed = 0
    issues = []

    for step in steps:
        total += 1
        step_issues = []

        if is_cofactor(step.product):
            step_issues.append("product is a cofactor")

        if not is_valid_smiles(step.product):
            step_issues.append("invalid product SMILES")

        ok_carbon, msg_carbon = check_carbon_delta(step.reactant, step.product, step.reaction_type)
        if not ok_carbon:
            mw_r = molecular_weight(step.reactant)
            mw_p = molecular_weight(step.product)
            if not (mw_r > 400 or mw_p > 400):
                step_issues.append(msg_carbon)

        ok_mw, msg_mw = check_mw_ratio(step.reactant, step.product)
        if not ok_mw:
            mw_r = molecular_weight(step.reactant)
            mw_p = molecular_weight(step.product)
            if not (mw_r > 400 or mw_p > 400):
                step_issues.append(msg_mw)

        if step_issues:
            for issue in step_issues:
                issues.append(f"Step {step.step_number}: {issue}")
        else:
            passed += 1

    return {
        "passed": passed,
        "total": total,
        "issues": issues,
    }


def search_pathway_detailed(
    reactant_smiles,
    product_smiles,
    expected_type="multi-step",
    expected_max_steps=5,
):
    """Detailed search payload for the UI (mirrors demo_test.py style output)."""
    from fermentation.pathway_search import astar_search
    from fermentation.validation import canonical

    predictor, engine, load_err = _load_fermentation_stack()
    if load_err:
        return {"error": load_err}

    reactant_canon = canonical(reactant_smiles)
    if reactant_canon is None:
        return {"error": "Invalid reactant SMILES"}
    product_canon = canonical(product_smiles)
    if product_canon is None:
        return {"error": "Invalid product SMILES"}

    prediction = predictor.predict([reactant_canon], [product_canon])
    top3 = sorted(
        prediction["all_probabilities"].items(),
        key=lambda x: -x[1],
    )[:3]

    try:
        max_steps = int(expected_max_steps)
    except Exception:
        max_steps = 5
    if max_steps <= 0:
        max_steps = 5

    pathways = astar_search(reactant_canon, product_canon, engine, max_steps=max_steps)
    best = pathways[0] if pathways else None

    detailed_steps = []
    pathway_compounds = [reactant_canon]

    if best is not None:
        for step in best.steps:
            step_row = {
                "step_number": step.step_number,
                "reaction_type": step.reaction_type,
                "enzyme": step.enzyme,
                "rule_id": step.rule_id,
                "reactant": step.reactant,
                "reactant_meta": _molecule_meta(step.reactant),
                "product": step.product,
                "product_meta": _molecule_meta(step.product),
                "carbon_delta": int(step.carbon_out - step.carbon_in),
                "step_similarity": round(float(step.similarity), 4),
            }
            detailed_steps.append(step_row)
            pathway_compounds.append(step.product)

    compounds_with_names = [
        {
            "smiles": smi,
            "name": smiles_to_name(smi),
        }
        for smi in pathway_compounds
    ]

    chem = _validate_pathway_steps(best.steps if best is not None else [])
    found = bool(best is not None and best.found)
    length = int(best.length) if best is not None else 0
    similarity = round(float(best.similarity), 4) if best is not None else 0.0
    score = round(float(best.score), 4) if best is not None else 0.0

    return {
        # Backward-compatible fields already used by existing UI
        "found": found,
        "steps": length,
        "similarity": similarity,
        "pathway": compounds_with_names,
        "reactant_smiles": reactant_canon,
        "product_smiles": product_canon,

        # Detailed fields for advanced UI rendering
        "reactant_meta": _molecule_meta(reactant_canon),
        "product_meta": _molecule_meta(product_canon),
        "expected": {
            "reaction_type": expected_type or "multi-step",
            "max_steps": max_steps,
        },
        "mlp_prediction": {
            "reaction_type": prediction["reaction_type"],
            "confidence": round(float(prediction["confidence"]), 4),
            "top3": [
                {
                    "reaction_type": rtype,
                    "probability": round(float(prob), 4),
                    "is_top1": rtype == prediction["reaction_type"],
                }
                for rtype, prob in top3
            ],
        },
        "pathway_details": {
            "found": found,
            "length": length,
            "score": score,
            "similarity": similarity,
            "steps": detailed_steps,
        },
        "checks": {
            "pathway_within_step_limit": (length <= max_steps) if best is not None else False,
            "chemical_validity": chem,
        },
    }


def search_pathway_detailed_by_names(
    reactant_name,
    product_name,
    expected_type="multi-step",
    expected_max_steps=5,
):
    """Detailed pathway search that accepts molecule names."""
    reactant_smiles = name_to_smiles(reactant_name)
    if reactant_smiles is None:
        return {"error": f"Could not find SMILES for reactant: '{reactant_name}'"}

    product_smiles = name_to_smiles(product_name)
    if product_smiles is None:
        return {"error": f"Could not find SMILES for product: '{product_name}'"}

    result = search_pathway_detailed(
        reactant_smiles,
        product_smiles,
        expected_type=expected_type,
        expected_max_steps=expected_max_steps,
    )
    result["reactant_name"] = reactant_name
    result["product_name"] = product_name
    return result


# ═══════════════════════════════════════════════════════════════════════════════
#  High-level inference (called by views)
# ═══════════════════════════════════════════════════════════════════════════════

def predict_from_name(molecule_name):
    """
    Full prediction pipeline:
    1. Convert molecule name → SMILES via PubChem
    2. Classify pathway via RF
    3. Convert all output SMILES back to names
    """
    # Step 1: Name → SMILES
    smiles = name_to_smiles(molecule_name)
    if smiles is None:
        return {"error": f"Could not find SMILES for molecule: '{molecule_name}'"}

    # Step 2: Classify
    rf = get_rf_model()
    classification = None
    if rf is not None:
        import numpy as np
        dummy_rxn = f"{smiles} >> {smiles}"
        fp = reaction_fp(dummy_rxn).reshape(1, -1)
        pred = rf.predict(fp)
        pathway_id = int(pred[0])
        classification = {
            "pathway_id": pathway_id,
            "pathway_name": PATHWAY_NAMES.get(pathway_id, f"Unknown ({pathway_id})"),
            "pathway_description": PATHWAY_DESCRIPTIONS.get(pathway_id, ""),
        }

    # Step 3: Pathway search
    tf = get_transformer_model()
    pathway_result = None
    if tf is not None:
        result = tf.search(smiles, smiles)
        pathway_with_names = []
        for smi in result.get("pathway", []):
            compound_name = smiles_to_name(smi)
            pathway_with_names.append({"smiles": smi, "name": compound_name})
        pathway_result = {
            "found": result["found"],
            "steps": result["steps"],
            "similarity": round(result["similarity"], 4),
            "pathway": pathway_with_names,
        }

    return {
        "molecule_name": molecule_name,
        "smiles": smiles,
        "classification": classification,
        "pathway_search": pathway_result,
    }


def classify_reaction(reaction_smiles):
    """Classify a reaction SMILES 'A >> B' into one of the 4 pathways."""
    rf = get_rf_model()
    if rf is None:
        return {"error": "RF classifier not available — rdkit/openbabel not installed"}

    fp = reaction_fp(reaction_smiles).reshape(1, -1)
    pred = rf.predict(fp)
    pathway_id = int(pred[0])

    try:
        react_str, prod_str = reaction_smiles.split(">>")
        reactant_names = [smiles_to_name(s.strip()) for s in react_str.split(".") if s.strip()]
        product_names = [smiles_to_name(s.strip()) for s in prod_str.split(".") if s.strip()]
    except Exception:
        reactant_names = []
        product_names = []

    return {
        "pathway_id": pathway_id,
        "pathway_name": PATHWAY_NAMES.get(pathway_id, f"Unknown ({pathway_id})"),
        "pathway_description": PATHWAY_DESCRIPTIONS.get(pathway_id, ""),
        "reaction_smiles": reaction_smiles,
        "reactants": reactant_names,
        "products": product_names,
    }


def search_pathway(reactant_smiles, product_smiles):
    """Search for a multi-step pathway between two compounds (SMILES)."""
    tf = get_transformer_model()
    if tf is None:
        return {"error": "Transformer model not available"}

    result = tf.search(reactant_smiles, product_smiles)
    pathway_with_names = []
    for smi in result.get("pathway", []):
        compound_name = smiles_to_name(smi)
        pathway_with_names.append({"smiles": smi, "name": compound_name})

    return {
        "found": result["found"],
        "steps": result["steps"],
        "similarity": round(result["similarity"], 4),
        "pathway": pathway_with_names,
        "reactant_smiles": reactant_smiles,
        "product_smiles": product_smiles,
    }


def search_pathway_by_names(reactant_name, product_name):
    """Search for a multi-step pathway — accepts molecule names."""
    reactant_smiles = name_to_smiles(reactant_name)
    if reactant_smiles is None:
        return {"error": f"Could not find SMILES for reactant: '{reactant_name}'"}

    product_smiles = name_to_smiles(product_name)
    if product_smiles is None:
        return {"error": f"Could not find SMILES for product: '{product_name}'"}

    result = search_pathway(reactant_smiles, product_smiles)
    result["reactant_name"] = reactant_name
    result["product_name"] = product_name
    return result
