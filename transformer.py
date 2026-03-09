#!/usr/bin/env python3
"""
Linear Regression Transformer Array
Multi-Step Fermentation Pathway Search
========================================
Architecture
─────────────
  4 pathways × 4 transformers = 16 Ridge regression models.

  Each transformer is a linear map:
       product_fp ≈ W · reactant_fp + b

  Reactions in each pathway are clustered into 4 groups
  (by reaction fingerprint) using K-Means.  Each cluster
  trains one transformer via cross-validated Ridge regression.

  At inference time a beam search (width=16) applies
  transformers iteratively (≤ 5 steps) and maps every
  predicted fingerprint to the nearest known compound in
  the training library, building the best pathway found.

Fingerprints
─────────────
  RDKit   → Morgan ECFP4, 2048 bits  (preferred)
  Fallback → OpenBabel FP2, 2048 bits

Usage
─────────────
  python transformer.py                   # train + demo
  python transformer.py "SMI1" "SMI2"     # search only
"""

import os
import pickle
import warnings
import logging
from typing import Optional

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score

warnings.filterwarnings("ignore")
# Suppress RDKit C++ stderr noise
logging.getLogger("rdkit").setLevel(logging.CRITICAL)

# ── Fingerprint backend ───────────────────────────────────────────────────────
try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, DataStructs

    RDLogger.DisableLog("rdApp.*")          # silence all RDKit C++ messages

    def mol_fp(smiles: str, n_bits: int = 2048) -> np.ndarray:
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

    BACKEND = "rdkit (Morgan ECFP4, r=2)"

except ImportError:
    from openbabel import pybel  # type: ignore

    def mol_fp(smiles: str, n_bits: int = 2048) -> np.ndarray:  # type: ignore[misc]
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

    BACKEND = "openbabel (FP2)"

# ── Constants ─────────────────────────────────────────────────────────────────
DATA_DIR        = "SMILES"
MODEL_DIR       = "transformer_models"
MODEL_FILE      = os.path.join(MODEL_DIR, "transformers.pkl")

N_PATHWAYS      = 4
N_TRANSFORMERS  = 4          # per pathway → 16 total
N_BITS          = 2048
MAX_STEPS       = 5
SIM_THRESHOLD   = 0.90       # cosine similarity to declare success

# Ridge: 25 alpha values log-spaced in [0.01, 10 000]
RIDGE_ALPHAS    = np.logspace(-2, 4, 25).tolist()
CV_FOLDS        = 5

# K-Means tuning
KM_N_INIT       = 30
KM_MAX_ITER     = 1000

# Beam search
BEAM_WIDTH      = 16
NN_TOP_K        = 3          # nearest neighbours per transformer prediction

PATHWAY_NAMES = {
    1: "Glycolysis",
    2: "Pyruvate Metabolism",
    3: "Propanoate Metabolism",
    4: "Butanoate Metabolism",
}

os.makedirs(MODEL_DIR, exist_ok=True)


# ── Utility ───────────────────────────────────────────────────────────────────
def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na > 1e-10 and nb > 1e-10 else 0.0


# ── Data loader ───────────────────────────────────────────────────────────────
def load_data() -> tuple:
    """
    Reads SMILES/{1..4}.txt, computes per-compound Morgan fingerprints,
    builds per-pathway reaction-fingerprint matrices for clustering.

    Returns
    -------
    per_pathway : dict  {pid: {"react": ndarray, "prod": ndarray, "rxn": ndarray}}
    all_fps     : ndarray  shape (N_compounds, N_BITS)
    all_smiles  : list[str]
    """
    per_pathway: dict = {}
    compound_index: dict = {}   # smiles → global index
    all_fps_list: list  = []
    all_smi_list: list  = []

    for pid in range(1, N_PATHWAYS + 1):
        fpath = os.path.join(DATA_DIR, f"{pid}.txt")
        if not os.path.exists(fpath):
            print(f"  [!] Missing data file: {fpath}")
            continue

        react_fps, prod_fps, rxn_fps = [], [], []

        with open(fpath, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue

                parts = line.split(" ", 1)
                if len(parts) < 2:
                    continue

                rest = parts[1]
                # strip enzyme description (everything before last semicolon)
                if ";" in rest:
                    _, reaction = rest.rsplit(";", 1)
                else:
                    reaction = rest

                reaction = reaction.strip()
                if ">>" not in reaction:
                    continue

                left, right = reaction.split(">>", 1)

                # ── accumulate reactant fingerprint ──────────────────────────
                r_fp = np.zeros(N_BITS, dtype=np.float32)
                for smi in left.split("."):
                    smi = smi.strip()
                    if not smi:
                        continue
                    fp = mol_fp(smi)
                    r_fp += fp
                    if smi not in compound_index:
                        compound_index[smi] = len(all_fps_list)
                        all_fps_list.append(fp)
                        all_smi_list.append(smi)

                # ── accumulate product fingerprint ────────────────────────────
                p_fp = np.zeros(N_BITS, dtype=np.float32)
                for smi in right.split("."):
                    smi = smi.strip()
                    if not smi:
                        continue
                    fp = mol_fp(smi)
                    p_fp += fp
                    if smi not in compound_index:
                        compound_index[smi] = len(all_fps_list)
                        all_fps_list.append(fp)
                        all_smi_list.append(smi)

                if r_fp.sum() < 1 or p_fp.sum() < 1:
                    continue  # skip zero-fp reactions

                react_fps.append(r_fp)
                prod_fps.append(p_fp)
                rxn_fps.append(p_fp - r_fp)  # delta-fp used for clustering

        if react_fps:
            per_pathway[pid] = {
                "react": np.array(react_fps, dtype=np.float32),
                "prod":  np.array(prod_fps,  dtype=np.float32),
                "rxn":   np.array(rxn_fps,   dtype=np.float32),
            }
            print(f"  Pathway {pid} ({PATHWAY_NAMES[pid]}): {len(react_fps)} reactions loaded")
        else:
            print(f"  Pathway {pid} ({PATHWAY_NAMES[pid]}): 0 reactions — skipped")

    all_fps = (
        np.array(all_fps_list, dtype=np.float32)
        if all_fps_list
        else np.zeros((0, N_BITS), dtype=np.float32)
    )
    return per_pathway, all_fps, all_smi_list


# ── Single transformer ────────────────────────────────────────────────────────
class ReactionTransformer:
    """
    One Ridge regression model trained on a cluster of similar reactions.
    Maps  reactant_fp  →  predicted product_fp  in Morgan fingerprint space.
    """

    def __init__(self, pathway_id: int, transformer_id: int):
        self.pathway_id     = pathway_id
        self.transformer_id = transformer_id
        self.model: Optional[RidgeCV] = None
        self._constant: Optional[np.ndarray] = None   # fallback for tiny clusters
        self.r2          = 0.0
        self.n_samples   = 0
        self.best_alpha: Optional[float] = None

    # ── Training ──────────────────────────────────────────────────────────────
    def fit(self, X: np.ndarray, Y: np.ndarray) -> None:
        self.n_samples = len(X)
        if len(X) == 0:
            self._constant = np.zeros(N_BITS, dtype=np.float32)
            return
        if len(X) == 1:
            # Cannot fit a regression on a single sample — store constant
            self._constant = Y[0].copy()
            return

        cv = min(CV_FOLDS, len(X))
        self.model = RidgeCV(alphas=RIDGE_ALPHAS, cv=cv)
        self.model.fit(X, Y)
        self.best_alpha = float(self.model.alpha_)
        Y_pred = self.model.predict(X)
        # multi-output R² (mean across all 2048 bits)
        self.r2 = float(r2_score(Y, Y_pred, multioutput="uniform_average"))

    # ── Inference ─────────────────────────────────────────────────────────────
    def transform(self, fp: np.ndarray) -> np.ndarray:
        if self.model is None:
            return (
                self._constant.copy()
                if self._constant is not None
                else np.zeros(N_BITS, dtype=np.float32)
            )
        return self.model.predict(fp.reshape(1, -1))[0].astype(np.float32)

    def __repr__(self) -> str:
        alpha_str = f"{self.best_alpha:.4f}" if self.best_alpha is not None else "const"
        return (
            f"Transformer(path={self.pathway_id}, id={self.transformer_id}, "
            f"n={self.n_samples}, R²={self.r2:.4f}, α={alpha_str})"
        )


# ── Full transformer array ────────────────────────────────────────────────────
class TransformerArray:
    """
    Holds all 16 transformers (4 per pathway) plus the compound library.
    Exposes a beam-search multi-step pathway search.
    """

    def __init__(self):
        self.transformers: dict = {}          # {pid: [T0, T1, T2, T3]}
        self.all_fps:   np.ndarray = np.zeros((0, N_BITS), dtype=np.float32)
        self.all_smiles: list = []
        self._unit_fps: Optional[np.ndarray] = None   # unit-normed, for fast cosine lookup

    # ── Internal helpers ──────────────────────────────────────────────────────
    def _build_unit_fps(self) -> None:
        norms = np.linalg.norm(self.all_fps, axis=1, keepdims=True) + 1e-10
        self._unit_fps = (self.all_fps / norms).astype(np.float32)

    def _nearest(self, query_fp: np.ndarray, top_k: int = NN_TOP_K) -> list:
        """Return [(compound_idx, cosine_sim), ...] for the top_k nearest compounds."""
        if self._unit_fps is None or len(self._unit_fps) == 0:
            return []
        q_norm = np.linalg.norm(query_fp)
        if q_norm < 1e-10:
            return []
        q_unit = (query_fp / q_norm).astype(np.float32)
        sims = self._unit_fps @ q_unit                            # shape (N_compounds,)
        k = min(top_k, len(sims))
        top_idx = np.argpartition(sims, -k)[-k:]
        top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
        return [(int(i), float(sims[i])) for i in top_idx]

    # ── Training ──────────────────────────────────────────────────────────────
    def train(self, per_pathway: dict, all_fps: np.ndarray, all_smiles: list) -> None:
        self.all_fps    = all_fps
        self.all_smiles = all_smiles
        self._build_unit_fps()

        n_total = sum(len(v["react"]) for v in per_pathway.values())
        print(f"\n  Backend      : {BACKEND}")
        print(f"  N_BITS       : {N_BITS}")
        print(f"  Pathways     : {N_PATHWAYS} × {N_TRANSFORMERS} transformers = {N_PATHWAYS * N_TRANSFORMERS} total")
        print(f"  Reactions    : {n_total}")
        print(f"  Compounds    : {len(all_smiles)}")
        print(f"  Ridge alphas : logspace(-2,4,25)  |  CV folds : {CV_FOLDS}")
        print(f"  K-Means      : k={N_TRANSFORMERS}, n_init={KM_N_INIT}, max_iter={KM_MAX_ITER}")
        print(f"  Beam width   : {BEAM_WIDTH}  |  Max steps : {MAX_STEPS}\n")

        all_r2 = []

        for pid in range(1, N_PATHWAYS + 1):
            print(f"  ── Pathway {pid}: {PATHWAY_NAMES[pid]} ──────────────────────────")

            if pid not in per_pathway:
                # No data — create dummy constant transformers
                self.transformers[pid] = [ReactionTransformer(pid, t) for t in range(N_TRANSFORMERS)]
                print(f"     (no data — dummy transformers inserted)")
                continue

            data       = per_pathway[pid]
            X, Y, R    = data["react"], data["prod"], data["rxn"]
            n          = len(X)

            # ── Cluster reactions by reaction-fingerprint (delta-fp) ──────────
            k = min(N_TRANSFORMERS, n)
            km = KMeans(
                n_clusters  = k,
                n_init      = KM_N_INIT,
                max_iter    = KM_MAX_ITER,
                algorithm   = "lloyd",
                random_state= 42,
            )
            labels = km.fit_predict(R)

            path_r2    = []
            transformers = []

            for t in range(k):
                mask = (labels == t)
                transformer = ReactionTransformer(pid, t)
                transformer.fit(X[mask], Y[mask])

                if transformer.best_alpha is not None:
                    print(
                        f"     T{t}: {mask.sum():4d} reactions | "
                        f"R²={transformer.r2:.4f} | α={transformer.best_alpha:.4f}"
                    )
                else:
                    print(
                        f"     T{t}: {mask.sum():4d} reactions | "
                        f"constant output (too few samples)"
                    )

                path_r2.append(transformer.r2)
                transformers.append(transformer)

            mean_r2 = float(np.mean(path_r2))
            print(f"     → Pathway mean R²: {mean_r2:.4f}")
            all_r2.append(mean_r2)
            self.transformers[pid] = transformers

        print(f"\n  Overall mean R²: {float(np.mean(all_r2)) if all_r2 else 0.0:.4f}")
        trained = sum(len(v) for v in self.transformers.values())
        print(f"[Training complete]  {trained} transformers ready.\n")

    # ── Beam-search pathway discovery ─────────────────────────────────────────
    def search(self, reactant_smiles: str, product_smiles: str) -> dict:
        """
        Beam search for a multi-step pathway from reactant to product.

        Algorithm
        ---------
        1. Compute target_fp = mol_fp(product_smiles)
        2. Beam initialised with (reactant_smiles, start_fp)
        3. Each step: expand every beam state by applying all 16 transformers
             • map predicted_fp → nearest known compound(s)
             • score = cosine_sim(compound_fp, target_fp)
             • skip if compound already in current path (no cycles)
        4. Keep top BEAM_WIDTH candidates; terminate early if score ≥ SIM_THRESHOLD
        5. Return best path found within MAX_STEPS steps

        Returns
        -------
        dict with:
            "found"       – bool
            "steps"       – int  (0 if direct match)
            "pathway"     – list[str]  SMILES of each intermediate compound
            "similarity"  – float  cosine similarity at final step
        """
        target_fp = mol_fp(product_smiles)
        start_fp  = mol_fp(reactant_smiles)
        start_sim = cosine_sim(start_fp, target_fp)

        # Direct match — no search needed
        if start_sim >= SIM_THRESHOLD:
            return {
                "found":      True,
                "steps":      0,
                "pathway":    [reactant_smiles],
                "similarity": start_sim,
            }

        # Beam state: (score, current_fp, path_list)
        beam: list = [(start_sim, start_fp, [reactant_smiles])]

        for step in range(MAX_STEPS):
            candidates: list = []

            for _, cur_fp, path in beam:
                # Apply every transformer across every pathway
                for pid, ts in self.transformers.items():
                    for t in ts:
                        pred_fp = t.transform(cur_fp)
                        hits    = self._nearest(pred_fp, top_k=NN_TOP_K)

                        for idx, _ in hits:
                            next_smi = self.all_smiles[idx]
                            if next_smi in path:
                                continue              # avoid cycles
                            next_fp  = self.all_fps[idx]
                            sim      = cosine_sim(next_fp, target_fp)
                            candidates.append((sim, next_fp, path + [next_smi]))

            if not candidates:
                break

            # Keep top BEAM_WIDTH states
            candidates.sort(key=lambda x: x[0], reverse=True)
            beam = candidates[:BEAM_WIDTH]

            best_sim, _, best_path = beam[0]
            if best_sim >= SIM_THRESHOLD:
                return {
                    "found":      True,
                    "steps":      step + 1,
                    "pathway":    best_path,
                    "similarity": best_sim,
                }

        # Return best-effort result
        best_sim, _, best_path = (
            beam[0] if beam else (start_sim, start_fp, [reactant_smiles])
        )
        return {
            "found":      False,
            "steps":      len(best_path) - 1,
            "pathway":    best_path,
            "similarity": best_sim,
        }


# ── Save / Load ────────────────────────────────────────────────────────────────
def save_model(model: TransformerArray) -> None:
    with open(MODEL_FILE, "wb") as fh:
        pickle.dump(model, fh, protocol=pickle.HIGHEST_PROTOCOL)
    size_kb = os.path.getsize(MODEL_FILE) // 1024
    print(f"[Saved] {MODEL_FILE}  ({size_kb} KB)")


def load_model() -> TransformerArray:
    with open(MODEL_FILE, "rb") as fh:
        return pickle.load(fh)


# ── Public API ─────────────────────────────────────────────────────────────────
def train() -> TransformerArray:
    """Full training pipeline.  Loads data → clusters → fits → saves model."""
    print("=" * 65)
    print("  Fermentation Pathway Transformer — Training")
    print("=" * 65)

    print("\n[1/2] Loading reaction data ...")
    per_pathway, all_fps, all_smiles = load_data()
    print(f"      {len(all_smiles)} unique compounds in library")

    print("\n[2/2] Training transformer array ...")
    model = TransformerArray()
    model.train(per_pathway, all_fps, all_smiles)

    save_model(model)
    return model


def search_pathway(
    reactant_smiles: str,
    product_smiles:  str,
    verbose: bool = True,
) -> dict:
    """
    Search for a multi-step pathway between two compounds.
    Loads the saved model if available; raises FileNotFoundError otherwise.
    """
    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError(
            f"No trained model found at '{MODEL_FILE}'. "
            "Run  transformer.train()  or  python transformer.py  first."
        )
    model = load_model()
    result = model.search(reactant_smiles, product_smiles)
    if verbose:
        _print_result(reactant_smiles, product_smiles, result)
    return result


# ── Pretty printer ─────────────────────────────────────────────────────────────
def _print_result(reactant: str, product: str, result: dict) -> None:
    w = 65
    print("\n" + "─" * w)
    print("  Pathway Search Result")
    print("─" * w)
    print(f"  Reactant   : {reactant[:80]}")
    print(f"  Target     : {product[:80]}")
    print(f"  Found      : {'YES ✓' if result['found'] else 'NO — best effort'}")
    print(f"  Steps      : {result['steps']}")
    print(f"  Similarity : {result['similarity']:.4f}  (threshold={SIM_THRESHOLD})")
    print(f"  Pathway    :")
    for i, smi in enumerate(result["pathway"]):
        prefix = "   " if i == 0 else " → "
        print(f"    {prefix} [{i}] {smi[:100]}")
    print("─" * w)


# ── CLI ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    if len(sys.argv) == 3:
        # Direct search mode: python transformer.py "SMI1" "SMI2"
        search_pathway(sys.argv[1], sys.argv[2])

    else:
        # Default: train then run demo searches
        trained_model = train()

        print("\n" + "=" * 65)
        print("  Demo — Example Pathway Searches")
        print("=" * 65)

        demos = [
            # Glycolysis: Glucose → Glucose-6-phosphate  (should be 1 step)
            (
                "OC[C@H]1O[C@@H](O)[C@H](O)[C@H](O)[C@H]1O",
                "OC[C@H]1O[C@@H](O)[C@H](O)[C@H](O)[C@H]1OP(=O)(O)O",
            ),
            # Glycolysis: Glucose → Fructose-1,6-bisphosphate  (multi-step)
            (
                "OC[C@H]1O[C@@H](O)[C@H](O)[C@H](O)[C@H]1O",
                "C(C1C(C(C(O1)(COP(=O)(O)O)O)O)O)OP(=O)(O)O",
            ),
            # Pyruvate → Acetaldehyde  (decarboxylation)
            (
                "CC(=O)C(=O)[O-]",
                "CC=O",
            ),
        ]

        for r, p in demos:
            result = trained_model.search(r, p)
            _print_result(r, p, result)
