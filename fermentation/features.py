"""
Feature extraction
──────────────────
  • Morgan fingerprints (ECFP4) for molecules
  • Reaction difference fingerprint
  • Reaction-type label vector
  • Enzyme hash encoding
"""

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs

from .constants import N_BITS, FP_RADIUS

RDLogger.DisableLog("rdApp.*")


def mol_fingerprint(smiles: str) -> np.ndarray:
    """Compute Morgan ECFP4 fingerprint for a single SMILES string."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(N_BITS, dtype=np.float32)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=FP_RADIUS, nBits=N_BITS)
    arr = np.zeros(N_BITS, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def multi_mol_fingerprint(smiles_list: list[str]) -> np.ndarray:
    """Sum of Morgan fingerprints for a list of SMILES (multi-component side)."""
    fp = np.zeros(N_BITS, dtype=np.float32)
    for smi in smiles_list:
        fp += mol_fingerprint(smi)
    return fp


def reaction_fingerprint(reactant_smiles: list[str],
                         product_smiles: list[str]) -> np.ndarray:
    """
    Reaction difference fingerprint:  product_fp - reactant_fp.
    This captures the chemical change.
    """
    r_fp = multi_mol_fingerprint(reactant_smiles)
    p_fp = multi_mol_fingerprint(product_smiles)
    return p_fp - r_fp


def reaction_concat_fingerprint(reactant_smiles: list[str],
                                product_smiles: list[str]) -> np.ndarray:
    """
    Concatenated fingerprint: [reactant_fp | product_fp | diff_fp]
    Total dimension = 3 × N_BITS.  Gives the NN more signal.
    """
    r_fp = multi_mol_fingerprint(reactant_smiles)
    p_fp = multi_mol_fingerprint(product_smiles)
    d_fp = p_fp - r_fp
    return np.concatenate([r_fp, p_fp, d_fp])


def tanimoto_similarity(fp1: np.ndarray, fp2: np.ndarray) -> float:
    """Tanimoto (Jaccard) similarity between two bit vectors."""
    intersection = float(np.dot(fp1, fp2))
    union = float(fp1.sum() + fp2.sum() - intersection)
    return intersection / union if union > 0 else 0.0


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-10 or nb < 1e-10:
        return 0.0
    return float(np.dot(a, b) / (na * nb))
