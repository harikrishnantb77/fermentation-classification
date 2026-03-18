"""
Feature extraction & molecular descriptors
────────────────────────────────────────────
  • Morgan fingerprints (ECFP4) for molecules
  • Reaction difference / concatenation fingerprints
  • Atom counting, molecular weight, molecular formula
  • Similarity metrics (Tanimoto, cosine)
"""

from collections import Counter

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs, Descriptors

from .constants import N_BITS, FP_RADIUS

RDLogger.DisableLog("rdApp.*")


# ── Fingerprints ──────────────────────────────────────────────────────────────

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
    """Reaction difference fingerprint:  product_fp - reactant_fp."""
    r_fp = multi_mol_fingerprint(reactant_smiles)
    p_fp = multi_mol_fingerprint(product_smiles)
    return p_fp - r_fp


def reaction_concat_fingerprint(reactant_smiles: list[str],
                                product_smiles: list[str]) -> np.ndarray:
    """Concatenated fingerprint: [reactant_fp | product_fp | diff_fp]
    Total dimension = 3 × N_BITS."""
    r_fp = multi_mol_fingerprint(reactant_smiles)
    p_fp = multi_mol_fingerprint(product_smiles)
    d_fp = p_fp - r_fp
    return np.concatenate([r_fp, p_fp, d_fp])


# ── Similarity ────────────────────────────────────────────────────────────────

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


def smiles_tanimoto(smi1: str, smi2: str) -> float:
    """Tanimoto similarity between two SMILES strings."""
    return tanimoto_similarity(mol_fingerprint(smi1), mol_fingerprint(smi2))


# ── Molecular descriptors ────────────────────────────────────────────────────

def count_atoms(smiles: str) -> dict[str, int]:
    """Return {element_symbol: count} for all atoms in the molecule."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {}
    mol = Chem.AddHs(mol)
    counts: dict[str, int] = Counter()
    for atom in mol.GetAtoms():
        counts[atom.GetSymbol()] += 1
    return dict(counts)


def count_carbons(smiles: str) -> int:
    """Count carbon atoms in a molecule."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0
    return sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 6)


def count_heavy_atoms(smiles: str) -> int:
    """Count non-hydrogen atoms."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0
    return mol.GetNumHeavyAtoms()


def molecular_weight(smiles: str) -> float:
    """Exact molecular weight in Daltons."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0.0
    return Descriptors.ExactMolWt(mol)


def molecular_formula(smiles: str) -> str:
    """Return molecular formula string e.g. 'C6H12O6'."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    return Chem.rdMolDescriptors.CalcMolFormula(mol)
