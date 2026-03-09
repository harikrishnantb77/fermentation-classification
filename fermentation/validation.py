"""
Chemical validation utilities
─────────────────────────────
  • Validate SMILES strings
  • Valence checking
  • Canonical SMILES comparison
  • Sanitization
"""

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def is_valid_smiles(smiles: str) -> bool:
    """Check if SMILES is parseable and chemically valid."""
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        return False
    try:
        Chem.SanitizeMol(mol)
        return True
    except Exception:
        return False


def check_valence(smiles: str) -> bool:
    """Check that all atoms have valid valences."""
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        return False
    try:
        Chem.SanitizeMol(mol,
            Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        return True
    except Exception:
        return False


def canonical(smiles: str) -> str | None:
    """Return canonical SMILES or None."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def smiles_match(smi1: str, smi2: str) -> bool:
    """Check if two SMILES represent the same molecule (canonical comparison)."""
    c1 = canonical(smi1)
    c2 = canonical(smi2)
    if c1 is None or c2 is None:
        return False
    return c1 == c2


def validate_reaction_products(product_smiles: list[str]) -> list[str]:
    """Filter a list of predicted product SMILES, keeping only valid ones."""
    valid = []
    for smi in product_smiles:
        c = canonical(smi)
        if c is not None and check_valence(c):
            valid.append(c)
    return valid
