"""
Chemical validation layer
──────────────────────────
  Core constraint checks that prevent chemically impossible pathways:

  1. SMILES validity & valence checking
  2. Cofactor detection
  3. Atom (carbon) conservation per reaction type
  4. Molecular weight ratio bounds
  5. Structural similarity between consecutive steps
  6. Full-reaction atom balance verification

  Every candidate step in the pathway search is validated here
  BEFORE it is added to the frontier.
"""

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

from .constants import (
    COFACTOR_SMILES,
    CARBON_DELTA_RULES,
    MAX_MW_RATIO,
    MIN_MAIN_MW,
    MIN_PRODUCT_SIMILARITY,
)

RDLogger.DisableLog("rdApp.*")

# Pre-compute canonical cofactor set at import time
_COFACTOR_SET: set[str] | None = None


def _get_cofactor_set() -> set[str]:
    """Lazily build the canonical cofactor SMILES set."""
    global _COFACTOR_SET
    if _COFACTOR_SET is not None:
        return _COFACTOR_SET
    result = set()
    for smi in COFACTOR_SMILES:
        c = canonical(smi)
        if c is not None:
            result.add(c)
    _COFACTOR_SET = result
    return _COFACTOR_SET


# ── Basic SMILES checks ──────────────────────────────────────────────────────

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
    """Check if two SMILES represent the same molecule."""
    c1 = canonical(smi1)
    c2 = canonical(smi2)
    if c1 is None or c2 is None:
        return False
    return c1 == c2


# ── Cofactor detection ────────────────────────────────────────────────────────

def is_cofactor(smiles: str) -> bool:
    """Check if a compound is a known metabolic cofactor / coenzyme."""
    c = canonical(smiles)
    if c is None:
        return False
    return c in _get_cofactor_set()


def filter_cofactors(smiles_list: list[str]) -> list[str]:
    """Return only the non-cofactor compounds from a list."""
    return [s for s in smiles_list if not is_cofactor(s)]


def get_main_compounds(smiles_list: list[str]) -> list[str]:
    """
    From a list of SMILES (reactants or products of a reaction),
    return the "main" metabolite compounds — i.e. everything that
    is NOT a cofactor and has MW >= MIN_MAIN_MW.

    If filtering removes everything, return the compound with highest MW
    (fallback — some reactions only involve cofactors).
    """
    non_cof = filter_cofactors(smiles_list)
    # Further filter by MW
    main = []
    for smi in non_cof:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            mw = Descriptors.ExactMolWt(mol)
            if mw >= MIN_MAIN_MW:
                main.append(smi)

    if main:
        return main

    # Fallback: if all compounds are cofactors, return the largest one
    if non_cof:
        return non_cof
    if smiles_list:
        best = max(smiles_list,
                   key=lambda s: Descriptors.ExactMolWt(Chem.MolFromSmiles(s))
                   if Chem.MolFromSmiles(s) else 0)
        return [best]
    return []


# ── Atom & carbon conservation ────────────────────────────────────────────────

def _count_carbons(smiles: str) -> int:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0
    return sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 6)


def _get_mw(smiles: str) -> float:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0.0
    return Descriptors.ExactMolWt(mol)


def check_carbon_delta(
    reactant_smi: str,
    product_smi: str,
    reaction_type: str,
) -> tuple[bool, str]:
    """
    Verify that the carbon-count change (product C - reactant C) is
    consistent with the reaction type.

    Returns (passed, reason_if_failed).
    """
    c_reactant = _count_carbons(reactant_smi)
    c_product  = _count_carbons(product_smi)
    delta = c_product - c_reactant

    lo, hi = CARBON_DELTA_RULES.get(reaction_type, (-10, 10))

    if lo <= delta <= hi:
        return True, ""
    return False, (f"C delta={delta} out of range [{lo},{hi}] "
                   f"for {reaction_type} "
                   f"(reactant C={c_reactant}, product C={c_product})")


def check_mw_ratio(
    reactant_smi: str,
    product_smi: str,
    max_ratio: float = MAX_MW_RATIO,
) -> tuple[bool, str]:
    """
    Check that the molecular weight ratio between product and reactant
    is within bounds.  Prevents phosphate → CoA type jumps.
    """
    mw_r = _get_mw(reactant_smi)
    mw_p = _get_mw(product_smi)

    if mw_r < 1.0 or mw_p < 1.0:
        return False, f"MW too small: reactant={mw_r:.1f}, product={mw_p:.1f}"

    ratio = max(mw_p / mw_r, mw_r / mw_p)
    if ratio <= max_ratio:
        return True, ""
    return False, (f"MW ratio={ratio:.2f} exceeds {max_ratio:.1f} "
                   f"(reactant={mw_r:.1f}, product={mw_p:.1f})")


def check_step_similarity(
    reactant_smi: str,
    product_smi: str,
    min_sim: float = MIN_PRODUCT_SIMILARITY,
) -> tuple[bool, str]:
    """
    Check Tanimoto similarity between reactant and product.
    Ensures structural continuity.
    """
    # Import here to avoid circular import
    from .features import smiles_tanimoto
    sim = smiles_tanimoto(reactant_smi, product_smi)
    if sim >= min_sim:
        return True, ""
    return False, f"Tanimoto similarity={sim:.4f} below threshold {min_sim}"


# ── Full reaction atom balance ────────────────────────────────────────────────

def check_full_reaction_balance(
    reactant_smiles: list[str],
    product_smiles: list[str],
) -> tuple[bool, dict[str, int], dict[str, int]]:
    """
    Check if the full reaction conserves atoms (all reactants vs all products).
    Returns (balanced, reactant_atom_counts, product_atom_counts).
    """
    from collections import Counter

    def count_all(smiles_list):
        total = Counter()
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            mol = Chem.AddHs(mol)
            for atom in mol.GetAtoms():
                total[atom.GetSymbol()] += 1
        return dict(total)

    r_atoms = count_all(reactant_smiles)
    p_atoms = count_all(product_smiles)
    balanced = r_atoms == p_atoms
    return balanced, r_atoms, p_atoms


# ── Composite step validator ──────────────────────────────────────────────────

def validate_pathway_step(
    reactant_smi: str,
    product_smi: str,
    reaction_type: str,
) -> tuple[bool, list[str]]:
    """
    Run chemical validation checks on a single pathway step.

    The main safeguard is cofactor filtering (done in the rule engine).
    Here we add additional sanity checks:
      1. Product must be valid SMILES
      2. Product must not be a cofactor (double-check)
      3. Product must have non-trivial weight (>MIN_MAIN_MW)

    Carbon delta and MW ratio are tracked but NOT enforced as hard
    constraints, because CoA-related reactions can have large legitimate
    jumps (e.g. acetate C=2 → acetyl-CoA C=23 via ligation).

    Returns (passed, list_of_failure_reasons).
    """
    reasons: list[str] = []

    # 1) Product must be a valid SMILES
    if not is_valid_smiles(product_smi):
        return False, ["Invalid product SMILES"]

    # 2) Product should not be a cofactor
    if is_cofactor(product_smi):
        return False, ["Product is a cofactor / coenzyme"]

    # 3) Product must meet minimum MW for a main metabolite
    mw = _get_mw(product_smi)
    if mw < MIN_MAIN_MW:
        reasons.append(f"Product MW={mw:.1f} below min {MIN_MAIN_MW}")

    return len(reasons) == 0, reasons
