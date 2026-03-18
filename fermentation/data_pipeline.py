"""
Dataset preparation pipeline
─────────────────────────────
  • Load raw SMILES reaction files
  • Validate & canonicalize SMILES via RDKit
  • Extract reaction type from enzyme description
  • Encode enzymes
  • Train / validation / test split
"""

import os
import re
from dataclasses import dataclass, field

import numpy as np
from rdkit import Chem, RDLogger
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from .constants import (
    DATA_DIR, PATHWAY_NAMES, REACTION_TYPE_KEYWORDS,
)

RDLogger.DisableLog("rdApp.*")


# ── Data structures ───────────────────────────────────────────────────────────
@dataclass
class Reaction:
    rid:             str
    enzyme_desc:     str
    reactant_smiles: list          # list of individual SMILES
    product_smiles:  list
    pathway_id:      int
    reaction_type:   str = ""
    reactant_canon:  list = field(default_factory=list)
    product_canon:   list = field(default_factory=list)
    main_reactant:   str = ""      # primary substrate (non-cofactor)
    main_product:    str = ""      # primary product (non-cofactor)
    valid:           bool = True


# ── SMILES helpers ────────────────────────────────────────────────────────────
def canonicalize(smi: str) -> str | None:
    """Return canonical SMILES or None if invalid."""
    mol = Chem.MolFromSmiles(smi.strip())
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def validate_smiles(smi: str) -> bool:
    return Chem.MolFromSmiles(smi.strip()) is not None


# ── Reaction type extraction ──────────────────────────────────────────────────
def classify_reaction_type(enzyme_desc: str) -> str:
    """Infer reaction type from the enzyme description string."""
    desc_lower = enzyme_desc.lower()
    for rtype, keywords in REACTION_TYPE_KEYWORDS.items():
        for kw in keywords:
            if kw in desc_lower:
                return rtype
    return "unknown"


# ── Loader ────────────────────────────────────────────────────────────────────
def parse_reaction_line(line: str, pathway_id: int) -> Reaction | None:
    """Parse one line from SMILES/{id}.txt into a Reaction."""
    line = line.strip()
    if not line:
        return None

    parts = line.split(" ", 1)
    if len(parts) < 2:
        return None
    rid = parts[0]
    rest = parts[1]

    # Split enzyme description from reaction SMILES
    if ";" in rest:
        enzyme_desc, reaction = rest.rsplit(";", 1)
    else:
        enzyme_desc = ""
        reaction = rest

    reaction = reaction.strip()
    if ">>" not in reaction:
        return None

    left, right = reaction.split(">>", 1)
    reactants = [s.strip() for s in left.split(".") if s.strip()]
    products  = [s.strip() for s in right.split(".") if s.strip()]

    if not reactants or not products:
        return None

    rxn = Reaction(
        rid=rid,
        enzyme_desc=enzyme_desc.strip(),
        reactant_smiles=reactants,
        product_smiles=products,
        pathway_id=pathway_id,
    )

    # Canonicalize & validate
    rxn.reactant_canon = []
    rxn.product_canon  = []
    for smi in reactants:
        c = canonicalize(smi)
        if c is None:
            rxn.valid = False
        else:
            rxn.reactant_canon.append(c)
    for smi in products:
        c = canonicalize(smi)
        if c is None:
            rxn.valid = False
        else:
            rxn.product_canon.append(c)

    # Classify reaction type
    rxn.reaction_type = classify_reaction_type(rxn.enzyme_desc)

    # Identify main (non-cofactor) compounds
    if rxn.valid:
        from .validation import get_main_compounds
        mr = get_main_compounds(rxn.reactant_canon)
        mp = get_main_compounds(rxn.product_canon)
        rxn.main_reactant = mr[0] if mr else (rxn.reactant_canon[0] if rxn.reactant_canon else "")
        rxn.main_product  = mp[0] if mp else (rxn.product_canon[0] if rxn.product_canon else "")

    return rxn


def load_all_reactions(data_dir: str = DATA_DIR) -> list[Reaction]:
    """Load reactions from all pathway files, validate, and return."""
    all_rxns: list[Reaction] = []
    for pid in sorted(PATHWAY_NAMES.keys()):
        fpath = os.path.join(data_dir, f"{pid}.txt")
        if not os.path.exists(fpath):
            print(f"  [!] Missing: {fpath}")
            continue
        count = 0
        with open(fpath, encoding="utf-8") as fh:
            for line in fh:
                rxn = parse_reaction_line(line, pid)
                if rxn is not None:
                    all_rxns.append(rxn)
                    count += 1
        valid = sum(1 for r in all_rxns[-count:] if r.valid)
        print(f"  Pathway {pid} ({PATHWAY_NAMES[pid]}): "
              f"{count} loaded, {valid} valid")
    return all_rxns


def build_compound_library(reactions: list[Reaction]) -> dict[str, int]:
    """
    Build a canonical-SMILES → integer-ID mapping for all unique compounds.
    """
    compounds: dict[str, int] = {}
    for rxn in reactions:
        if not rxn.valid:
            continue
        for smi in rxn.reactant_canon + rxn.product_canon:
            if smi not in compounds:
                compounds[smi] = len(compounds)
    return compounds


def build_reaction_type_encoder(reactions: list[Reaction]) -> LabelEncoder:
    """Fit a LabelEncoder on all reaction types."""
    types = sorted({r.reaction_type for r in reactions if r.valid})
    enc = LabelEncoder()
    enc.fit(types)
    return enc


def build_enzyme_encoder(reactions: list[Reaction]) -> LabelEncoder:
    """
    Simplified enzyme encoding: hash the enzyme description string.
    For a small dataset label encoding works fine.
    """
    descs = sorted({r.enzyme_desc for r in reactions if r.valid})
    enc = LabelEncoder()
    enc.fit(descs)
    return enc


def split_dataset(
    reactions: list[Reaction],
    test_size: float = 0.15,
    val_size:  float = 0.15,
    seed:      int   = 42,
) -> tuple[list[Reaction], list[Reaction], list[Reaction]]:
    """Stratified train / val / test split by reaction type."""
    valid = [r for r in reactions if r.valid]
    labels = [r.reaction_type for r in valid]

    train_val, test, _, _ = train_test_split(
        valid, labels, test_size=test_size,
        stratify=labels, random_state=seed,
    )
    labels_tv = [r.reaction_type for r in train_val]
    rel_val = val_size / (1.0 - test_size)
    train, val, _, _ = train_test_split(
        train_val, labels_tv, test_size=rel_val,
        stratify=labels_tv, random_state=seed,
    )
    return train, val, test


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    rxns = load_all_reactions()
    print(f"\nTotal reactions: {len(rxns)}")
    print(f"Valid: {sum(1 for r in rxns if r.valid)}")

    types = {}
    for r in rxns:
        if r.valid:
            types[r.reaction_type] = types.get(r.reaction_type, 0) + 1
    print("\nReaction types:")
    for t, n in sorted(types.items(), key=lambda x: -x[1]):
        print(f"  {t:25s} {n:4d}")

    train, val, test = split_dataset(rxns)
    print(f"\nSplit: train={len(train)}, val={len(val)}, test={len(test)}")
