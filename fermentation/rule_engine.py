"""
Reaction Rule Engine — Cofactor-Aware
───────────────────────────────────────
  Fundamental redesign: each reaction rule knows which compounds are
  "main metabolites" vs "cofactors / coenzymes".

  The pathway search follows ONLY main-metabolite products.
  Cofactors (ATP, NAD+, CoA, water, H+, CO2, etc.) are tracked but
  never used as pathway intermediates.

  For each rule:
    main_reactants → main_products   (pathway-relevant)
    cofactor_reactants → cofactor_products   (bookkeeping only)

  Indexing is by main_reactant canonical SMILES only.
"""

import os
import pickle
from collections import defaultdict

import numpy as np
from rdkit import Chem, RDLogger

from .constants import MODEL_DIR, PATHWAY_NAMES
from .data_pipeline import Reaction
from .validation import canonical, is_valid_smiles, is_cofactor, get_main_compounds
from .features import smiles_tanimoto

RDLogger.DisableLog("rdApp.*")

RULES_PATH = os.path.join(MODEL_DIR, "reaction_rules.pkl")
os.makedirs(MODEL_DIR, exist_ok=True)


class ReactionRule:
    """A single reaction template extracted from one dataset reaction."""

    __slots__ = (
        "rid", "reaction_type", "pathway_id", "enzyme_desc",
        "reactant_canon", "product_canon",
        "main_reactants", "main_products",
        "cofactor_reactants", "cofactor_products",
    )

    def __init__(
        self,
        rid: str,
        reaction_type: str,
        pathway_id: int,
        enzyme_desc: str,
        reactant_canon: list[str],
        product_canon: list[str],
    ):
        self.rid             = rid
        self.reaction_type   = reaction_type
        self.pathway_id      = pathway_id
        self.enzyme_desc     = enzyme_desc
        self.reactant_canon  = reactant_canon
        self.product_canon   = product_canon

        # Separate main metabolites from cofactors
        self.main_reactants    = get_main_compounds(reactant_canon)
        self.main_products     = get_main_compounds(product_canon)
        self.cofactor_reactants = [s for s in reactant_canon
                                    if s not in self.main_reactants]
        self.cofactor_products  = [s for s in product_canon
                                    if s not in self.main_products]

    def __repr__(self) -> str:
        return (f"Rule({self.rid}, {self.reaction_type}, "
                f"main: {len(self.main_reactants)}→{len(self.main_products)}, "
                f"path={self.pathway_id})")


class ReactionRuleEngine:
    """
    Stores all known reaction rules extracted from the dataset.

    Key difference from v1:
      • Rules are indexed by MAIN REACTANTS only (not cofactors).
      • `get_main_products_for_compound()` returns only pathway-relevant
        products, with structural similarity scoring.
      • Cofactors are never returned as "next compound" for the search.
    """

    def __init__(self):
        self.rules: list[ReactionRule] = []
        self.rules_by_type: dict[str, list[ReactionRule]] = defaultdict(list)
        self.rules_by_pathway: dict[int, list[ReactionRule]] = defaultdict(list)
        # Index by MAIN reactant canonical SMILES only
        self._main_reactant_index: dict[str, list[ReactionRule]] = defaultdict(list)
        # Reverse index by MAIN product
        self._main_product_index: dict[str, list[ReactionRule]] = defaultdict(list)

    def build_from_reactions(self, reactions: list[Reaction]) -> int:
        """
        Extract one rule per valid reaction.
        Returns the number of rules created.
        """
        count = 0
        for rxn in reactions:
            if not rxn.valid:
                continue
            if not rxn.reactant_canon or not rxn.product_canon:
                continue

            rule = ReactionRule(
                rid=rxn.rid,
                reaction_type=rxn.reaction_type,
                pathway_id=rxn.pathway_id,
                enzyme_desc=rxn.enzyme_desc,
                reactant_canon=list(rxn.reactant_canon),
                product_canon=list(rxn.product_canon),
            )
            self.rules.append(rule)
            self.rules_by_type[rule.reaction_type].append(rule)
            self.rules_by_pathway[rule.pathway_id].append(rule)

            # Index by MAIN reactants only
            for smi in rule.main_reactants:
                self._main_reactant_index[smi].append(rule)
            for smi in rule.main_products:
                self._main_product_index[smi].append(rule)

            count += 1
        return count

    # ── Lookup ────────────────────────────────────────────────────────────────

    def get_applicable_rules(self, compound_smiles: str) -> list[ReactionRule]:
        """
        Return all rules where the compound appears as a MAIN reactant.
        (Cofactor appearances are ignored.)
        """
        c = canonical(compound_smiles)
        if c is None:
            return []
        return list(self._main_reactant_index.get(c, []))

    def get_reverse_rules(self, compound_smiles: str) -> list[ReactionRule]:
        """Return rules where the compound appears as a MAIN product."""
        c = canonical(compound_smiles)
        if c is None:
            return []
        return list(self._main_product_index.get(c, []))

    # ── Product extraction (the critical method) ─────────────────────────────

    def get_main_products_for_compound(
        self, compound_smiles: str
    ) -> list[dict]:
        """
        For a compound, find all possible direct transformations,
        returning ONLY main-metabolite products (never cofactors).

        Each result includes a similarity score between the input
        compound and each main product, so the pathway search can
        prioritize structurally-related transformations.

        Returns list of:
          {"product": str, "rule": ReactionRule, "similarity": float}
        """
        results = []
        c = canonical(compound_smiles)
        if c is None:
            return results

        for rule in self.get_applicable_rules(c):
            for product in rule.main_products:
                # Skip if product is same as input
                if product == c:
                    continue
                sim = smiles_tanimoto(c, product)
                results.append({
                    "product": product,
                    "rule": rule,
                    "similarity": sim,
                })
        return results

    # ── Summary / IO ──────────────────────────────────────────────────────────

    def summary(self) -> str:
        lines = [f"ReactionRuleEngine: {len(self.rules)} rules"]
        lines.append(f"  By type:")
        for t, rs in sorted(self.rules_by_type.items(), key=lambda x: -len(x[1])):
            lines.append(f"    {t:25s} {len(rs):4d}")
        lines.append(f"  By pathway:")
        for pid, rs in sorted(self.rules_by_pathway.items()):
            pname = PATHWAY_NAMES.get(pid, f"Pathway {pid}")
            lines.append(f"    {pname:25s} {len(rs):4d}")
        lines.append(f"  Indexed main-reactant compounds: "
                      f"{len(self._main_reactant_index)}")
        lines.append(f"  Indexed main-product compounds:  "
                      f"{len(self._main_product_index)}")
        return "\n".join(lines)

    def save(self, path: str = RULES_PATH) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  [Saved] Rule engine → {path}")

    @staticmethod
    def load(path: str = RULES_PATH) -> "ReactionRuleEngine":
        with open(path, "rb") as f:
            return pickle.load(f)
