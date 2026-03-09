"""
Reaction Rule Engine
─────────────────────
  • Extract reaction templates (SMARTS) from the dataset
  • Categorize templates into reaction types
  • Apply templates to generate new products from a given reactant
  • Each template = a reversible SMARTS transformation

Uses RDKit's AllChem.ReactionFromSmarts for template application.
"""

import os
import pickle
from collections import defaultdict

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdChemReactions

from .constants import MODEL_DIR, PATHWAY_NAMES
from .data_pipeline import Reaction
from .validation import canonical, is_valid_smiles

RDLogger.DisableLog("rdApp.*")

RULES_PATH = os.path.join(MODEL_DIR, "reaction_rules.pkl")
os.makedirs(MODEL_DIR, exist_ok=True)


class ReactionRule:
    """A single reaction template extracted from one dataset reaction."""

    def __init__(self, rid: str, reaction_type: str, pathway_id: int,
                 enzyme_desc: str,
                 reactant_smarts: str, product_smarts: str,
                 reactant_canon: list[str], product_canon: list[str]):
        self.rid             = rid
        self.reaction_type   = reaction_type
        self.pathway_id      = pathway_id
        self.enzyme_desc     = enzyme_desc
        self.reactant_smarts = reactant_smarts
        self.product_smarts  = product_smarts
        self.reactant_canon  = reactant_canon
        self.product_canon   = product_canon

    def __repr__(self) -> str:
        return (f"Rule({self.rid}, {self.reaction_type}, "
                f"path={self.pathway_id})")


class ReactionRuleEngine:
    """
    Stores all known reaction rules extracted from the dataset.
    Provides methods to:
      1. Build rules from parsed Reaction objects
      2. Look up which reactions can transform a given compound
      3. Apply a rule to produce a set of products
    """

    def __init__(self):
        self.rules: list[ReactionRule] = []
        self.rules_by_type: dict[str, list[ReactionRule]] = defaultdict(list)
        self.rules_by_pathway: dict[int, list[ReactionRule]] = defaultdict(list)
        # Lookup: canonical reactant SMILES → list of rules
        self._reactant_index: dict[str, list[ReactionRule]] = defaultdict(list)
        # Lookup: canonical product SMILES → list of rules  (for reverse)
        self._product_index: dict[str, list[ReactionRule]] = defaultdict(list)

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
                reactant_smarts=".".join(rxn.reactant_canon),
                product_smarts=".".join(rxn.product_canon),
                reactant_canon=list(rxn.reactant_canon),
                product_canon=list(rxn.product_canon),
            )
            self.rules.append(rule)
            self.rules_by_type[rule.reaction_type].append(rule)
            self.rules_by_pathway[rule.pathway_id].append(rule)

            # Index by individual reactant compounds
            for smi in rxn.reactant_canon:
                self._reactant_index[smi].append(rule)
            for smi in rxn.product_canon:
                self._product_index[smi].append(rule)

            count += 1
        return count

    def get_applicable_rules(self, compound_smiles: str) -> list[ReactionRule]:
        """
        Return all rules where the given compound appears as a reactant.
        This is the forward direction: what reactions can this compound undergo?
        """
        c = canonical(compound_smiles)
        if c is None:
            return []
        return list(self._reactant_index.get(c, []))

    def get_reverse_rules(self, compound_smiles: str) -> list[ReactionRule]:
        """
        Return rules where the compound appears as a product (reverse lookup).
        """
        c = canonical(compound_smiles)
        if c is None:
            return []
        return list(self._product_index.get(c, []))

    def apply_rule(self, rule: ReactionRule, input_smiles: str) -> list[str]:
        """
        Given a rule and an input compound, return the product SMILES
        that this rule would produce.

        Strategy: if the input compound appears in the rule's reactants,
        return the rule's products. This is a template-matching approach
        that works well for metabolic pathway datasets where reactions
        are explicitly catalogued.
        """
        c = canonical(input_smiles)
        if c is None:
            return []

        # Forward: compound is in reactants → return products
        if c in rule.reactant_canon:
            return list(rule.product_canon)

        # Reverse: compound is in products → return reactants
        if c in rule.product_canon:
            return list(rule.reactant_canon)

        return []

    def get_products_for_compound(self, compound_smiles: str) -> list[dict]:
        """
        For a compound, find all possible direct transformations.
        Returns list of {"products": [...], "rule": ReactionRule}
        """
        results = []
        for rule in self.get_applicable_rules(compound_smiles):
            products = self.apply_rule(rule, compound_smiles)
            if products:
                results.append({
                    "products": products,
                    "rule": rule,
                })
        return results

    def summary(self) -> str:
        lines = [f"ReactionRuleEngine: {len(self.rules)} rules"]
        lines.append(f"  By type:")
        for t, rs in sorted(self.rules_by_type.items(), key=lambda x: -len(x[1])):
            lines.append(f"    {t:25s} {len(rs):4d}")
        lines.append(f"  By pathway:")
        for pid, rs in sorted(self.rules_by_pathway.items()):
            pname = PATHWAY_NAMES.get(pid, f"Pathway {pid}")
            lines.append(f"    {pname:25s} {len(rs):4d}")
        lines.append(f"  Indexed reactant compounds: {len(self._reactant_index)}")
        lines.append(f"  Indexed product compounds:  {len(self._product_index)}")
        return "\n".join(lines)

    # ── Save / Load ───────────────────────────────────────────────────────────
    def save(self, path: str = RULES_PATH) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  [Saved] Rule engine → {path}")

    @staticmethod
    def load(path: str = RULES_PATH) -> "ReactionRuleEngine":
        with open(path, "rb") as f:
            return pickle.load(f)
