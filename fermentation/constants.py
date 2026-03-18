"""
Shared constants, pathway definitions, and chemical constraints.
"""

PATHWAY_NAMES = {
    1: "Glycolysis",
    2: "Pyruvate Metabolism",
    3: "Propanoate Metabolism",
    4: "Butanoate Metabolism",
}

# Reaction type keywords extracted from enzyme descriptions
REACTION_TYPE_KEYWORDS = {
    "phosphorylation":  ["phosphotransferase", "kinase", "phosphorylase"],
    "dephosphorylation": ["phosphohydrolase", "phosphatase"],
    "oxidation":        ["oxidoreductase", "dehydrogenase", "oxidase"],
    "isomerization":    ["isomerase", "mutase", "epimerase", "racemase"],
    "decarboxylation":  ["decarboxylase", "carboxy-lyase"],
    "hydrolysis":       ["hydrolase", "hydro-lyase"],
    "ligation":         ["ligase", "synthetase", "synthase"],
    "transfer":         ["transferase", "transaminase"],
    "lyase":            ["lyase", "aldolase"],
    "redox":            ["reductase"],
}

N_BITS       = 2048   # Morgan fingerprint length
FP_RADIUS    = 2      # Morgan ECFP4
MAX_STEPS    = 5      # max pathway depth
CONFIDENCE_THRESHOLD = 0.5

DATA_DIR     = "SMILES"
MODEL_DIR    = "models"

# ══════════════════════════════════════════════════════════════════════════════
#  CHEMICAL VALIDATION CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════

# Canonical SMILES of common metabolic cofactors / coenzymes.
# These are "carrier" molecules — they participate in many reactions but
# are NOT the main substrate being transformed along a pathway.
# Identified empirically from the dataset (compounds appearing in 20+ reactions).
COFACTOR_SMILES = {
    # Proton, water, CO2, inorganic phosphate, pyrophosphate
    "[H+]",
    "O",
    "O=C=O",
    "O=P([O-])([O-])[O-]",
    "O=P([O-])([O-])OP(=O)([O-])[O-]",

    # NAD+ / NADH  (both protonation states seen in data)
    "NC(=O)c1ccc[n+](C2OC(COP(=O)([O-])OP(=O)(O)OCC3OC(n4cnc5c(N)ncnc54)C(O)C3O)C(O)C2O)c1",
    "NC(=O)C1=CN(C2OC(COP(=O)(O)OP(=O)(O)OCC3OC(n4cnc5c(N)ncnc54)C(O)C3O)C(O)C2O)C=CC1",

    # NADP+ / NADPH
    "NC(=O)c1ccc[n+](C2OC(COP(=O)([O-])OP(=O)(O)OCC3OC(n4cnc5c(N)ncnc54)C(OP(=O)(O)O)C3O)C(O)C2O)c1",
    "NC(=O)C1=CN(C2OC(COP(=O)(O)OP(=O)(O)OCC3OC(n4cnc5c(N)ncnc54)C(OP(=O)(O)O)C3O)C(O)C2O)C=CC1",

    # ATP, ADP, AMP
    "Nc1ncnc2c1ncn2C1OC(COP(=O)(O)OP(=O)(O)OP(=O)(O)O)C(O)C1O",
    "Nc1ncnc2c1ncn2C1OC(COP(=O)(O)OP(=O)(O)O)C(O)C1O",
    "Nc1ncnc2c1ncn2C1OC(COP(=O)(O)O)C(O)C1O",

    # GTP, GDP
    "Nc1nc2c(ncn2C2OC(COP(=O)(O)OP(=O)(O)OP(=O)(O)O)C(O)C2O)c(=O)[nH]1",
    "Nc1nc2c(ncn2C2OC(COP(=O)(O)OP(=O)(O)O)C(O)C2O)c(=O)[nH]1",

    # ITP, IDP
    "O=c1[nH]cnc2c1ncn2C1OC(COP(=O)(O)OP(=O)(O)OP(=O)(O)O)C(O)C1O",
    "O=c1[nH]cnc2c1ncn2C1OC(COP(=O)(O)OP(=O)(O)O)C(O)C1O",

    # CoASH (free coenzyme A) — only the free form is a cofactor.
    # Acyl-CoAs (acetyl-CoA, propionyl-CoA, etc.) are metabolic intermediates,
    # NOT cofactors — they carry the carbon skeleton along the pathway.
    "CC(C)(COP(=O)(O)OP(=O)(O)OCC1OC(n2cnc3c(N)ncnc32)C(O)C1OP(=O)(O)O)C(O)C(=O)NCCC(=O)NCCS",
}

# Minimum molecular weight for a molecule to be considered a "main" metabolite.
# Anything below this is too small to be a pathway intermediate.
# Set low enough to include acetaldehyde (44 Da) and formaldehyde (30 Da).
MIN_MAIN_MW = 25.0

# Carbon-count change rules per reaction type: (min_delta, max_delta)
# delta = C(product) - C(reactant), for the MAIN substrate only.
# Ranges are calibrated from the actual dataset plus a small buffer.
# Note: CoA-conjugation can add ~21C, so ligation/transfer have wide ranges.
CARBON_DELTA_RULES = {
    "isomerization":     (0, 0),      # exact same formula
    "phosphorylation":   (0, 0),      # add/remove PO4, no C change
    "dephosphorylation": (0, 0),
    "oxidation":         (-2, 2),     # electron / H transfer, may gain/lose small groups
    "reduction":         (-2, 2),
    "redox":             (-2, 2),
    "decarboxylation":   (-3, 1),     # lose 1-2 carbons (CO2), rarely +1 (biotin)
    "hydrolysis":        (-25, 2),    # can cleave large groups (CoA esters → acid + CoA)
    "ligation":          (-2, 25),    # CoA-conjugation can add ~21C
    "transfer":          (-25, 25),   # group transfer, wide range for CoA swaps
    "lyase":             (-25, 2),    # cleavage, wide for CoA
    "unknown":           (-25, 25),   # no constraint
}

# Maximum molecular-weight ratio between consecutive pathway steps.
# Prevents absurd jumps like phosphate (95 Da) → CoA (767 Da).
MAX_MW_RATIO = 10.0

# Minimum Tanimoto similarity for a product to count as "structurally related"
# to the input compound.  Products below this are likely cofactors or byproducts.
MIN_PRODUCT_SIMILARITY = 0.05

# Minimum similarity between a pathway's final compound and the target
# for a best-effort pathway to be reported.
MIN_BEST_EFFORT_SIMILARITY = 0.10
