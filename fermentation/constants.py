"""
Shared constants and pathway definitions.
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
