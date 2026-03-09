map00010 Glycolysis  
map00620 Pyruvate  
map00640 Propanoate  
map00650 Butanoate  

# Fermentation Reaction Pathway Prediction

AI model that predicts fermentation reaction pathways using two algorithms:

1. **Random Forest Classifier** — classifies which fermentation pathway a reaction belongs to
2. **Linear Regression Transformer Array** — discovers multi-step reaction pathways (≤5 steps) between any two compounds

## Pathways

| ID | Pathway |
|----|---------|
| 1 | Glycolysis |
| 2 | Pyruvate Metabolism |
| 3 | Propanoate Metabolism |
| 4 | Butanoate Metabolism |

## Requirements

- Python 3.10+
- Required packages:

```
pip install scikit-learn numpy rdkit
```

## Project Structure

```
├── scrap.py           # Maps KEGG reaction IDs → reaction_map files
├── conversion.py      # Converts chemical names → SMILES format
├── colon2csv.py       # Converts SMILES text → structured CSV
├── train.py           # Trains Random Forest pathway classifier
├── predict.py         # Predicts pathway for a single reaction
├── transformer.py     # Linear Regression Transformer (multi-step search)
├── all_reactions.txt  # Raw KEGG reaction database
├── map/               # KEGG pathway → reaction ID mappings
├── reaction_map/      # Resolved reactions per pathway
├── SMILES/            # Reaction data in SMILES format
├── SMILES-csv/        # Structured CSV version of SMILES data
└── transformer_models/# Trained transformer models (gitignored)
```

## How to Run

### Step 1 — Data Pipeline (already done, files included in repo)

These steps only need to be re-run if you want to rebuild the dataset from scratch:

```bash
python scrap.py        # Resolves reaction IDs from map files
python conversion.py   # Converts compound names to SMILES (uses PubChem API)
python colon2csv.py    # Creates structured CSVs from SMILES data
```

### Step 2 — Train the Random Forest Classifier

```bash
python train.py
```

This trains a Random Forest (200 trees, max_depth=20) on reaction fingerprints and classifies reactions into one of the 4 pathways.

### Step 3 — Predict a Reaction's Pathway

```bash
python predict.py
```

Outputs the pathway ID (1–4) for the hardcoded example reaction. Edit `predict.py` to change the input SMILES.

### Step 4 — Train the Transformer Array (Multi-Step Pathway Search)

```bash
python transformer.py
```

This will:
1. Load all reaction data from `SMILES/1.txt` through `SMILES/4.txt`
2. Compute 2048-bit Morgan ECFP4 fingerprints for every compound
3. Cluster reactions per pathway into 4 groups using K-Means
4. Train 16 Ridge Regression transformers (4 per pathway) with cross-validated alpha selection
5. Save the model to `transformer_models/transformers.pkl`
6. Run 3 demo pathway searches

**Expected output:**

```
=================================================================
  Fermentation Pathway Transformer — Training
=================================================================

[1/2] Loading reaction data ...
  Pathway 1 (Glycolysis): 56 reactions loaded
  Pathway 2 (Pyruvate Metabolism): 84 reactions loaded
  Pathway 3 (Propanoate Metabolism): 66 reactions loaded
  Pathway 4 (Butanoate Metabolism): 68 reactions loaded
      142 unique compounds in library

[2/2] Training transformer array ...
  ── Pathway 1: Glycolysis ──────────────────────────
     T0:   11 reactions | R²=0.9994 | α=1.0000
     T1:   27 reactions | R²=0.9812 | α=5.6234
     T2:   10 reactions | R²=1.0000 | α=0.0100
     T3:    8 reactions | R²=1.0000 | α=0.0100
     → Pathway mean R²: 0.9951
  ...
  Overall mean R²: 0.9931
[Training complete]  16 transformers ready.

=================================================================
  Demo — Example Pathway Searches
=================================================================

  Glucose → Fructose-1,6-bisphosphate:  Found YES ✓  (2 steps, similarity 1.0)
  Pyruvate → Acetaldehyde:              Found YES ✓  (1 step,  similarity 1.0)
```

### Step 5 — Search a Custom Pathway

```bash
python transformer.py "REACTANT_SMILES" "PRODUCT_SMILES"
```

Example:

```bash
python transformer.py "CC(=O)C(=O)[O-]" "CC=O"
```

Or use it in Python:

```python
from transformer import search_pathway

result = search_pathway("CC(=O)C(=O)[O-]", "CC=O")
# result = {"found": True, "steps": 1, "pathway": [...], "similarity": 1.0}
```

## Model Details

| Component | Detail |
|-----------|--------|
| Fingerprint | Morgan ECFP4, radius=2, 2048 bits (RDKit) |
| Clustering | K-Means, k=4 per pathway, 30 restarts |
| Regression | RidgeCV, 25 alphas [0.01–10000], 5-fold CV |
| Search | Beam search, width=16, max 5 steps |
| Similarity | Cosine similarity, threshold=0.90 |
| Training R² | 0.9931 (overall mean) |
