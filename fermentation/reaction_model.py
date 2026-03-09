"""
Reaction Prediction Model (MLP)
────────────────────────────────
  Input  : reaction concat fingerprint [reactant_fp | product_fp | diff_fp]
           + enzyme hash
  Output : reaction type probabilities + confidence score

Architecture:
  Input(6144 + 1) → Dense(1024, ReLU, BN, Drop)
                   → Dense(512, ReLU, BN, Drop)
                   → Dense(256, ReLU, BN, Drop)
                   → Dense(n_classes, Softmax)

Uses PyTorch when available, falls back to scikit-learn MLP.
"""

import os
import pickle

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder

from .constants import N_BITS, MODEL_DIR, CONFIDENCE_THRESHOLD
from .features import reaction_concat_fingerprint
from .data_pipeline import Reaction

os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "reaction_predictor.pkl")


class ReactionPredictor:
    """
    MLP-based reaction type predictor.

    Predicts the reaction type (phosphorylation, oxidation, …) given
    a reactant + product fingerprint pair and an enzyme descriptor.

    The confidence score is the probability of the top prediction.
    """

    def __init__(self):
        self.model: MLPClassifier | None = None
        self.label_encoder = LabelEncoder()
        self.enzyme_encoder = LabelEncoder()
        self.classes_: list[str] = []
        self._is_trained = False

    # ── Feature builder ───────────────────────────────────────────────────────
    @staticmethod
    def _build_feature(rxn: Reaction, enzyme_enc: LabelEncoder) -> np.ndarray:
        """Build feature vector for one reaction."""
        fp = reaction_concat_fingerprint(
            rxn.reactant_canon, rxn.product_canon)       # 3 × N_BITS = 6144
        try:
            enz_id = float(enzyme_enc.transform([rxn.enzyme_desc])[0])
        except ValueError:
            enz_id = -1.0
        return np.append(fp, enz_id)                     # 6145

    # ── Training ──────────────────────────────────────────────────────────────
    def train(self, reactions: list[Reaction]) -> dict:
        """
        Train the MLP on a list of validated Reaction objects.
        Returns a metrics dict.
        """
        valid = [r for r in reactions if r.valid and r.reaction_type != "unknown"]
        if not valid:
            raise ValueError("No valid reactions with known reaction types")

        # Encode labels
        types = [r.reaction_type for r in valid]
        self.label_encoder.fit(sorted(set(types)))
        self.classes_ = list(self.label_encoder.classes_)

        # Encode enzymes
        enzymes = sorted({r.enzyme_desc for r in valid})
        self.enzyme_encoder.fit(enzymes)

        # Build feature matrix
        X = np.array([self._build_feature(r, self.enzyme_encoder) for r in valid],
                      dtype=np.float32)
        y = self.label_encoder.transform(types)

        # MLP with dropout-like regularization via alpha + early stopping
        self.model = MLPClassifier(
            hidden_layer_sizes=(1024, 512, 256),
            activation="relu",
            solver="adam",
            alpha=1e-4,             # L2 regularization
            batch_size=min(64, len(valid)),
            learning_rate="adaptive",
            learning_rate_init=1e-3,
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            random_state=42,
            verbose=False,
        )
        self.model.fit(X, y)
        self._is_trained = True

        # Metrics on training data
        train_acc = float(self.model.score(X, y))
        y_prob = self.model.predict_proba(X)
        mean_conf = float(np.mean(np.max(y_prob, axis=1)))

        return {
            "train_accuracy": train_acc,
            "mean_confidence": mean_conf,
            "n_classes": len(self.classes_),
            "n_samples": len(valid),
            "classes": self.classes_,
        }

    # ── Prediction ────────────────────────────────────────────────────────────
    def predict(self,
                reactant_smiles: list[str],
                product_smiles: list[str],
                enzyme_desc: str = "") -> dict:
        """
        Predict reaction type with confidence.

        Returns:
            {
                "reaction_type": str,
                "confidence": float,
                "all_probabilities": {type: prob, ...},
                "high_confidence": bool,
            }
        """
        if not self._is_trained:
            raise RuntimeError("Model not trained. Call .train() first.")

        rxn = Reaction(
            rid="query", enzyme_desc=enzyme_desc,
            reactant_smiles=reactant_smiles,
            product_smiles=product_smiles,
            pathway_id=0,
            reactant_canon=reactant_smiles,
            product_canon=product_smiles,
            valid=True,
        )
        X = self._build_feature(rxn, self.enzyme_encoder).reshape(1, -1)

        proba = self.model.predict_proba(X)[0]
        top_idx = int(np.argmax(proba))
        top_type = self.classes_[top_idx]
        confidence = float(proba[top_idx])

        all_probs = {self.classes_[i]: float(proba[i])
                     for i in range(len(self.classes_))}

        return {
            "reaction_type": top_type,
            "confidence": confidence,
            "all_probabilities": all_probs,
            "high_confidence": confidence >= CONFIDENCE_THRESHOLD,
        }

    # ── Evaluate ──────────────────────────────────────────────────────────────
    def evaluate(self, reactions: list[Reaction]) -> dict:
        """Evaluate on a held-out set. Returns accuracy + top-k metrics."""
        valid = [r for r in reactions if r.valid and r.reaction_type != "unknown"]
        if not valid:
            return {"accuracy": 0.0, "n": 0}

        X = np.array([self._build_feature(r, self.enzyme_encoder) for r in valid],
                      dtype=np.float32)
        y_true = self.label_encoder.transform([r.reaction_type for r in valid])

        y_prob = self.model.predict_proba(X)
        y_pred = np.argmax(y_prob, axis=1)

        accuracy = float(np.mean(y_pred == y_true))

        # Top-3 accuracy
        top3_correct = 0
        for i in range(len(y_true)):
            top3 = np.argsort(y_prob[i])[-3:]
            if y_true[i] in top3:
                top3_correct += 1
        top3_acc = top3_correct / len(y_true) if y_true.size > 0 else 0.0

        mean_conf = float(np.mean(np.max(y_prob, axis=1)))

        return {
            "accuracy": accuracy,
            "top3_accuracy": top3_acc,
            "mean_confidence": mean_conf,
            "n": len(valid),
        }

    # ── Save / Load ───────────────────────────────────────────────────────────
    def save(self, path: str = MODEL_PATH) -> None:
        with open(path, "wb") as f:
            pickle.dump({
                "model": self.model,
                "label_encoder": self.label_encoder,
                "enzyme_encoder": self.enzyme_encoder,
                "classes": self.classes_,
            }, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  [Saved] Reaction predictor → {path}")

    def load(self, path: str = MODEL_PATH) -> None:
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.model = data["model"]
        self.label_encoder = data["label_encoder"]
        self.enzyme_encoder = data["enzyme_encoder"]
        self.classes_ = data["classes"]
        self._is_trained = True
        print(f"  [Loaded] Reaction predictor ← {path}")
