"""
Classifier
==========

Falls back to a rule-based label derived from the risk score R when no
trained model is present. Drop in a RandomForest once labelled data
exists:

    PolarVisionClassifier.train_from_csv("samples.csv")
"""

from __future__ import annotations

import os
import numpy as np
from pathlib import Path
from typing import Sequence

from .features import (
    CrackFeatures, RiskWeights, compute_risk, risk_to_grade,
)


# The four risk classes
CLASSES = ["INTACT", "MINOR", "MEDIUM", "HIGH"]


class PolarVisionClassifier:
    """
    Uses ML inference when model_path points at a trained sklearn model,
    otherwise falls back to the rule-based grading of the risk score R.
    """

    def __init__(self, model_path: str | os.PathLike | None = None,
                 weights: RiskWeights | None = None):
        self.weights = weights or RiskWeights()
        self.model = None
        self._feature_keys: list[str] | None = None
        if model_path and Path(model_path).exists():
            self._load_model(model_path)

    # --- Model loading --- #
    def _load_model(self, path: str | os.PathLike) -> None:
        try:
            import joblib
            obj = joblib.load(path)
            # Training saves a dict: {"model": ..., "feature_keys": [...]}
            if isinstance(obj, dict) and "model" in obj:
                self.model = obj["model"]
                self._feature_keys = obj.get("feature_keys")
            else:
                self.model = obj
        except Exception as e:
            print(f"[classifier] failed to load model: {e}")
            self.model = None

    # --- Inference --- #
    def predict(self, feat: CrackFeatures) -> tuple[str, float, np.ndarray | None]:
        """
        Returns:
            label: class label string
            risk_R: risk score in [0, 1]
            probs: per-class probabilities when a model is loaded, else None
        """
        R = compute_risk(feat, self.weights)
        if self.model is None:
            return risk_to_grade(R), R, None

        # ML inference
        vec = self._build_vector(feat)
        probs = None
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(vec.reshape(1, -1))[0]
            label = CLASSES[int(np.argmax(probs))]
        else:
            label = str(self.model.predict(vec.reshape(1, -1))[0])
        return label, R, probs

    def _build_vector(self, feat: CrackFeatures) -> np.ndarray:
        d = feat.as_dict()
        if self._feature_keys:
            return np.array([d[k] for k in self._feature_keys], dtype=np.float32)
        return feat.as_vector()

    # --- Training --- #
    @staticmethod
    def train_from_csv(csv_path: str | os.PathLike,
                       out_path: str | os.PathLike = "model.joblib",
                       n_estimators: int = 200,
                       random_state: int = 42) -> None:
        """
        Train a RandomForest from CSV. Header must hold the 12 features plus label:
            L,W,A_c,theta,C,N_b,N_t,P_mean,P_max,A_s,G_t,H,label

        Once you have labeled samples, run:
            >>> PolarVisionClassifier.train_from_csv("samples.csv")
        """
        import csv
        import joblib
        from sklearn.ensemble import RandomForestClassifier

        feature_keys = ["L", "W", "A_c", "theta", "C", "N_b", "N_t",
                        "P_mean", "P_max", "A_s", "G_t", "H"]
        X, y = [], []
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                X.append([float(row[k]) for k in feature_keys])
                y.append(row["label"].strip().upper())
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)

        clf = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            class_weight="balanced",
        )
        clf.fit(X, y)
        joblib.dump({"model": clf, "feature_keys": feature_keys}, out_path)
        print(f"[classifier] trained on {len(y)} samples -> {out_path}")
