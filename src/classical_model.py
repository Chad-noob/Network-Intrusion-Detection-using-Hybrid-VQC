"""Classical baseline model for network intrusion detection."""

from __future__ import annotations

from time import perf_counter
from typing import Dict

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def train_and_evaluate_classical(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    random_state: int = 42,
) -> Dict[str, float]:
    """Train a RandomForestClassifier and report intrusion-detection metrics."""
    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )

    start = perf_counter()
    model.fit(X_train, y_train)
    training_time = perf_counter() - start

    y_pred = model.predict(X_test)
    y_scores = model.predict_proba(X_test)[:, 1]

    results = {
        "model": "RandomForestClassifier",
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_scores),
        "training_time_sec": training_time,
    }

    print("\n=== Classical Model: Random Forest ===")
    print(f"Training time (s): {training_time:.4f}")
    print(f"Accuracy:  {results['accuracy']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall:    {results['recall']:.4f}")
    print(f"F1-Score:  {results['f1_score']:.4f}")
    print(f"ROC-AUC:   {results['roc_auc']:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["normal", "attack"], zero_division=0))

    return results
