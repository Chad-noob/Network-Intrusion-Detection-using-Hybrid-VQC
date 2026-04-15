"""Quantum model implementation using Qiskit's Variational Quantum Classifier (VQC)."""

from __future__ import annotations

from time import perf_counter
from typing import Dict

import numpy as np
from qiskit.circuit.library import RealAmplitudes, ZZFeatureMap
from qiskit_algorithms.optimizers import COBYLA
from qiskit_machine_learning.algorithms.classifiers import VQC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _build_sampler():
    """Create a sampler primitive compatible with recent Qiskit versions."""
    try:
        from qiskit.primitives import Sampler

        return Sampler()
    except Exception:
        # Fallback for newer primitive naming in some environments.
        from qiskit.primitives import StatevectorSampler

        return StatevectorSampler()


def _safe_roc_auc(y_true: np.ndarray, y_scores: np.ndarray | None) -> float:
    """Compute ROC-AUC if probability-like scores are available."""
    if y_scores is None:
        return float("nan")
    try:
        return float(roc_auc_score(y_true, y_scores))
    except Exception:
        return float("nan")


def train_and_evaluate_quantum(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    maxiter: int = 100,
) -> Dict[str, float]:
    """Train and evaluate a VQC-based intrusion detection model."""
    n_qubits = X_train.shape[1]

    feature_map = ZZFeatureMap(feature_dimension=n_qubits, reps=2, entanglement="linear")
    ansatz = RealAmplitudes(num_qubits=n_qubits, reps=2, entanglement="linear")
    optimizer = COBYLA(maxiter=maxiter)
    sampler = _build_sampler()

    vqc = VQC(
        feature_map=feature_map,
        ansatz=ansatz,
        optimizer=optimizer,
        sampler=sampler,
    )

    start = perf_counter()
    vqc.fit(X_train, y_train)
    training_time = perf_counter() - start

    y_pred = vqc.predict(X_test)

    y_scores = None
    if hasattr(vqc, "predict_proba"):
        try:
            proba = vqc.predict_proba(X_test)
            # For binary class, the positive class score is column 1 when present.
            if proba.ndim == 2 and proba.shape[1] > 1:
                y_scores = proba[:, 1]
            elif proba.ndim == 1:
                y_scores = proba
        except Exception:
            y_scores = None

    circuit = feature_map.compose(ansatz)
    gate_count = int(sum(circuit.count_ops().values()))

    results = {
        "model": "Variational Quantum Classifier",
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": _safe_roc_auc(y_test, y_scores),
        "training_time_sec": training_time,
        "num_qubits": n_qubits,
        "circuit_depth": circuit.depth(),
        "gate_count": gate_count,
        "num_parameters": circuit.num_parameters,
    }

    print("\n=== Quantum Model: VQC ===")
    print(f"Training time (s): {training_time:.4f}")
    print(f"Accuracy:  {results['accuracy']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall:    {results['recall']:.4f}")
    print(f"F1-Score:  {results['f1_score']:.4f}")
    if np.isnan(results["roc_auc"]):
        print("ROC-AUC:   unavailable (predict_proba not available or incompatible output)")
    else:
        print(f"ROC-AUC:   {results['roc_auc']:.4f}")

    print("\nQuantum Circuit Details:")
    print(f"Qubits:      {results['num_qubits']}")
    print(f"Depth:       {results['circuit_depth']}")
    print(f"Gate count:  {results['gate_count']}")
    print(f"Parameters:  {results['num_parameters']}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["normal", "attack"], zero_division=0))

    return results
