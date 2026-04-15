"""Entry point for hybrid classical-quantum intrusion detection."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from classical_model import train_and_evaluate_classical
from preprocess import load_and_preprocess
from quantum_model import train_and_evaluate_quantum


def _to_float(value: object) -> float:
    """Convert metric values to float for consistent CSV output."""
    if value is None:
        return float("nan")
    try:
        return float(value)
    except Exception:
        return float("nan")


def run_pipeline(
    data_path: str,
    pca_components: int,
    test_size: float,
    random_state: int,
    quantum_maxiter: int,
    output_csv: str,
) -> None:
    """Execute preprocessing, training, evaluation, and comparison export."""
    print("\nStarting hybrid intrusion detection pipeline...")

    data = load_and_preprocess(
        csv_path=data_path,
        pca_components=pca_components,
        test_size=test_size,
        random_state=random_state,
    )

    classical_results = train_and_evaluate_classical(
        X_train=data.X_train,
        y_train=data.y_train,
        X_test=data.X_test,
        y_test=data.y_test,
        random_state=random_state,
    )

    quantum_results = train_and_evaluate_quantum(
        X_train=data.X_train,
        y_train=data.y_train,
        X_test=data.X_test,
        y_test=data.y_test,
        maxiter=quantum_maxiter,
    )

    comparison = pd.DataFrame(
        [
            {
                "model": classical_results["model"],
                "accuracy": _to_float(classical_results.get("accuracy")),
                "precision": _to_float(classical_results.get("precision")),
                "recall": _to_float(classical_results.get("recall")),
                "f1_score": _to_float(classical_results.get("f1_score")),
                "roc_auc": _to_float(classical_results.get("roc_auc")),
                "training_time_sec": _to_float(classical_results.get("training_time_sec")),
            },
            {
                "model": quantum_results["model"],
                "accuracy": _to_float(quantum_results.get("accuracy")),
                "precision": _to_float(quantum_results.get("precision")),
                "recall": _to_float(quantum_results.get("recall")),
                "f1_score": _to_float(quantum_results.get("f1_score")),
                "roc_auc": _to_float(quantum_results.get("roc_auc")),
                "training_time_sec": _to_float(quantum_results.get("training_time_sec")),
            },
        ]
    )

    print("\n=== Model Comparison ===")
    print(comparison.to_string(index=False))

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output_path, index=False)

    print(f"\nResults saved to: {output_path}")
    print("Pipeline finished.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Hybrid Quantum Machine Learning for Network Intrusion Detection"
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/NSL_KDD.csv",
        help="Path to NSL-KDD CSV dataset",
    )
    parser.add_argument(
        "--pca-components",
        type=int,
        default=4,
        help="Number of PCA components (also number of qubits for VQC)",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test split ratio",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--quantum-maxiter",
        type=int,
        default=100,
        help="Maximum iterations for COBYLA in VQC",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/model_comparison.csv",
        help="CSV path to save model comparison",
    )

    args = parser.parse_args()

    run_pipeline(
        data_path=args.data,
        pca_components=args.pca_components,
        test_size=args.test_size,
        random_state=args.random_state,
        quantum_maxiter=args.quantum_maxiter,
        output_csv=args.output,
    )
