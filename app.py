from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import streamlit as st
from qiskit.circuit.library import RealAmplitudes, ZZFeatureMap
from qiskit_algorithms.optimizers import COBYLA
from qiskit_machine_learning.algorithms.classifiers import VQC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

# Allow importing existing backend modules from src/
ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from classical_model import train_and_evaluate_classical
from preprocess import load_and_preprocess
from quantum_model import train_and_evaluate_quantum


st.set_page_config(
    page_title="Quantum Intrusion Detection System",
    layout="wide",
)


def _build_sampler():
    try:
        from qiskit.primitives import Sampler

        return Sampler()
    except Exception:
        from qiskit.primitives import StatevectorSampler

        return StatevectorSampler()


@st.cache_resource(show_spinner=False)
def _create_sample_dataset(data_path: str, sample_rows: int) -> str:
    """Create a lightweight sampled dataset file to reduce UI CPU usage."""
    if sample_rows <= 0:
        return data_path

    source = Path(data_path)
    sample_dir = ROOT_DIR / "data" / "_ui_samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    sample_path = sample_dir / f"{source.stem}_first_{sample_rows}.csv"

    if sample_path.exists():
        return str(sample_path)

    with source.open("r", encoding="utf-8", errors="ignore") as src, sample_path.open(
        "w", encoding="utf-8"
    ) as dst:
        for idx, line in enumerate(src):
            if idx >= sample_rows:
                break
            dst.write(line)

    return str(sample_path)


@st.cache_resource(show_spinner=False)
def _load_preprocessed(
    data_path: str,
    pca_components: int,
    test_size: float,
    random_state: int,
):
    return load_and_preprocess(
        csv_path=data_path,
        pca_components=pca_components,
        test_size=test_size,
        random_state=random_state,
    )


@st.cache_resource(show_spinner=False)
def load_models_and_artifacts(
    data_path: str,
    pca_components: int,
    test_size: float,
    random_state: int,
    quantum_maxiter: int,
    use_fast_mode: bool,
    sample_rows: int,
) -> Dict[str, Any]:
    effective_path = (
        _create_sample_dataset(data_path, sample_rows) if use_fast_mode else data_path
    )

    data = _load_preprocessed(
        data_path=effective_path,
        pca_components=pca_components,
        test_size=test_size,
        random_state=random_state,
    )

    rf_model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )
    rf_model.fit(data.X_train, data.y_train)

    n_qubits = data.X_train.shape[1]
    feature_map = ZZFeatureMap(feature_dimension=n_qubits, reps=2, entanglement="linear")
    ansatz = RealAmplitudes(num_qubits=n_qubits, reps=2, entanglement="linear")
    optimizer = COBYLA(maxiter=quantum_maxiter)
    sampler = _build_sampler()

    vqc_model = VQC(
        feature_map=feature_map,
        ansatz=ansatz,
        optimizer=optimizer,
        sampler=sampler,
    )
    vqc_model.fit(data.X_train, data.y_train)

    rf_pred = rf_model.predict(data.X_test)
    vqc_pred = vqc_model.predict(data.X_test)

    classical_eval = {
        "accuracy": float(accuracy_score(data.y_test, rf_pred)),
        "precision": float(precision_score(data.y_test, rf_pred, zero_division=0)),
        "recall": float(recall_score(data.y_test, rf_pred, zero_division=0)),
        "f1_score": float(f1_score(data.y_test, rf_pred, zero_division=0)),
    }
    quantum_eval = {
        "accuracy": float(accuracy_score(data.y_test, vqc_pred)),
        "precision": float(precision_score(data.y_test, vqc_pred, zero_division=0)),
        "recall": float(recall_score(data.y_test, vqc_pred, zero_division=0)),
        "f1_score": float(f1_score(data.y_test, vqc_pred, zero_division=0)),
    }

    circuit = feature_map.compose(ansatz)
    quantum_details = {
        "num_qubits": n_qubits,
        "circuit_depth": circuit.depth(),
        "gate_count": int(sum(circuit.count_ops().values())),
        "num_parameters": circuit.num_parameters,
    }

    comparison_df = pd.DataFrame(
        [
            {
                "Model": "Random Forest",
                "Accuracy": float(classical_eval["accuracy"]),
                "Precision": float(classical_eval["precision"]),
                "Recall": float(classical_eval["recall"]),
                "F1 Score": float(classical_eval["f1_score"]),
            },
            {
                "Model": "Quantum VQC",
                "Accuracy": float(quantum_eval["accuracy"]),
                "Precision": float(quantum_eval["precision"]),
                "Recall": float(quantum_eval["recall"]),
                "F1 Score": float(quantum_eval["f1_score"]),
            },
        ]
    )

    return {
        "rf_model": rf_model,
        "vqc_model": vqc_model,
        "comparison_df": comparison_df,
        "classical_eval": classical_eval,
        "quantum_eval": quantum_eval,
        "quantum_details": quantum_details,
        "pca_components": pca_components,
        "effective_data_path": effective_path,
        "rows_train": int(data.X_train.shape[0]),
        "rows_test": int(data.X_test.shape[0]),
    }


def _label_prediction(pred: int) -> str:
    return "Attack Detected" if int(pred) == 1 else "Normal Traffic"


def _safe_pred_label(raw_pred: Any) -> int:
    """Normalize estimator outputs to a single integer class label."""
    arr = np.asarray(raw_pred)
    if arr.size == 0:
        return 0
    return int(arr.reshape(-1)[0])


def _show_home() -> None:
    st.title("Quantum Intrusion Detection System")
    st.subheader("Hybrid Classical + Quantum Security Analytics")

    st.markdown(
        """
This system performs **network intrusion detection** using a hybrid machine learning stack:

- **Classical ML** with Random Forest for strong baseline detection
- **Quantum ML** with Variational Quantum Classifier (VQC) using Qiskit
- Side-by-side model comparison for security performance analysis

Use the sidebar to navigate between prediction, model metrics, and quantum circuit details.
        """
    )

    c1, c2, c3 = st.columns(3)
    c1.info("Classical Intelligence")
    c2.info("Quantum Intelligence")
    c3.info("Intrusion Monitoring")


def _show_predict(artifacts: Dict[str, Any]) -> None:
    st.title("Predict")
    st.caption("Enter reduced numeric features (PCA space) and run both models.")

    pca_components = int(artifacts["pca_components"])

    st.markdown(f"Expected input features: **{pca_components} numeric values**")
    cols = st.columns(min(4, pca_components))

    values = []
    for i in range(pca_components):
        col = cols[i % len(cols)]
        values.append(
            col.number_input(
                f"Feature {i + 1}",
                min_value=-10.0,
                max_value=10.0,
                value=0.0,
                step=0.1,
                format="%.4f",
                key=f"f_{i}",
            )
        )

    if st.button("Analyze", type="primary", use_container_width=True):
        with st.spinner("Running preprocessing and hybrid model inference..."):
            x_input = np.array(values, dtype=np.float64).reshape(1, -1)

            rf_pred = _safe_pred_label(artifacts["rf_model"].predict(x_input))
            vqc_pred = _safe_pred_label(artifacts["vqc_model"].predict(x_input))

        st.subheader("Results")
        a, b = st.columns(2)

        rf_text = _label_prediction(rf_pred)
        vqc_text = _label_prediction(vqc_pred)

        if rf_pred == 1:
            a.error(f"Random Forest: {rf_text}")
        else:
            a.success(f"Random Forest: {rf_text}")

        if vqc_pred == 1:
            b.error(f"Quantum VQC: {vqc_text}")
        else:
            b.success(f"Quantum VQC: {vqc_text}")


def _show_comparison(artifacts: Dict[str, Any]) -> None:
    st.title("Model Comparison")

    df = artifacts["comparison_df"].copy()

    st.subheader("Core Metrics")
    left, right = st.columns(2)

    classical_row = df[df["Model"] == "Random Forest"].iloc[0]
    quantum_row = df[df["Model"] == "Quantum VQC"].iloc[0]

    with left:
        st.markdown("### Random Forest")
        st.metric("Accuracy", f"{classical_row['Accuracy']:.4f}")
        st.metric("Precision", f"{classical_row['Precision']:.4f}")
        st.metric("Recall", f"{classical_row['Recall']:.4f}")
        st.metric("F1 Score", f"{classical_row['F1 Score']:.4f}")

    with right:
        st.markdown("### Quantum VQC")
        st.metric("Accuracy", f"{quantum_row['Accuracy']:.4f}")
        st.metric("Precision", f"{quantum_row['Precision']:.4f}")
        st.metric("Recall", f"{quantum_row['Recall']:.4f}")
        st.metric("F1 Score", f"{quantum_row['F1 Score']:.4f}")

    st.subheader("Comparison Table")
    st.dataframe(df, use_container_width=True)

    st.subheader("Bar Chart")
    chart_df = df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1 Score"]]
    st.bar_chart(chart_df, use_container_width=True)


def _show_quantum_details(artifacts: Dict[str, Any]) -> None:
    st.title("Quantum Details")

    details = artifacts["quantum_details"]
    c1, c2 = st.columns(2)
    c3, c4 = st.columns(2)

    c1.metric("Number of Qubits", str(details["num_qubits"]))
    c2.metric("Circuit Depth", str(details["circuit_depth"]))
    c3.metric("Gate Count", str(details["gate_count"]))
    c4.metric("Parameters", str(details["num_parameters"]))


def _get_cache_key(
    data_path: str,
    pca_components: int,
    quantum_maxiter: int,
    use_fast_mode: bool,
    sample_rows: int,
) -> tuple:
    return (data_path, pca_components, quantum_maxiter, use_fast_mode, sample_rows)


def _load_artifacts_on_demand(
    data_path: str,
    pca_components: int,
    quantum_maxiter: int,
    use_fast_mode: bool,
    sample_rows: int,
) -> Dict[str, Any]:
    with st.spinner("Training models for current settings..."):
        return load_models_and_artifacts(
            data_path=data_path,
            pca_components=pca_components,
            test_size=0.2,
            random_state=42,
            quantum_maxiter=quantum_maxiter,
            use_fast_mode=use_fast_mode,
            sample_rows=sample_rows,
        )


def main() -> None:
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["Home", "Predict", "Model Comparison", "Quantum Details"],
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Settings")

    small_default = ROOT_DIR / "data" / "NSL_KDD_small.csv"
    full_default = ROOT_DIR / "data" / "NSL_KDD.csv"
    default_data = str(small_default if small_default.exists() else full_default)
    data_path = st.sidebar.text_input("Dataset Path", value=default_data)
    pca_components = st.sidebar.slider("PCA Components / Qubits", min_value=2, max_value=8, value=4)
    quantum_maxiter = st.sidebar.slider("Quantum Max Iterations", min_value=1, max_value=100, value=5)
    use_fast_mode = st.sidebar.checkbox("Fast Mode (sample data)", value=True)
    sample_rows = st.sidebar.slider("Sample Rows", min_value=50, max_value=2000, value=200, step=50)

    if not os.path.exists(data_path):
        st.error("Dataset file not found. Please verify the path in the sidebar settings.")
        st.stop()

    key = _get_cache_key(
        data_path=data_path,
        pca_components=pca_components,
        quantum_maxiter=quantum_maxiter,
        use_fast_mode=use_fast_mode,
        sample_rows=sample_rows,
    )

    artifacts = None
    if st.session_state.get("artifacts_key") == key:
        artifacts = st.session_state.get("artifacts")

    if page in ("Predict", "Model Comparison") and artifacts is None:
        st.info("Models are not initialized for current settings.")
        if st.button("Initialize Models", type="primary"):
            try:
                artifacts = _load_artifacts_on_demand(
                    data_path=data_path,
                    pca_components=pca_components,
                    quantum_maxiter=quantum_maxiter,
                    use_fast_mode=use_fast_mode,
                    sample_rows=sample_rows,
                )
                st.session_state["artifacts"] = artifacts
                st.session_state["artifacts_key"] = key
                st.success("Models initialized.")
            except Exception as exc:
                st.error("Failed to initialize models.")
                st.exception(exc)
                st.stop()

    if page == "Home":
        _show_home()
        st.caption(
            "Tip: Keep Fast Mode enabled and Quantum Max Iterations low (1-5) for quick demos."
        )
    elif page == "Predict":
        if artifacts is None:
            st.stop()
        _show_predict(artifacts)
    elif page == "Model Comparison":
        if artifacts is None:
            st.stop()
        _show_comparison(artifacts)
    elif page == "Quantum Details":
        # Circuit structure depends on qubits (PCA components), so details are instant here.
        feature_map = ZZFeatureMap(feature_dimension=pca_components, reps=2, entanglement="linear")
        ansatz = RealAmplitudes(num_qubits=pca_components, reps=2, entanglement="linear")
        circuit = feature_map.compose(ansatz)
        quick_details = {
            "quantum_details": {
                "num_qubits": pca_components,
                "circuit_depth": circuit.depth(),
                "gate_count": int(sum(circuit.count_ops().values())),
                "num_parameters": circuit.num_parameters,
            }
        }
        _show_quantum_details(quick_details)


if __name__ == "__main__":
    main()
