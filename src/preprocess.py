"""Data preprocessing pipeline for NSL-KDD intrusion detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Official NSL-KDD column names.
NSL_KDD_COLUMNS = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    "label",
    "difficulty_level",
]


@dataclass
class PreprocessOutput:
    """Container for train/test arrays and metadata."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    metadata: Dict[str, object]


def _read_dataset(csv_path: Path) -> pd.DataFrame:
    """Load CSV and attach NSL-KDD headers when the file has no header row."""
    df = pd.read_csv(csv_path)

    # If known header exists, keep as-is.
    if "label" in df.columns:
        return df

    # Try loading without a header for canonical NSL-KDD text/csv files.
    no_header_df = pd.read_csv(csv_path, header=None)
    if no_header_df.shape[1] in (42, 43):
        no_header_df.columns = NSL_KDD_COLUMNS[: no_header_df.shape[1]]
        return no_header_df

    # Fallback to the original parse.
    if df.shape[1] in (42, 43):
        df.columns = NSL_KDD_COLUMNS[: df.shape[1]]

    return df


def _infer_label_column(df: pd.DataFrame, label_column: Optional[str]) -> str:
    """Resolve the label column from user input or known dataset conventions."""
    if label_column is not None:
        if label_column not in df.columns:
            raise ValueError(f"Specified label column '{label_column}' does not exist.")
        return label_column

    if "label" in df.columns:
        return "label"

    # Fallback for unknown CSV schema: assume final column is target.
    return df.columns[-1]


def _binary_label_encode(series: pd.Series) -> np.ndarray:
    """Convert labels to binary: normal=0, attack=1."""
    # Handle numeric labels directly if already binary-like.
    numeric_series = pd.to_numeric(series, errors="coerce")
    if numeric_series.notna().all() and set(np.unique(numeric_series)).issubset({0, 1}):
        return numeric_series.astype(int).to_numpy()

    normalized = series.astype(str).str.strip().str.lower()
    return (normalized != "normal").astype(int).to_numpy()


def load_and_preprocess(
    csv_path: str,
    pca_components: int = 4,
    test_size: float = 0.2,
    random_state: int = 42,
    label_column: Optional[str] = None,
) -> PreprocessOutput:
    """
    Load and preprocess intrusion data.

    Steps:
    1. Load CSV
    2. Handle missing values
    3. Label-encode categorical features
    4. Standardize numeric space
    5. Apply PCA (default: 4 components for quantum models)
    6. Stratified train/test split
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    df = _read_dataset(path)
    label_col = _infer_label_column(df, label_column)

    if "difficulty_level" in df.columns and label_col != "difficulty_level":
        df = df.drop(columns=["difficulty_level"])

    y = _binary_label_encode(df[label_col])
    X = df.drop(columns=[label_col]).copy()

    # Fill missing values per dtype.
    for col in X.columns:
        if is_numeric_dtype(X[col]):
            X[col] = X[col].fillna(X[col].median())
        else:
            mode_values = X[col].mode(dropna=True)
            X[col] = X[col].fillna(mode_values.iloc[0] if not mode_values.empty else "unknown")

    # Encode categorical features with a dedicated label encoder per column.
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns
    encoders: Dict[str, LabelEncoder] = {}
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le

    X_array = X.to_numpy(dtype=np.float64)

    if pca_components <= 0:
        raise ValueError("pca_components must be greater than 0.")
    if pca_components > X_array.shape[1]:
        raise ValueError(
            f"pca_components={pca_components} exceeds feature count={X_array.shape[1]}."
        )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_array)

    pca = PCA(n_components=pca_components, random_state=random_state)
    X_reduced = pca.fit_transform(X_scaled)

    X_train, X_test, y_train, y_test = train_test_split(
        X_reduced,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    class_counts = pd.Series(y).value_counts().to_dict()
    print("\n=== Dataset Statistics ===")
    print(f"Rows: {len(df)}")
    print(f"Original feature count: {X.shape[1]}")
    print(f"PCA components / qubits: {pca_components}")
    print(f"Class distribution (0=normal, 1=attack): {class_counts}")
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    metadata = {
        "raw_rows": len(df),
        "original_features": X.shape[1],
        "pca_components": pca_components,
        "class_distribution": class_counts,
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "encoded_categorical_columns": list(categorical_cols),
        "scaler": scaler,
        "pca": pca,
        "label_encoders": encoders,
    }

    return PreprocessOutput(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        metadata=metadata,
    )
