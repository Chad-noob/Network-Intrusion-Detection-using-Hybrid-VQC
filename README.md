# Hybrid Quantum Machine Learning for Network Intrusion Detection

## Overview
This project builds a hybrid intrusion detection pipeline that compares a **classical model** (Random Forest) with a **quantum model** (Variational Quantum Classifier, VQC) using the NSL-KDD dataset.

The system:
- Loads and preprocesses NSL-KDD CSV data
- Converts labels to binary targets (`normal=0`, `attack=1`)
- Trains and evaluates both classical and quantum models
- Compares metrics and training time
- Saves a final comparison report as CSV

## Project Structure
```text
.
├── data/
├── src/
│   ├── preprocess.py
│   ├── classical_model.py
│   ├── quantum_model.py
│   └── main.py
├── requirements.txt
└── README.md
```

## Architecture
1. **Data Preprocessing (`src/preprocess.py`)**
   - Handles missing values
   - Encodes categorical features using `LabelEncoder`
   - Standardizes features with `StandardScaler`
   - Reduces dimensionality with PCA (default 4 components, matches qubits)
   - Stratified train/test split

2. **Classical Model (`src/classical_model.py`)**
   - `RandomForestClassifier` with class imbalance handling
   - Metrics: Accuracy, Precision, Recall, F1, ROC-AUC
   - Classification report

3. **Quantum Model (`src/quantum_model.py`)**
   - Qiskit VQC with:
     - `ZZFeatureMap`
     - `RealAmplitudes` ansatz
     - `COBYLA` optimizer
     - `Sampler` backend (with compatibility fallback)
   - Prints quantum circuit details
   - Handles missing `predict_proba` gracefully

4. **Pipeline Orchestrator (`src/main.py`)**
   - Runs preprocessing -> classical -> quantum
   - Compares results in a table
   - Exports comparison CSV

## Algorithms Used
- **Classical:** Random Forest
- **Quantum:** Variational Quantum Classifier (VQC)
- **Preprocessing:** Label Encoding, Standardization, PCA

## Environment Setup (Windows Friendly)

### 1. Create and activate virtual environment
```powershell
cd "e:\NETWORK INTRUSION HYPBIRD VQC"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 2. Upgrade packaging tools
```powershell
python -m pip install --upgrade pip setuptools wheel
```

### 3. Install required packages
```powershell
pip install -r requirements.txt
```

Direct install command (equivalent):
```powershell
pip install qiskit qiskit-machine-learning qiskit-algorithms scikit-learn pandas numpy matplotlib
```

### 4. Common installation issues and fixes (Windows)
- If you see compiler/build errors, upgrade pip/setuptools/wheel first.
- Use Python 3.10-3.12 for best compatibility with the latest Qiskit stack.
- If dependency resolution fails, reinstall in a clean venv and run:
  ```powershell
  pip install --upgrade pip
  pip cache purge
  pip install -r requirements.txt
  ```
- If `qiskit-machine-learning` reports version conflicts, run:
  ```powershell
  pip install --upgrade qiskit qiskit-machine-learning qiskit-algorithms
  ```

## Dataset
- Place NSL-KDD CSV file under `data/` (example: `data/NSL_KDD.csv`).
- The preprocessing supports files with or without explicit NSL-KDD headers.
- Labels are converted to binary:
  - `normal` -> `0`
  - any attack label -> `1`

## How To Run
From project root:
```powershell
python src/main.py --data data/NSL_KDD.csv --pca-components 4 --quantum-maxiter 100 --output results/model_comparison.csv
```

### Optional Arguments
- `--pca-components`: number of PCA features and qubits (default: 4)
- `--test-size`: test split ratio (default: 0.2)
- `--random-state`: seed for reproducibility (default: 42)
- `--quantum-maxiter`: COBYLA iterations (default: 100)
- `--output`: output CSV path

## Sample Output
```text
=== Dataset Statistics ===
Rows: 125973
Original feature count: 41
PCA components / qubits: 4
Class distribution (0=normal, 1=attack): {1: 67343, 0: 58630}
Train shape: (100778, 4), Test shape: (25195, 4)

=== Classical Model: Random Forest ===
Training time (s): 2.4812
Accuracy:  0.9652
Precision: 0.9714
Recall:    0.9610
F1-Score:  0.9661
ROC-AUC:   0.9915

=== Quantum Model: VQC ===
Training time (s): 78.9033
Accuracy:  0.8427
Precision: 0.8571
Recall:    0.8195
F1-Score:  0.8379
ROC-AUC:   unavailable (predict_proba not available or incompatible output)

Quantum Circuit Details:
Qubits:      4
Depth:       12
Gate count:  40
Parameters:  24

=== Model Comparison ===
                         model  accuracy  precision  recall  f1_score  roc_auc  training_time_sec
      RandomForestClassifier    0.9652     0.9714  0.9610    0.9661   0.9915             2.4812
Variational Quantum Classifier  0.8427     0.8571  0.8195    0.8379      NaN            78.9033
```

## Future Improvements
- Add hyperparameter tuning for Random Forest and VQC
- Add quantum kernel methods (QSVC) for comparison
- Integrate class-imbalance sampling (SMOTE/ADASYN)
- Add experiment tracking (MLflow or Weights & Biases)
- Add Docker packaging and CI tests
- Add live visualization dashboard for SOC use-cases
