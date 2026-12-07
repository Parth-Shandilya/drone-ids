# Drone Intrusion Detection System (NSL-KDD Binary Classification)

## Project Overview

This project is an independent replication and benchmark evaluation of deep learning architectures for network intrusion detection—**CNN**, **LSTM**, **CNN-LSTM**, and **ConvLSTM**—evaluated on the **NSL-KDD** dataset for binary classification (`Normal` vs. `Attack`). Motivated by intrusion detection for small drones (comparing against the NSL-KDD benchmarks reported in Alzahrani, 2024), this repository implements an end-to-end pipeline from leakage-free preprocessing to multi-architecture training, evaluation, and visualization.

To provide both a direct literature comparison and a realistic generalization test, all four models are evaluated under two distinct data splits:
1. **Clean 70:30 Replication (`70:30_Replication`)**: Merges `KDDTrain+` and `KDDTest+` (148,517 records) and applies a stratified 70/30 split (`random_state=42`), with feature encoding and scaling fit strictly on the training split to prevent data leakage.
2. **Official NSL-KDD Benchmark (`Official_KDD`)**: Trains on `KDDTrain+` (125,973 records) and evaluates on `KDDTest+` (22,544 records), testing model robustness against unseen attack distributions.

---

## Dataset & Preprocessing (NSL-KDD)

The raw dataset files (`data/KDDTrain+.txt` and `data/KDDTest+.txt`) contain 41 network traffic features, an attack type `label`, and a `difficulty` metadata score (43 columns total, zero missing values).

### Preprocessing Pipeline ([`notebooks/01_nslkdd_preprocessing.ipynb`](notebooks/01_nslkdd_preprocessing.ipynb))
- **Metadata Removal**: Drops the `difficulty` score column, retaining the 41 network features and target `label`.
- **Binary Target Mapping**: Converts `label` to `0` (`normal`) and `1` (any `attack`).
  - `KDDTrain+` balance: **53.46%** Normal / **46.54%** Attack (125,973 samples)
  - `KDDTest+` balance: **43.08%** Normal / **56.92%** Attack (22,544 samples)
- **Encoding & Scaling (`ColumnTransformer`)**:
  - **Categorical features (3)** — `protocol_type`, `service`, `flag`: Transformed via `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
  - **Numerical features (38)**: Scaled to `[0, 1]` using `MinMaxScaler()`.
  - **Leakage Prevention**: Fitted strictly on each training set (`fit_transform`) before transforming the corresponding test set (`transform`).
- **Preprocessed Output (`data/nslkdd_binary.npz`)**:
  - `70:30_Replication`: Train `(103961, 121)`, Test `(44556, 121)` (`float32`)
  - `Official_KDD`: Train `(125973, 122)`, Test `(22544, 122)` (`float32`)

### Input Tensor Reshaping ([`notebooks/02_baseline_and_shapes.ipynb`](notebooks/02_baseline_and_shapes.ipynb))
A 2-layer Dense sanity-check baseline (`Dense(64) -> Dense(32) -> Dense(1)`, 5 epochs) first validates the pipeline with **97.72%** test accuracy on the 70:30 split. Tabular feature vectors are then reshaped per architecture:
- **CNN & CNN-LSTM (3D)**: `(samples, n_features, 1)`
- **LSTM (3D)**: `(samples, 1, n_features)`
- **ConvLSTM2D (5D)**: Zero-padded from `n_features` (121 or 122) to `128` features and reshaped into `(samples, time=1, rows=8, cols=16, channels=1)`

---

## Model Architectures Compared

All four models ([`notebooks/03_train_four_models.ipynb`](notebooks/03_train_four_models.ipynb)) were trained with `Adam(learning_rate=1e-3)`, `binary_crossentropy` loss, `batch_size=256`, `epochs=15`, `validation_split=0.2`, `SEED=42`, and `EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)`.

### Highlighted Model: ConvLSTM (`ConvLSTM2D`)
Unlike standard 1D CNNs or flat LSTMs, **ConvLSTM** folds the 128-dimensional zero-padded feature vector into an `8 × 16` spatial grid (`(1, 8, 16, 1)`) and applies 2D convolutional gating directly inside the recurrent state transitions:
- `ConvLSTM2D(32, kernel_size=(3, 3), activation="relu", padding="same", return_sequences=True)`
- `BatchNormalization()`
- `ConvLSTM2D(16, kernel_size=(3, 3), activation="relu", padding="same", return_sequences=False)`
- `Flatten()` → `Dense(64, activation="relu")` → `Dropout(0.3)` → `Dense(1, activation="sigmoid")`

**Why ConvLSTM stands out:**
- **Highest overall performance on both splits**: Achieves **99.14%** accuracy (**99.11%** F1) on `70:30_Replication` and **79.37%** accuracy (**79.31%** F1) on `Official_KDD`.
- **Strongest attack detection (Recall)**: Reaches **99.20%** recall on `70:30_Replication` and **69.47%** recall on `Official_KDD` (outperforming CNN, LSTM, and CNN-LSTM by ~3.0–10.5 percentage points on unseen KDDTest+ attacks).
- **Lowest validation loss & fast convergence**: Reaches `val_loss = 0.0242` (`70:30_Replication`) and `val_loss = 0.0075` (`Official_KDD`) by epoch 15, while training faster (`82.36s` / `86.64s`) than both `LSTM` and `CNN-LSTM`.

### Baseline Architectures
- **CNN**: `Conv1D(32, k=3)` → `MaxPooling1D(2)` → `Conv1D(64, k=3)` → `MaxPooling1D(2)` → `Flatten()` → `Dense(64)` → `Dropout(0.3)` → `Dense(1, sigmoid)`
- **LSTM**: `LSTM(64, return_sequences=True)` → `Dropout(0.3)` → `LSTM(32)` → `Dense(32)` → `Dense(1, sigmoid)`
- **CNN-LSTM**: `Conv1D(32, k=3)` → `MaxPooling1D(2)` → `Conv1D(64, k=3)` → `MaxPooling1D(2)` → `LSTM(64)` → `Dropout(0.3)` → `Dense(32)` → `Dense(1, sigmoid)`

---

## Evaluation Results

The metrics below are computed directly from [`results/nslkdd_binary_artifacts.json`](results/nslkdd_binary_artifacts.json) (confusion matrices and 15-epoch training histories) and [`results/nslkdd_binary_results.csv`](results/nslkdd_binary_results.csv) (training times and summary metrics).

### Clean 70:30 Replication (`70:30_Replication`, Test Size = 44,556)

| Model | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | Macro-F1 (%) | Best Val Acc (%) | Confusion Matrix `[[TN, FP], [FN, TP]]` | Train Time (s) | Epochs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CNN** | 98.78 | 98.75 | 98.72 | 98.74 | 98.78 | 98.88 | `[[22849, 268], [274, 21165]]` | 61.91 | 15 |
| **LSTM** | 98.37 | 98.85 | 97.75 | 98.30 | 98.37 | 98.41 | `[[22874, 243], [483, 20956]]` | 113.37 | 15 |
| **CNN-LSTM** | 98.19 | 98.44 | 97.79 | 98.12 | 98.19 | 98.24 | `[[22785, 332], [473, 20966]]` | 128.35 | 15 |
| **ConvLSTM** | **99.14** | **99.01** | **99.20** | **99.11** | **99.14** | **99.20** | `[[22905, 212], [172, 21267]]` | 82.36 | 15 |

### Official NSL-KDD Benchmark (`Official_KDD`, Test Size = 22,544)

| Model | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | Macro-F1 (%) | Best Val Acc (%) | Confusion Matrix `[[TN, FP], [FN, TP]]` | Train Time (s) | Epochs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CNN** | 77.90 | 92.58 | 66.50 | 77.40 | 77.89 | 99.51 | `[[9027, 684], [4299, 8534]]` | 69.69 | 15 |
| **LSTM** | 77.03 | **92.67** | 64.78 | 76.25 | 77.01 | 99.38 | `[[9053, 658], [4520, 8313]]` | 133.74 | 15 |
| **CNN-LSTM** | 73.34 | 90.98 | 59.01 | 71.59 | 73.24 | 99.34 | `[[8960, 751], [5260, 7573]]` | 155.66 | 15 |
| **ConvLSTM** | **79.37** | 92.40 | **69.47** | **79.31** | **79.37** | **99.75** | `[[8978, 733], [3918, 8915]]` | 86.64 | 15 |

> **Generated Plots** ([`notebooks/04_evaluation_and_plots.ipynb`](notebooks/04_evaluation_and_plots.ipynb)):
> - [`results/fig1_accuracy_comparison.png`](results/fig1_accuracy_comparison.png) — Accuracy comparison across Alzahrani (2024) reported results, Clean 70:30 Replication, and Official `KDDTest+`
> - [`results/fig2_confusion_matrices.png`](results/fig2_confusion_matrices.png) — 2×4 grid of confusion matrices across both splits and all four models
> - [`results/fig3_training_curves.png`](results/fig3_training_curves.png) — Validation loss and validation accuracy curves over 15 epochs (`70:30_Replication`)

---

## Project Structure

```text
drone-ids/
├── .gitignore
├── README.md
├── Parth_Drone_IDS_Project_Report.pdf
├── Novel_Approach_for_Intrusion_Detection_Attacks_on_Small_Drones_Using_ConvLSTM_Model (1).pdf
├── data/
│   ├── KDDTrain+.txt
│   ├── KDDTest+.txt
│   └── nslkdd_binary.npz
├── notebooks/
│   ├── 01_nslkdd_preprocessing.ipynb
│   ├── 02_baseline_and_shapes.ipynb
│   ├── 03_train_four_models.ipynb
│   └── 04_evaluation_and_plots.ipynb
└── results/
    ├── fig1_accuracy_comparison.png
    ├── fig2_confusion_matrices.png
    ├── fig3_training_curves.png
    ├── nslkdd_binary_artifacts.json
    └── nslkdd_binary_results.csv
```

---

## Setup & Run Instructions

### 1. Environment Setup
The notebooks were developed using **Python 3.12** (`tf_env` kernel) with TensorFlow GPU support. Create a virtual environment and install the required packages:

```bash
python -m venv .venv
# Activate on Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Or on Linux/macOS:
# source .venv/bin/activate

pip install tensorflow numpy pandas scikit-learn matplotlib seaborn jupyter ipykernel
```

### 2. Verify Dataset Files
Ensure `KDDTrain+.txt` and `KDDTest+.txt` are placed inside the `data/` directory. *(Note: `.gitignore` excludes `*.txt`, `*.csv`, `*.h5`, `*.keras`, and `*.pkl` files by default.)*

### 3. Run the Notebooks in Order
Start Jupyter from the repository root and execute the notebooks inside `notebooks/` sequentially (the notebooks resolve `../data/` and `../results/` relative to the `notebooks/` directory):

```bash
jupyter notebook
```

1. [`notebooks/01_nslkdd_preprocessing.ipynb`](notebooks/01_nslkdd_preprocessing.ipynb) — Loads raw NSL-KDD files, performs leakage-free encoding/scaling, and writes `data/nslkdd_binary.npz`.
2. [`notebooks/02_baseline_and_shapes.ipynb`](notebooks/02_baseline_and_shapes.ipynb) — Runs the 5-epoch Dense baseline sanity check and verifies 3D/5D tensor shapes.
3. [`notebooks/03_train_four_models.ipynb`](notebooks/03_train_four_models.ipynb) — Trains `CNN`, `LSTM`, `CNN-LSTM`, and `ConvLSTM` across both splits and writes `results/nslkdd_binary_results.csv` and `results/nslkdd_binary_artifacts.json`.
4. [`notebooks/04_evaluation_and_plots.ipynb`](notebooks/04_evaluation_and_plots.ipynb) — Generates `fig1_accuracy_comparison.png`, `fig2_confusion_matrices.png`, and `fig3_training_curves.png` in `results/`.
