# idse-HE: Hybrid Embedding Graph Neural Network for Drug Side-Effects Prediction

[](https://doi.org/10.1016/j.jbi.2022.104098)
[](https://www.python.org/)
[](https://pytorch.org/)
[](https://creativecommons.org/licenses/by-nc-nd/4.0/)

Self-contained, device-agnostic PyTorch implementation of **idse-HE** from:

> **Liyi Yu, Meiling Cheng, Wangren Qiu, Xuan Xiao, Weizhong Lin.**  
> _idse-HE: Hybrid embedding graph neural network for drug side effects prediction._  
> Journal of Biomedical Informatics, 131 (2022) 104098.  
> DOI: [`10.1016/j.jbi.2022.104098`](https://doi.org/10.1016/j.jbi.2022.104098) · Original repo: [`yuliyi/idse-HE`](https://github.com/yuliyi/idse-HE) · Web server: [`bioinfo.jcu.edu.cn/idse-HE`](http://bioinfo.jcu.edu.cn/idse-HE)

---

## Overview

**idse-HE** formulates drug side-effect discovery as **link prediction on a bipartite graph** $G = (D, S, E)$ between $N_d = 1{,}020$ drugs and $N_s = 5{,}599$ side effects. Instead of relying solely on biological network topology or solely on molecular structure, it fuses both perspectives in three stages:

1. **Feature Processing**
    - **2D Molecular Fingerprint ($C_f \in \mathbb{R}^{128}$):** Drug SMILES strings are converted into 256-digit hexadecimal fingerprints via OpenBabel (`data/drugs.fpt`), transformed via 1-level Haar (`db1`) Discrete Wavelet Transform (DWT), and reduced to 128 normalized approximation coefficients (`utils.wavelet_encoder`).
    - **Molecular Graph Embedding ($C_m \in \mathbb{R}^{617}$):** RDKit molecular graphs (8 atomic attributes + 4 bond attributes) are encoded via an MPNN + Set2Set readout (`data/drugs_structure_MPNN_ToxCast.npy`).
    - **Side-Effect Vectors ($C_s \in \mathbb{R}^{1024}$):** Trainable standardized stochastic parameters initialized from $\mathcal{N}(0, 0.1^2)$.
2. **Two-Layer Heterogeneous Node Embedding (`HetAgg`)**
    - Aggregates normalized neighbor information ($G_t(v)$) across the training-fold bipartite graph (`utils.dse_normalize`) and updates drug and side-effect representations with `BatchNorm1d`, fully connected layers (`Gd/Gd2`, `Gs/Gs2`), `LeakyReLU(0.02)`, and `Dropout(0.1)`.
3. **Generalized Matrix Factorization (Matrix Reconstruction)**
    - Projects final drug and side-effect embeddings to 512 dimensions (`Wd`, `Ws`) and computes $Y' = E_d L_d R_s^T E_s^T$ to predict pairwise relevance scores across all $5{,}710{,}980$ drug–side-effect pairs.

---

## Repository Structure

```text
NN/
├── run_idse_he.py                        # Root CLI entry point (adds src/ to sys.path)
├── requirements.txt                      # Python dependencies (NumPy, SciPy, scikit-learn, Matplotlib, PyWavelets, PyTorch)
├── description.md                        # Detailed package notes, data checks, and fixes
├── IDSE-HE research paper.pdf            # Published paper (JBI 2022)
├── data/
│   ├── drugs.txt                         # 1,020 DrugBank IDs & drug names
│   ├── drugs.smiles                      # 1,020 drug SMILES strings
│   ├── drugs.fpt                         # 1,020 OpenBabel 256-hex molecular fingerprints
│   ├── drugs_structure_MPNN_ToxCast.npy  # Precomputed (1020, 617) MPNN + Set2Set embeddings
│   ├── sideeffects.txt                   # 5,599 UMLS CUI codes & side-effect names
│   ├── drug_se_matrix.txt                # Binary (1020, 5599) association matrix (133,750 positives)
│   ├── side-effect-and-drug_name.tsv     # 133,750 verified drug–side-effect pairs
│   └── case_fold1.npy                    # Fold-1 case study array
├── src/
│   ├── model.py                          # HetAgg two-layer heterogeneous GNN & matrix reconstruction
│   ├── train.py                          # Stratified 10-fold CV, 5% val split, Adam, weighted BCE, early stopping
│   ├── utils.py                          # Row normalization, Haar/db1 DWT encoder, data loaders, metrics, seed
│   └── evaluate.py                       # Generates ROC/training plots and top-K candidate CSV
└── result/
    ├── history.npy                       # Per-epoch training/validation/test metrics
    ├── summary.npy                       # Final per-fold test metrics
    ├── result1.npy / mask1.npy           # Fold-1 prediction logits and test mask
    ├── fold1_training_and_roc.png        # Loss, AUC, AUPR curves, and Fold-1 ROC plot
    └── top_20_candidates_fold1.csv       # Top-20 predicted unrecorded drug–side-effect candidates
```

---

## Dataset Summary

Curated from **DrugBank**, **SIDER**, and **PubChem**:

| Statistic                     |                               Value |
| :---------------------------- | ----------------------------------: |
| Drugs ($N_d$)                 | 1,020 (1,007 with SMILES/MOL files) |
| Side Effects ($N_s$)          |                               5,599 |
| Total Drug–Side-Effect Pairs  |                           5,710,980 |
| Known Positive Associations   |                133,750 (**2.342%**) |
| Drugs inducing 1 side effect  |                                   4 |
| Side effects caused by 1 drug |                               1,682 |

---

## Installation

1. **Create a Python 3.12 virtual environment:**
    ```bash
    python3.12 -m venv .venv
    source .venv/bin/activate        # Linux / macOS
    # .venv\Scripts\activate         # Windows PowerShell
    ```
2. **Install PyTorch** matching your CUDA or CPU environment from [pytorch.org](https://pytorch.org/get-started/locally/).
3. **Install remaining dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
4. **Verify data loading:**
    ```bash
    python -c "import sys; sys.path.insert(0, 'src'); from utils import load_data, get_links; f, m = load_data('data'); y = get_links('data'); print(f.shape, m.shape, y.shape, int(y.sum()))"
    # Expected: torch.Size([1020, 128]) torch.Size([1020, 617]) (5710980,) 133750
    ```

---

## Usage

### 1. Quick Smoke Test (1 Fold, 10 Epochs)

```bash
python run_idse_he.py --epochs 10 --folds 1 --device auto
```

### 2. Practical Single-Fold GPU Run (100 Epochs)

```bash
python run_idse_he.py --epochs 100 --folds 1 --device cuda
```

### 3. Full Published-Style Experiment (10-Fold CV, up to 2,000 Epochs)

```bash
python run_idse_he.py --epochs 2000 --folds 10 --device cuda
```

_Note: Full 10-fold training with early stopping (`patience=500`) takes several hours on a CUDA GPU._

### 4. Evaluate & Export Top Candidate Predictions

```bash
python src/evaluate.py --root . --fold 1 --top 20
```

Outputs `result/fold1_training_and_roc.png` and `result/top_20_candidates_fold1.csv` (ranked unrecorded pairs from the held-out test fold).

---

## Default Hyperparameters

| Hyperparameter             |  Value  | Description                                               |
| :------------------------- | :-----: | :-------------------------------------------------------- |
| `--hidden`                 | `1024`  | Node embedding hidden dimension (`dim`)                   |
| Reconstruction dim (`hid`) |  `512`  | `hidden // 2` latent projection dimension                 |
| `--lr`                     | `0.001` | Adam optimizer learning rate                              |
| `--weight_decay`           | `0.005` | L2 regularization coefficient                             |
| `--dropout`                |  `0.1`  | Dropout probability                                       |
| `--alpha`                  | `0.02`  | LeakyReLU negative slope                                  |
| `--pos_weight`             | `40.0`  | Positive class weight in `BCEWithLogitsLoss`              |
| `--patience`               |  `500`  | Early stopping patience on validation AUPR                |
| `--seed`                   |  `10`   | Reproducibility seed (controls `StratifiedKFold` & split) |

---

## Benchmark Results (Paper 10-Fold CV)

| Model              |    AUPR    |    MRR     |     F1     |    MCC     |
| :----------------- | :--------: | :--------: | :--------: | :--------: |
| MNMF               |   0.5852   |   0.9355   |   0.3872   |   0.4612   |
| MSVD               |   0.6362   |   0.9439   |   0.3513   |   0.4409   |
| GMF                |   0.6531   | **0.9501** |   0.5078   |   0.5337   |
| **idse-HE (Ours)** | **0.6545** |   0.9464   | **0.5574** | **0.5680** |

_Note: Files currently in `result/` (`history.npy`, `top_20_candidates_fold1.csv`) are from a 1-fold, 10-epoch verification run (`Test AUC = 0.6770` at epoch 10) and are not meant to match the 2,000-epoch 10-fold paper benchmark._

---

## Package Improvements Over Original Archive

- **Self-contained codebase:** Includes complete implementations of `src/model.py`, `src/utils.py`, `src/train.py`, and `src/evaluate.py` without requiring runtime GitHub cloning.
- **Device-agnostic execution:** Replaces hard-coded `.cuda()` calls with `--device {auto,cuda,cpu}`.
- **Deterministic CV & splits:** Explicitly passes `random_state` to `StratifiedKFold` and `train_test_split`.
- **Haar DWT fallback:** Uses `PyWavelets` (`db1`) when installed and falls back to an exact NumPy Haar transform otherwise.

---

## Citation

```bibtex
@article{yu2022idsehe,
  title   = {idse-HE: Hybrid embedding graph neural network for drug side effects prediction},
  author  = {Yu, Liyi and Cheng, Meiling and Qiu, Wangren and Xiao, Xuan and Lin, Weizhong},
  journal = {Journal of Biomedical Informatics},
  volume  = {131},
  pages   = {104098},
  year    = {2022},
  doi     = {10.1016/j.jbi.2022.104098}
}
```
