"""Data loading, preprocessing and evaluation utilities for idse-HE."""
from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    auc,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)

try:
    import pywt
except ImportError:
    pywt = None


def row_normalize(a_matrix: np.ndarray) -> np.ndarray:
    a = np.asarray(a_matrix, dtype=np.float32)
    row_sums = a.sum(axis=1, keepdims=True)
    out = a / (row_sums + 1e-12)
    out[~np.isfinite(out)] = 0.0
    return out.astype(np.float32, copy=False)


def _haar_dwt_approx(values: np.ndarray) -> np.ndarray:
    """Return the db1/Haar approximation coefficients.

    PyWavelets' pywt.dwt(values, 'db1')[0] is equivalent to averaging adjacent
    values with the 1/sqrt(2) normalization. The original project uses only
    these approximation coefficients.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.size % 2:
        values = np.pad(values, (0, 1), mode="constant")
    return (values[0::2] + values[1::2]) / math.sqrt(2.0)


def wavelet_encoder(hex_string: str) -> np.ndarray:
    values = np.fromiter((int(ch, 16) for ch in hex_string.strip()), dtype=np.float64)
    if values.size == 0:
        return np.zeros(128, dtype=np.float32)

    if pywt is not None:
        approx, _ = pywt.dwt(values, "db1")
    else:
        approx = _haar_dwt_approx(values)

    total = approx.sum()
    if abs(total) < 1e-12:
        return np.zeros(128, dtype=np.float32)

    result = approx / total
    if result.size != 128:
        # The supplied data is expected to produce exactly 128 coefficients.
        raise ValueError(
            f"Fingerprint '{hex_string[:20]}...' produced {result.size} "
            "wavelet coefficients; expected 128."
        )
    return result.astype(np.float32)


def load_data(data_path: str | Path, num_drugs: int = 1020):
    data_path = Path(data_path)
    fpt_path = data_path / "drugs.fpt"
    mpnn_path = data_path / "drugs_structure_MPNN_ToxCast.npy"

    fpt = np.zeros((num_drugs, 128), dtype=np.float32)
    row_count = 0
    with fpt_path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index >= num_drugs:
                raise ValueError("drugs.fpt contains more rows than D_n.")
            fpt[index] = wavelet_encoder(line)
            row_count += 1

    if row_count != num_drugs:
        raise ValueError(f"Expected {num_drugs} fingerprint rows, found {row_count}.")

    mpnn = np.load(mpnn_path)
    if mpnn.shape != (num_drugs, 617):
        raise ValueError(f"Expected MPNN shape {(num_drugs, 617)}, found {mpnn.shape}.")

    return torch.from_numpy(fpt), torch.from_numpy(row_normalize(mpnn))


def get_links(data_path: str | Path, D_n: int = 1020, S_n: int = 5599) -> np.ndarray:
    matrix = np.loadtxt(Path(data_path) / "drug_se_matrix.txt", dtype=np.float32)
    if matrix.shape != (D_n, S_n):
        raise ValueError(f"Expected association matrix {(D_n, S_n)}, found {matrix.shape}.")
    return matrix.reshape(-1)


def dse_normalize(drug_se: np.ndarray):
    drug_se = np.asarray(drug_se, dtype=np.float32)
    return (
        torch.from_numpy(row_normalize(drug_se)),
        torch.from_numpy(row_normalize(drug_se.T)),
    )


def validation(y_score: np.ndarray, y_true: np.ndarray, full: bool = False):
    y_score = np.asarray(y_score, dtype=np.float64).copy()
    y_true = np.asarray(y_true, dtype=np.int8)

    precision, recall, _ = precision_recall_curve(y_true, y_score)
    pr_auc = auc(recall, precision)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    if not full:
        return roc_auc, pr_auc

    average_precision = average_precision_score(y_true, y_score)
    rank = np.argsort(-y_score)
    ranked_labels = y_true[rank]
    positive_ranks = np.flatnonzero(ranked_labels == 1) + 1
    mr = float(np.sum(1.0 / positive_ranks))

    predicted = (y_score > 0.5).astype(np.int8)
    return (
        roc_auc,
        pr_auc,
        precision_score(y_true, predicted, zero_division=0),
        recall_score(y_true, predicted, zero_division=0),
        matthews_corrcoef(y_true, predicted),
        f1_score(y_true, predicted, zero_division=0),
        average_precision,
        mr,
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
