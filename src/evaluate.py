"""Generate plots and top candidate drug-side-effect pairs after training."""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import expit
from sklearn.metrics import auc, precision_recall_curve, roc_curve


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--fold", type=int, default=1)
    p.add_argument("--top", type=int, default=20)
    args = p.parse_args()

    root = Path(args.root)
    data = root / "data"
    result = root / "result"

    history = np.load(result / "history.npy")
    scores = np.load(result / f"result{args.fold}.npy").reshape(-1)
    mask = np.load(result / f"mask{args.fold}.npy").reshape(-1).astype(bool)
    labels = np.loadtxt(data / "drug_se_matrix.txt", dtype=np.float64).reshape(-1)

    y_true = labels[mask]
    y_score = expit(scores[mask].astype(np.float64))
    fpr, tpr, _ = roc_curve(y_true, y_score)
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    pr_auc = auc(recall, precision)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes[0, 0].plot(history[:, 1], history[:, 2])
    axes[0, 0].set(title="Training loss", xlabel="epoch", ylabel="BCE loss")
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(history[:, 1], history[:, 3], label="train")
    axes[0, 1].plot(history[:, 1], history[:, 5], label="valid")
    axes[0, 1].plot(history[:, 1], history[:, 7], label="test")
    axes[0, 1].set(title="AUC", xlabel="epoch")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(history[:, 1], history[:, 4], label="train")
    axes[1, 0].plot(history[:, 1], history[:, 6], label="valid")
    axes[1, 0].plot(history[:, 1], history[:, 8], label="test")
    axes[1, 0].set(title="AUPR", xlabel="epoch")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(fpr, tpr, label=f"ROC AUC={roc_auc:.4f}")
    axes[1, 1].set(title=f"Test fold {args.fold} ROC", xlabel="FPR", ylabel="TPR")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(result / f"fold{args.fold}_training_and_roc.png", dpi=140)
    plt.close(fig)

    drugs = [line.rstrip("\n").split("\t", 1)[1] for line in open(data / "drugs.txt", encoding="utf-8")]
    side_effects = [line.rstrip("\n").split("\t", 1)[1] for line in open(data / "sideeffects.txt", encoding="utf-8")]

    known = labels.reshape(1020, 5599)
    test_mask = mask.reshape(1020, 5599)
    candidate = np.where((known == 0) & test_mask, expit(scores.reshape(1020, 5599)), -1.0)
    flat_order = np.argsort(candidate.reshape(-1))[::-1][: args.top]

    out = result / f"top_{args.top}_candidates_fold{args.fold}.csv"
    with out.open("w", encoding="utf-8") as f:
        f.write("rank,drug,side_effect,score\n")
        for rank, flat_index in enumerate(flat_order, 1):
            i, j = divmod(int(flat_index), 5599)
            f.write(f'{rank},"{drugs[i].replace(chr(34), chr(34)*2)}","{side_effects[j].replace(chr(34), chr(34)*2)}",{candidate[i,j]:.8f}\n')

    print(f"Test pairs: {len(y_true):,}")
    print(f"Test positives: {int(y_true.sum()):,}")
    print(f"ROC AUC: {roc_auc:.6f}")
    print(f"PR AUC: {pr_auc:.6f}")
    print(f"Plot: {result / f'fold{args.fold}_training_and_roc.png'}")
    print(f"Candidates: {out}")


if __name__ == "__main__":
    main()
