"""Train/evaluate idse-HE.

Usage (GPU recommended):
    python src/train.py --data data --result result --epochs 100 --folds 1

The defaults match the paper's model/training dimensions. For the published
experiment use --epochs 2000 --folds 10, but expect a long GPU run.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import nn, optim

from model import HetAgg
from utils import dse_normalize, get_links, load_data, set_seed, validation


def parse_args():
    p = argparse.ArgumentParser(description="idse-HE drug side-effect prediction")
    p.add_argument("--data", default="data", help="data directory")
    p.add_argument("--result", default="result", help="result directory")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--folds", type=int, default=1, help="number of 10 CV folds to run")
    p.add_argument("--D_n", type=int, default=1020)
    p.add_argument("--S_n", type=int, default=5599)
    p.add_argument("--seed", type=int, default=10)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--weight_decay", type=float, default=5e-3)
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--alpha", type=float, default=0.02)
    p.add_argument("--patience", type=int, default=500)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--pos_weight", type=float, default=40.0)
    return p.parse_args()


def select_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no CUDA-capable PyTorch device is available.")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    args = parse_args()
    if args.folds < 1 or args.folds > 10:
        raise ValueError("--folds must be between 1 and 10.")
    if args.epochs < 1:
        raise ValueError("--epochs must be >= 1.")

    data_dir = Path(args.data)
    result_dir = Path(args.result)
    result_dir.mkdir(parents=True, exist_ok=True)
    device = select_device(args.device)
    set_seed(args.seed)

    print("=" * 78)
    print("idse-HE — Hybrid Embedding Graph Neural Network")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("=" * 78)

    start = time.time()
    fpt_feature, mpnn_feature = load_data(data_dir, args.D_n)
    data_set = get_links(data_dir, args.D_n, args.S_n)
    fpt_feature = fpt_feature.to(device)
    mpnn_feature = mpnn_feature.to(device)

    print(f"Drugs                 : {args.D_n}")
    print(f"Side effects          : {args.S_n}")
    print(f"Pairs                 : {data_set.size:,}")
    print(f"Known associations    : {int(data_set.sum()):,} ({100 * data_set.mean():.3f}%)")
    print(f"Fingerprint features  : {tuple(fpt_feature.shape)}")
    print(f"MPNN features         : {tuple(mpnn_feature.shape)}")
    print(f"Data load time        : {time.time() - start:.1f}s")

    # Stratification over 5.7M binary labels is memory-heavy but reproducible.
    indices = np.arange(data_set.size)
    kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=args.seed)
    history = []
    summary = []

    pos_weight = torch.tensor(args.pos_weight, dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    for fold, (train_index_full, test_index) in enumerate(kf.split(indices, data_set), start=1):
        if fold > args.folds:
            break

        train_index, valid_index = train_test_split(
            train_index_full,
            test_size=0.05,
            random_state=args.seed + fold,
            stratify=data_set[train_index_full],
        )

        print("\n" + "=" * 78)
        print(
            f"FOLD {fold}/10 | train={len(train_index):,} "
            f"(pos={int(data_set[train_index].sum()):,}) | "
            f"valid={len(valid_index):,} (pos={int(data_set[valid_index].sum()):,}) | "
            f"test={len(test_index):,} (pos={int(data_set[test_index].sum()):,})"
        )
        print("=" * 78)

        train_matrix = np.zeros_like(data_set, dtype=np.float32)
        train_matrix[train_index] = data_set[train_index]
        train_matrix = train_matrix.reshape(args.D_n, args.S_n)
        drug_se_train, se_drug_train = dse_normalize(train_matrix)
        drug_se_train = drug_se_train.to(device)
        se_drug_train = se_drug_train.to(device)

        model = HetAgg(
            hidden=args.hidden,
            D_n=args.D_n,
            S_n=args.S_n,
            dropout=args.dropout,
            alpha=args.alpha,
            mpnn_feature=mpnn_feature,
            fpt_feature=fpt_feature,
            drug_se_train=drug_se_train,
            se_drug_train=se_drug_train,
        ).to(device)
        model.init_weights()

        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        train_idx_t = torch.as_tensor(train_index, dtype=torch.long, device=device)
        valid_idx_t = torch.as_tensor(valid_index, dtype=torch.long, device=device)
        test_idx_t = torch.as_tensor(test_index, dtype=torch.long, device=device)
        train_target = torch.as_tensor(data_set[train_index], dtype=torch.float32, device=device)

        best_pr = -np.inf
        best_epoch = 0
        bad_counter = 0
        final_outputs = None
        fold_start = time.time()

        for epoch in range(args.epochs):
            epoch_start = time.time()
            model.train()
            optimizer.zero_grad(set_to_none=True)

            outputs = model()
            flat_outputs = outputs.reshape(-1)
            train_scores = flat_outputs[train_idx_t]
            loss = loss_fn(train_scores, train_target)
            loss.backward()
            optimizer.step()

            model.eval()
            with torch.no_grad():
                valid_scores = torch.sigmoid(flat_outputs[valid_idx_t]).cpu().numpy()
                test_scores = torch.sigmoid(flat_outputs[test_idx_t]).cpu().numpy()
                train_probs = torch.sigmoid(train_scores.detach()).cpu().numpy()

            train_auc, train_aupr = validation(train_probs, data_set[train_index])
            valid_auc, valid_aupr = validation(valid_scores, data_set[valid_index])
            test_auc, test_aupr = validation(test_scores, data_set[test_index])

            if valid_aupr > best_pr:
                best_pr = valid_aupr
                best_epoch = epoch + 1
                bad_counter = 0
                final_outputs = outputs.detach().clone()
            else:
                bad_counter += 1

            row = [
                fold, epoch + 1, float(loss.item()),
                train_auc, train_aupr, valid_auc, valid_aupr, test_auc, test_aupr,
            ]
            history.append(row)

            print(
                f"fold {fold} | epoch {epoch + 1:04d} | loss {loss.item():.4f} | "
                f"train AUC {train_auc:.4f} AUPR {train_aupr:.4f} | "
                f"valid AUC {valid_auc:.4f} AUPR {valid_aupr:.4f} | "
                f"test AUC {test_auc:.4f} AUPR {test_aupr:.4f} | "
                f"best {best_epoch:04d} | {time.time() - epoch_start:.1f}s",
                flush=True,
            )

            if bad_counter >= args.patience:
                break

        if final_outputs is None:
            raise RuntimeError("No best model output was captured.")

        final_flat = final_outputs.reshape(-1)
        with torch.no_grad():
            final_test_probs = torch.sigmoid(final_flat[test_idx_t]).cpu().numpy()

        metrics = validation(final_test_probs, data_set[test_index], full=True)
        names = ["AUC", "AUPR", "Precision", "Recall", "MCC", "F1", "AP", "MR"]
        print("\nTEST RESULTS")
        for name, value in zip(names, metrics):
            print(f"{name:<12}: {value:.6f}")

        summary.append([fold, *metrics])
        np.save(result_dir / f"result{fold}.npy", final_outputs.cpu().numpy())
        mask = np.zeros(args.D_n * args.S_n, dtype=np.uint8)
        mask[test_index] = 1
        np.save(result_dir / f"mask{fold}.npy", mask.reshape(args.D_n, args.S_n))

        print(f"Fold time: {time.time() - fold_start:.1f}s")

    history_array = np.asarray(history, dtype=np.float64)
    summary_array = np.asarray(summary, dtype=np.float64)
    np.save(result_dir / "history.npy", history_array)
    np.save(result_dir / "summary.npy", summary_array)

    if summary_array.size:
        means = summary_array[:, 1:].mean(axis=0)
        print("\n" + "=" * 78)
        print(f"MEAN OVER {len(summary_array)} FOLD(S)")
        print(
            "AUC {:.4f} | AUPR {:.4f} | Prec {:.4f} | Recall {:.4f} | "
            "MCC {:.4f} | F1 {:.4f} | AP {:.4f} | MR {:.4f}".format(*means)
        )
        print("Results:", result_dir.resolve())


if __name__ == "__main__":
    main()
