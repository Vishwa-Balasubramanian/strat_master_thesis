import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from models import get_model
from src.data import inverse_normalize, load_dataset_from_config
from src.metrics import calculate_forecast_metrics, calculate_split_metrics
from stratifiers import get_splitter


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_fold(model, train_loader, device, epochs, lr):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.MSELoss()
    losses = []

    for epoch in range(epochs):
        model.train()
        epoch_losses = []

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            pred = model(batch_x)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())

        epoch_loss = float(np.mean(epoch_losses))
        losses.append(epoch_loss)

        if (epoch + 1) % 10 == 0 or epoch == 0 or epoch == epochs - 1:
            print(f"Epoch {epoch + 1}/{epochs} - loss: {epoch_loss:.6f}")

    return losses


def predict(model, test_loader, device):
    model.eval()
    preds = []
    trues = []

    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            pred = model(batch_x)

            preds.append(pred.cpu().numpy())
            trues.append(batch_y.numpy())

    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)

    return trues, preds


def save_metrics(rows, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "metrics.csv"

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "model",
                "split",
                "fold",
                "mae",
                "rmse",
                "smape",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def save_summary(rows, output_dir):
    summary = {}

    for metric in ["mae", "rmse", "smape"]:
        values = np.array([row[metric] for row in rows], dtype=np.float32)
        summary[f"{metric}_mean"] = float(values.mean())
        summary[f"{metric}_std"] = float(values.std())

    path = output_dir / "summary.json"

    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)


def save_split_metrics(split_rows, output_dir):
    path = output_dir / "split_metrics.csv"

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "fold",
                "n_series",
                "mean_feature_zdiff",
                "mmd_to_full",
            ],
        )
        writer.writeheader()
        writer.writerows(split_rows)

    summary = {}

    for metric in ["mean_feature_zdiff", "mmd_to_full"]:
        values = np.array([row[metric] for row in split_rows], dtype=np.float32)
        summary[f"{metric}_mean"] = float(values.mean())
        summary[f"{metric}_std"] = float(values.std())

    sizes = np.array([row["n_series"] for row in split_rows], dtype=np.float32)
    summary["fold_size_mean"] = float(sizes.mean())
    summary["fold_size_std"] = float(sizes.std())

    summary_path = output_dir / "split_summary.json"

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print("Saved split metrics to:", path)
    print("Saved split summary to:", summary_path)


def get_fold_labels(folds, n_samples):
    labels = np.empty(n_samples, dtype=int)

    for fold, (_, test_idx) in enumerate(folds):
        labels[test_idx] = fold

    return labels


def save_split_umap(features, folds, output_dir, title, seed=42):
    try:
        import matplotlib.pyplot as plt
        import umap
    except ImportError:
        print("Install plotting packages first: pip install matplotlib umap-learn")
        return

    fold_labels = get_fold_labels(folds, len(features))

    reducer = umap.UMAP(
        n_components=2,
        random_state=seed,
    )

    points = reducer.fit_transform(features)

    plt.figure(figsize=(8, 6))

    for fold in sorted(np.unique(fold_labels)):
        idx = fold_labels == fold
        plt.scatter(
            points[idx, 0],
            points[idx, 1],
            s=40,
            alpha=0.8,
            label=f"Fold {fold}",
        )

    plt.title(title)
    plt.xlabel("UMAP 1")
    plt.ylabel("UMAP 2")
    plt.legend()
    plt.tight_layout()

    path = output_dir / "split_umap.png"
    plt.savefig(path, dpi=200)
    plt.close()

    print("Saved split UMAP plot to:", path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config", default="configs/datasets.yaml")
    parser.add_argument(
        "--model", required=True, choices=["lstm", "dlinear", "patchtst", "timesnet"]
    )
    parser.add_argument(
        "--split",
        required=True,
        choices=[
            "random",
            "feature",
            "embedding",
            "distribution",
            "embedding_centroid",
            "feature_centroid",
            "feature_finch",
        ],
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--plot-split", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    X, y, stats, metadata, config = load_dataset_from_config(
        dataset_name=args.dataset,
        config_path=args.config,
        normalize=not args.no_normalize,
    )

    seq_len = X.shape[1]
    pred_len = y.shape[1]
    input_channels = X.shape[2]

    splitter = get_splitter(
        name=args.split,
        n_splits=args.n_splits,
        seed=args.seed,
    )

    folds = splitter.split(X, y)

    output_dir = Path(args.results_dir) / args.dataset / args.model / args.split
    output_dir.mkdir(parents=True, exist_ok=True)

    if hasattr(splitter, "get_features") and splitter.get_features() is not None:
        split_features = splitter.get_features()
        split_rows = calculate_split_metrics(split_features, folds)
        save_split_metrics(split_rows, output_dir)

        if args.plot_split:
            save_split_umap(
                features=split_features,
                folds=folds,
                output_dir=output_dir,
                title=f"{args.dataset} - {args.split} fold distribution",
                seed=args.seed,
            )
    else:
        print("No split features found. Split metrics/UMAP skipped for this splitter.")

    rows = []

    for fold, (train_idx, test_idx) in enumerate(folds):
        print("=" * 80)
        print(f"Fold {fold}")
        print("Train:", len(train_idx), "Test:", len(test_idx))
        print("=" * 80)

        model = get_model(
            name=args.model,
            seq_len=seq_len,
            pred_len=pred_len,
            input_channels=input_channels,
        ).to(device)

        X_train = torch.tensor(X[train_idx], dtype=torch.float32)
        y_train = torch.tensor(y[train_idx], dtype=torch.float32)
        X_test = torch.tensor(X[test_idx], dtype=torch.float32)
        y_test = torch.tensor(y[test_idx], dtype=torch.float32)

        train_loader = DataLoader(
            TensorDataset(X_train, y_train),
            batch_size=args.batch_size,
            shuffle=True,
        )

        test_loader = DataLoader(
            TensorDataset(X_test, y_test),
            batch_size=args.batch_size,
            shuffle=False,
        )

        losses = train_one_fold(
            model=model,
            train_loader=train_loader,
            device=device,
            epochs=args.epochs,
            lr=args.lr,
        )

        y_true_norm, y_pred_norm = predict(
            model=model,
            test_loader=test_loader,
            device=device,
        )

        if stats is not None:
            fold_stats = {
                "mean": stats["mean"][test_idx],
                "std": stats["std"][test_idx],
            }

            y_true = inverse_normalize(y_true_norm, fold_stats)
            y_pred = inverse_normalize(y_pred_norm, fold_stats)
        else:
            y_true = y_true_norm
            y_pred = y_pred_norm

        metrics = calculate_forecast_metrics(y_true, y_pred)

        row = {
            "dataset": args.dataset,
            "model": args.model,
            "split": args.split,
            "fold": fold,
            "mae": metrics["mae"],
            "rmse": metrics["rmse"],
            "smape": metrics["smape"],
        }

        rows.append(row)
        print(row)

    save_metrics(rows, output_dir)
    save_summary(rows, output_dir)

    print("Saved metrics to:", output_dir / "metrics.csv")
    print("Saved summary to:", output_dir / "summary.json")


if __name__ == "__main__":
    main()
