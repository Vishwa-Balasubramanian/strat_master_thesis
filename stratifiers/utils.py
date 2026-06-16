import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from models.autoencoder import Autoencoder


def clean_array(values):
    return np.nan_to_num(
        values,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    ).astype(np.float32)


def standardize_and_clean(features):
    features = StandardScaler().fit_transform(features)
    features = clean_array(features)
    return features


def extract_catch22_features_from_X(X):
    features = []

    for i in range(len(X)):
        series = X[i]

        if series.ndim == 2:
            series = series[:, 0]

        series = np.asarray(series, dtype=np.float32)

        try:
            import pycatch22

            result = pycatch22.catch22_all(series)
            feature_values = result["values"]

        except ImportError as exc:
            raise ImportError(
                "pycatch22 is required for catch22 feature extraction. Install it using: pip install pycatch22"
            ) from exc

        features.append(feature_values)

    return np.asarray(features, dtype=np.float32)


def extract_standardized_catch22_features(X):
    features = extract_catch22_features_from_X(X)
    features = standardize_and_clean(features)
    return features


def extract_autoencoder_embeddings(
    X,
    seed=42,
    latent_dim=32,
    ae_epochs=100,
    ae_batch_size=32,
    ae_lr=0.001,
    log_prefix="autoencoder split",
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_tensor = torch.tensor(X, dtype=torch.float32)
    dataset = TensorDataset(X_tensor)

    train_loader = DataLoader(
        dataset,
        batch_size=ae_batch_size,
        shuffle=True,
    )

    model = Autoencoder(
        seq_len=X.shape[1],
        input_channels=X.shape[2],
        latent_dim=latent_dim,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=ae_lr)
    criterion = torch.nn.MSELoss()

    print(f"Training autoencoder for {log_prefix}")
    print("Autoencoder device:", device)
    print("Autoencoder input shape:", X.shape)
    print("Autoencoder input channels:", X.shape[2])

    for epoch in range(ae_epochs):
        model.train()
        losses = []

        for (batch_x,) in train_loader:
            batch_x = batch_x.to(device)

            optimizer.zero_grad()
            recon = model(batch_x)
            loss = criterion(recon, batch_x)
            loss.backward()
            optimizer.step()

            losses.append(loss.item())

        if (epoch + 1) % 20 == 0 or epoch == 0 or epoch == ae_epochs - 1:
            print(f"AE Epoch {epoch + 1}/{ae_epochs} - loss: {np.mean(losses):.6f}")

    model.eval()
    embeddings = []

    encode_loader = DataLoader(
        dataset,
        batch_size=ae_batch_size,
        shuffle=False,
    )

    with torch.no_grad():
        for (batch_x,) in encode_loader:
            batch_x = batch_x.to(device)
            z = model.encode(batch_x)
            embeddings.append(z.cpu().numpy())

    embeddings = np.concatenate(embeddings, axis=0)
    embeddings = clean_array(embeddings)

    print("Raw embedding shape:", embeddings.shape)

    return embeddings


def finch_labels(features, n_splits=5, distance="cosine", verbose=True):
    from finch import FINCH

    c, num_clust, req_c = FINCH(
        features,
        initial_rank=None,
        req_clust=None,
        distance=distance,
        verbose=verbose,
    )

    c = np.asarray(c)

    if c.ndim == 1:
        labels = c.astype(int)
        selected_level = 0

    elif c.ndim == 2:
        valid_levels = []

        for level in range(c.shape[1]):
            labels_level = c[:, level].astype(int)
            _, labels_level = np.unique(labels_level, return_inverse=True)
            counts = np.bincount(labels_level)

            valid_levels.append((level, labels_level, counts))

        chosen = None

        for level, labels_level, counts in valid_levels:
            if len(counts) >= 2 and counts.min() >= n_splits:
                chosen = (level, labels_level, counts)
                break

        if chosen is None:
            level, labels, counts = valid_levels[-1]
            print(
                "Warning: no FINCH level has all cluster sizes >= n_splits. Using the coarsest FINCH level first."
            )
        else:
            level, labels, counts = chosen

        selected_level = level

    else:
        raise ValueError(f"Unexpected FINCH output shape: {c.shape}")

    labels = np.asarray(labels).reshape(-1).astype(int)

    if len(labels) != len(features):
        raise ValueError(
            f"FINCH labels length mismatch. Got {len(labels)}, expected {len(features)}."
        )

    _, labels = np.unique(labels, return_inverse=True)

    return labels, selected_level


def quantile_fallback_labels(features, n_splits):
    values = features[:, 0]
    ranks = np.argsort(np.argsort(values))

    labels = np.floor(ranks / len(values) * n_splits).astype(int)

    labels = np.clip(labels, 0, n_splits - 1)

    return labels.astype(int)


def snake_round_robin_assign(scores, n_splits, descending=True):
    n_samples = len(scores)

    if descending:
        ordered_indices = np.argsort(-scores)
    else:
        ordered_indices = np.argsort(scores)

    fold_assignments = np.empty(n_samples, dtype=int)

    forward_order = list(range(n_splits))
    backward_order = list(range(n_splits - 1, -1, -1))

    position = 0
    use_forward = True

    while position < n_samples:
        fold_order = forward_order if use_forward else backward_order

        for fold in fold_order:
            if position >= n_samples:
                break

            idx = ordered_indices[position]
            fold_assignments[idx] = fold
            position += 1

        use_forward = not use_forward

    return fold_assignments


def fold_assignments_to_folds(fold_assignments, n_splits):
    folds = []
    all_indices = np.arange(len(fold_assignments))

    for fold in range(n_splits):
        test_idx = np.where(fold_assignments == fold)[0]
        train_idx = np.setdiff1d(all_indices, test_idx)
        folds.append((train_idx, test_idx))

    return folds


def compute_target_fold_sizes(n_samples, n_splits):
    base_size = n_samples // n_splits
    remainder = n_samples % n_splits

    sizes = np.full(n_splits, base_size, dtype=int)

    for i in range(remainder):
        sizes[i] += 1

    return sizes
