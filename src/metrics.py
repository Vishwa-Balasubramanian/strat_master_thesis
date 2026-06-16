import numpy as np
from sklearn.metrics.pairwise import rbf_kernel


def mae(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def smape(y_true, y_pred, eps=1e-8):
    denominator = np.abs(y_true) + np.abs(y_pred) + eps
    return float(np.mean(2.0 * np.abs(y_pred - y_true) / denominator) * 100.0)


def calculate_forecast_metrics(y_true, y_pred):
    return {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "smape": smape(y_true, y_pred),
    }


def mmd_rbf(X, Y, gamma=None):
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)

    if gamma is None:
        gamma = 1.0 / X.shape[1]

    kxx = rbf_kernel(X, X, gamma=gamma).mean()
    kyy = rbf_kernel(Y, Y, gamma=gamma).mean()
    kxy = rbf_kernel(X, Y, gamma=gamma).mean()

    return float(kxx + kyy - 2.0 * kxy)


def calculate_split_metrics(features, folds):
    rows = []

    features = np.asarray(features, dtype=np.float32)

    global_mean = features.mean(axis=0)
    global_std = features.std(axis=0)
    global_std = np.where(global_std < 1e-8, 1.0, global_std)

    for fold, (_, test_idx) in enumerate(folds):
        fold_features = features[test_idx]

        mean_feature_zdiff = np.mean(
            np.abs((fold_features.mean(axis=0) - global_mean) / global_std)
        )

        rows.append(
            {
                "fold": int(fold),
                "n_series": len(test_idx),
                "mean_feature_zdiff": float(mean_feature_zdiff),
                "mmd_to_full": mmd_rbf(fold_features, features),
            }
        )

    return rows
