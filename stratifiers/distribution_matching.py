import numpy as np

from stratifiers.utils import (
    compute_target_fold_sizes,
    extract_standardized_catch22_features,
    fold_assignments_to_folds,
)


class DistributionMatchingSplitter:
    def __init__(
        self,
        n_splits=5,
        seed=42,
        candidate_pool_size=20,
    ):
        self.n_splits = n_splits
        self.seed = seed
        self.candidate_pool_size = candidate_pool_size

        self.features_ = None
        self.labels_ = None
        self.fold_assignments_ = None

    def split(self, X, y=None):
        features = extract_standardized_catch22_features(X)

        fold_assignments = self._make_distribution_matching_folds(features)

        self.features_ = features
        self.fold_assignments_ = fold_assignments
        self.labels_ = fold_assignments

        folds = fold_assignments_to_folds(
            fold_assignments=fold_assignments,
            n_splits=self.n_splits,
        )

        counts = np.bincount(
            fold_assignments,
            minlength=self.n_splits,
        )

        print("Distribution-matching split")
        print("Input shape:", X.shape)
        print("Feature shape:", features.shape)
        print("Fold sizes:", counts)

        return folds

    def _make_distribution_matching_folds(self, features):
        n_samples = len(features)
        indices = np.arange(n_samples)

        full_mean = features.mean(axis=0)
        full_std = features.std(axis=0)
        full_std = np.where(full_std < 1e-8, 1.0, full_std)

        target_sizes = compute_target_fold_sizes(
            n_samples=n_samples,
            n_splits=self.n_splits,
        )

        fold_assignments = np.full(
            n_samples,
            fill_value=-1,
            dtype=int,
        )

        fold_indices = [[] for _ in range(self.n_splits)]

        distances_to_full_mean = np.linalg.norm(
            (features - full_mean) / full_std,
            axis=1,
        )

        ordered_indices = indices[np.argsort(-distances_to_full_mean)]

        for idx in ordered_indices:
            valid_folds = [
                fold
                for fold in range(self.n_splits)
                if len(fold_indices[fold]) < target_sizes[fold]
            ]

            scores = []

            for fold in valid_folds:
                temporary_indices = fold_indices[fold] + [idx]
                fold_features = features[temporary_indices]

                mean_score = self._mean_distance_to_full(
                    fold_features=fold_features,
                    full_mean=full_mean,
                    full_std=full_std,
                )

                size_score = len(temporary_indices) / target_sizes[fold]

                score = mean_score + 0.05 * size_score

                scores.append((score, fold))

            best_score, best_fold = min(scores, key=lambda item: item[0])

            fold_indices[best_fold].append(idx)
            fold_assignments[idx] = best_fold

        return fold_assignments

    def _mean_distance_to_full(self, fold_features, full_mean, full_std):
        fold_mean = fold_features.mean(axis=0)
        mean_diff = np.abs((fold_mean - full_mean) / full_std)

        return float(np.mean(mean_diff))

    def get_features(self):
        return self.features_

    def get_labels(self):
        return self.labels_

    def get_fold_assignments(self):
        return self.fold_assignments_
