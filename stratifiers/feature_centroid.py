import numpy as np

from stratifiers.utils import (
    extract_standardized_catch22_features,
    fold_assignments_to_folds,
    snake_round_robin_assign,
)


class FeatureCentroidSplitter:
    def __init__(self, n_splits=5, seed=42, descending=True):
        self.n_splits = n_splits
        self.seed = seed
        self.descending = descending

        self.features_ = None
        self.labels_ = None
        self.distances_ = None
        self.fold_assignments_ = None

    def split(self, X, y=None):
        features = extract_standardized_catch22_features(X)

        centroid = features.mean(axis=0)
        distances = np.linalg.norm(features - centroid, axis=1)

        fold_assignments = snake_round_robin_assign(
            scores=distances,
            n_splits=self.n_splits,
            descending=self.descending,
        )

        self.features_ = features
        self.labels_ = fold_assignments
        self.distances_ = distances
        self.fold_assignments_ = fold_assignments

        folds = fold_assignments_to_folds(
            fold_assignments=fold_assignments,
            n_splits=self.n_splits,
        )

        print("Feature-centroid split")
        print("Input shape:", X.shape)
        print("Feature shape:", features.shape)
        print("Centroid distance min:", float(distances.min()))
        print("Centroid distance max:", float(distances.max()))
        print("Centroid distance mean:", float(distances.mean()))
        print("Fold sizes:", np.bincount(fold_assignments, minlength=self.n_splits))

        return folds

    def get_features(self):
        return self.features_

    def get_labels(self):
        return self.labels_

    def get_distances(self):
        return self.distances_

    def get_fold_assignments(self):
        return self.fold_assignments_
