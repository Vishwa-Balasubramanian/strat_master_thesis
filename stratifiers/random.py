import numpy as np
from sklearn.model_selection import KFold

from stratifiers.utils import extract_standardized_catch22_features


class RandomKFoldSplitter:
    def __init__(self, n_splits=5, seed=42):
        self.n_splits = n_splits
        self.seed = seed

        self.features_ = None
        self.labels_ = None

    def split(self, X, y=None):
        kfold = KFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.seed,
        )

        folds = list(kfold.split(X))

        features = extract_standardized_catch22_features(X)

        self.features_ = features

        labels = np.empty(len(X), dtype=int)

        for fold, (_, test_idx) in enumerate(folds):
            labels[test_idx] = fold

        self.labels_ = labels

        print("Random K-Fold split")
        print("Input shape:", X.shape)
        print("Random fold sizes:", np.bincount(labels))
        print("Split-quality feature shape:", features.shape)

        return folds

    def get_features(self):
        return self.features_

    def get_labels(self):
        return self.labels_
