import numpy as np
from sklearn.model_selection import StratifiedKFold

from stratifiers.utils import (
    extract_standardized_catch22_features,
    finch_labels,
    quantile_fallback_labels,
)


class FeatureFinchSplitter:
    def __init__(self, n_splits=5, seed=42):
        self.n_splits = n_splits
        self.seed = seed

        self.features_ = None
        self.labels_ = None
        self.cluster_method_ = None
        self.selected_level_ = None

    def split(self, X, y=None):
        features = extract_standardized_catch22_features(X)

        labels, selected_level = finch_labels(
            features=features,
            n_splits=self.n_splits,
            distance="cosine",
            verbose=True,
        )

        self.features_ = features
        self.labels_ = labels
        self.cluster_method_ = "finch"
        self.selected_level_ = selected_level

        counts = np.bincount(labels)

        print("Feature-FINCH split")
        print("Input shape:", X.shape)
        print("Feature shape:", features.shape)
        print("Clustering method:", self.cluster_method_)
        print("Selected FINCH level:", self.selected_level_)
        print("Number of FINCH clusters:", len(counts))
        print("FINCH cluster sizes:", counts)

        if counts.min() < self.n_splits:
            print(
                "Warning: at least one FINCH cluster has fewer samples than n_splits. Falling back to quantile labels."
            )

            labels = quantile_fallback_labels(
                features=features,
                n_splits=self.n_splits,
            )

            self.labels_ = labels
            counts = np.bincount(labels)

            print("Fallback labels:", counts)

        skf = StratifiedKFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.seed,
        )

        return list(skf.split(X, labels))

    def get_features(self):
        return self.features_

    def get_labels(self):
        return self.labels_

    def get_cluster_method(self):
        return self.cluster_method_

    def get_selected_level(self):
        return self.selected_level_
