import numpy as np
from sklearn.model_selection import StratifiedKFold

from stratifiers.utils import (
    extract_autoencoder_embeddings,
    finch_labels,
    quantile_fallback_labels,
    standardize_and_clean,
)


class EmbeddingStratifiedSplitter:
    def __init__(
        self,
        n_splits=5,
        seed=42,
        latent_dim=32,
        ae_epochs=100,
        ae_batch_size=32,
        ae_lr=0.001,
    ):
        self.n_splits = n_splits
        self.seed = seed
        self.latent_dim = latent_dim
        self.ae_epochs = ae_epochs
        self.ae_batch_size = ae_batch_size
        self.ae_lr = ae_lr

        self.features_ = None
        self.labels_ = None
        self.cluster_method_ = None
        self.selected_level_ = None

    def split(self, X, y=None):
        embeddings = extract_autoencoder_embeddings(
            X=X,
            seed=self.seed,
            latent_dim=self.latent_dim,
            ae_epochs=self.ae_epochs,
            ae_batch_size=self.ae_batch_size,
            ae_lr=self.ae_lr,
            log_prefix="embedding-based split",
        )

        embeddings = standardize_and_clean(embeddings)

        labels, selected_level = finch_labels(
            features=embeddings,
            n_splits=self.n_splits,
            distance="cosine",
            verbose=True,
        )

        self.features_ = embeddings
        self.labels_ = labels
        self.cluster_method_ = "finch"
        self.selected_level_ = selected_level

        counts = np.bincount(labels)

        print("Embedding-based split")
        print("Input shape:", X.shape)
        print("Embedding shape:", embeddings.shape)
        print("Embedding clustering method:", self.cluster_method_)
        print("Selected FINCH level:", self.selected_level_)
        print("Number of FINCH clusters:", len(counts))
        print("FINCH cluster sizes:", counts)

        if counts.min() < self.n_splits:
            print(
                "Warning: at least one FINCH cluster has fewer samples than n_splits. Falling back to quantile labels."
            )

            labels = quantile_fallback_labels(
                features=embeddings,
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
