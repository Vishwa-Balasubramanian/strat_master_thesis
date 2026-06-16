import numpy as np

from stratifiers.utils import (
    extract_autoencoder_embeddings,
    fold_assignments_to_folds,
    snake_round_robin_assign,
    standardize_and_clean,
)


class EmbeddingCentroidSplitter:
    def __init__(
        self,
        n_splits=5,
        seed=42,
        latent_dim=32,
        ae_epochs=100,
        ae_batch_size=32,
        ae_lr=0.001,
        descending=True,
    ):
        self.n_splits = n_splits
        self.seed = seed
        self.latent_dim = latent_dim
        self.ae_epochs = ae_epochs
        self.ae_batch_size = ae_batch_size
        self.ae_lr = ae_lr
        self.descending = descending

        self.features_ = None
        self.labels_ = None
        self.distances_ = None
        self.fold_assignments_ = None

    def split(self, X, y=None):
        embeddings = extract_autoencoder_embeddings(
            X=X,
            seed=self.seed,
            latent_dim=self.latent_dim,
            ae_epochs=self.ae_epochs,
            ae_batch_size=self.ae_batch_size,
            ae_lr=self.ae_lr,
            log_prefix="embedding-centroid split",
        )

        embeddings = standardize_and_clean(embeddings)

        centroid = embeddings.mean(axis=0)
        distances = np.linalg.norm(embeddings - centroid, axis=1)

        fold_assignments = snake_round_robin_assign(
            scores=distances,
            n_splits=self.n_splits,
            descending=self.descending,
        )

        self.features_ = embeddings
        self.labels_ = fold_assignments
        self.distances_ = distances
        self.fold_assignments_ = fold_assignments

        folds = fold_assignments_to_folds(
            fold_assignments=fold_assignments,
            n_splits=self.n_splits,
        )

        print("Embedding-centroid split")
        print("Input shape:", X.shape)
        print("Embedding shape:", embeddings.shape)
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
