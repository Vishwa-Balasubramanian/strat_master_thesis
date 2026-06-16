from .distribution_matching import DistributionMatchingSplitter
from .embedding import EmbeddingStratifiedSplitter
from .embedding_centroid import EmbeddingCentroidSplitter
from .feature_centroid import FeatureCentroidSplitter
from .feature_finch import FeatureFinchSplitter
from .random import RandomKFoldSplitter


def get_splitter(name, n_splits=5, seed=42, **kwargs):
    name = name.lower()

    if name == "random":
        return RandomKFoldSplitter(n_splits=n_splits, seed=seed)

    if name == "feature":
        return FeatureStratifiedSplitter(n_splits=n_splits, seed=seed)

    if name == "embedding":
        return EmbeddingStratifiedSplitter(n_splits=n_splits, seed=seed)

    if name == "difficulty":
        return DifficultyAwareSplitter(n_splits=n_splits, seed=seed)

    if name == "feature_difficulty":
        return FeatureDifficultySplitter(n_splits=n_splits, seed=seed)

    if name == "embedding_difficulty":
        return EmbeddingDifficultySplitter(n_splits=n_splits, seed=seed)

    if name == "distribution":
        return DistributionMatchingSplitter(n_splits=n_splits, seed=seed)

    if name == "hybrid_distribution":
        return HybridDistributionMatchingSplitter(n_splits=n_splits, seed=seed)

    if name == "embedding_centroid":
        return EmbeddingCentroidSplitter(n_splits=n_splits, seed=seed)

    if name == "feature_centroid":
        return FeatureCentroidSplitter(n_splits=n_splits, seed=seed)

    if name == "feature_finch":
        return FeatureFinchSplitter(n_splits=n_splits, seed=seed)

    raise ValueError(f"Unknown splitter: {name}")
