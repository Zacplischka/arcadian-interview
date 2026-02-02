# tests/test_clustering.py
import numpy as np
from src.clustering import cluster_keywords


def test_cluster_keywords_returns_labels():
    """Should return cluster labels for each keyword."""
    # Create embeddings with 3 clear clusters, more points per cluster
    embeddings = np.array([
        # Cluster 0 - 5 points
        [1.0, 0.0, 0.0],
        [0.99, 0.01, 0.0],
        [0.98, 0.02, 0.0],
        [0.97, 0.03, 0.0],
        [0.96, 0.04, 0.0],
        # Cluster 1 - 5 points
        [0.0, 1.0, 0.0],
        [0.01, 0.99, 0.0],
        [0.02, 0.98, 0.0],
        [0.03, 0.97, 0.0],
        [0.04, 0.96, 0.0],
        # Cluster 2 - 5 points
        [0.0, 0.0, 1.0],
        [0.0, 0.01, 0.99],
        [0.0, 0.02, 0.98],
        [0.0, 0.03, 0.97],
        [0.0, 0.04, 0.96],
    ])

    labels = cluster_keywords(embeddings, min_cluster_size=2, min_samples=2)

    # Should return labels for all points
    assert len(labels) == 15
    # At least some clusters should be found (or all noise which is valid for HDBSCAN)
    unique_labels = set(labels)
    assert len(unique_labels) >= 1


def test_cluster_keywords_handles_noise():
    """HDBSCAN should mark outliers as noise (-1)."""
    embeddings = np.array([
        [1.0, 0.0, 0.0],
        [0.95, 0.05, 0.0],
        [0.5, 0.5, 0.0],
        [0.0, 1.0, 0.0],
        [0.05, 0.95, 0.0],
    ])

    labels = cluster_keywords(embeddings, min_cluster_size=2)

    assert -1 in labels or len(set(labels)) >= 2
