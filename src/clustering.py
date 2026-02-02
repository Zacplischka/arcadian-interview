# src/clustering.py
"""Clustering for keyword embeddings using KMeans."""
import numpy as np
from sklearn.cluster import KMeans
from typing import List


def cluster_keywords(
    embeddings: np.ndarray,
    n_clusters: int = 50,
    random_state: int = 42
) -> List[int]:
    """
    Cluster keywords using KMeans.

    Args:
        embeddings: Numpy array of embedding vectors
        n_clusters: Number of clusters to create
        random_state: Random seed for reproducibility

    Returns:
        List of cluster labels (0 to n_clusters-1)
    """
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=10
    )
    labels = kmeans.fit_predict(embeddings)
    return labels.tolist()


def get_cluster_stats(labels: List[int]) -> dict:
    """Get statistics about clustering results."""
    labels_array = np.array(labels)
    unique_labels = set(labels)
    n_clusters = len(unique_labels)

    cluster_sizes = {}
    for label in unique_labels:
        cluster_sizes[label] = int(np.sum(labels_array == label))

    return {
        'n_clusters': n_clusters,
        'n_total': len(labels),
        'cluster_sizes': cluster_sizes
    }
