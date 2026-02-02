# src/preprocess.py
"""Main preprocessing pipeline."""
import os
import logging
import numpy as np
from typing import Dict, Any

from .data_loader import load_and_aggregate_keywords
from .embedding_service import EmbeddingService
from .vector_store import KeywordVectorStore
from .clustering import cluster_keywords, get_cluster_stats
from .cluster_namer import ClusterNamer
from .scoring import score_all_keywords

logger = logging.getLogger(__name__)


def _validate_path(path: str, must_exist: bool = False) -> str:
    """Validate and normalize file path to prevent path traversal attacks."""
    normalized = os.path.normpath(os.path.abspath(path))

    if '..' in path:
        raise ValueError(f"Path traversal not allowed: {path}")

    if must_exist and not os.path.exists(normalized):
        raise FileNotFoundError(f"Path does not exist: {normalized}")

    return normalized


def run_preprocessing(
    csv_path: str,
    chroma_dir: str,
    voyage_api_key: str,
    anthropic_api_key: str,
    n_clusters: int = 50
) -> Dict[str, Any]:
    """
    Run the full preprocessing pipeline.

    Args:
        csv_path: Path to keyword CSV
        chroma_dir: Directory for ChromaDB
        voyage_api_key: Voyage AI API key
        anthropic_api_key: Anthropic API key
        n_clusters: Number of clusters for KMeans

    Returns:
        Dict with pipeline results and stats
    """
    csv_path = _validate_path(csv_path, must_exist=True)
    chroma_dir = _validate_path(chroma_dir)
    if not voyage_api_key or not anthropic_api_key:
        raise ValueError("Both voyage_api_key and anthropic_api_key are required")

    logger.info("Step 1: Loading and aggregating keywords...")
    df = load_and_aggregate_keywords(csv_path)
    keywords = df['keyword'].tolist()
    logger.info(f"  Loaded {len(keywords)} unique keywords")

    logger.info("Step 2: Generating embeddings...")
    embed_service = EmbeddingService(api_key=voyage_api_key)
    embeddings = embed_service.get_embeddings(keywords)
    logger.info(f"  Generated {len(embeddings)} embeddings")

    logger.info("Step 3: Storing in ChromaDB...")
    metadata_list = df.to_dict('records')
    for m in metadata_list:
        m.pop('keyword', None)
        if 'page_urls' in m:
            m['page_urls'] = str(m['page_urls'])

    store = KeywordVectorStore(persist_dir=chroma_dir)
    store.add_keywords(keywords, embeddings, metadata_list)
    logger.info(f"  Stored in ChromaDB at {chroma_dir}")

    logger.info("Step 4: Clustering keywords with KMeans...")
    embeddings_array = np.array(embeddings)
    labels = cluster_keywords(embeddings_array, n_clusters=n_clusters)
    cluster_stats = get_cluster_stats(labels)
    logger.info(f"  Created {cluster_stats['n_clusters']} clusters")

    logger.info("Step 5: Naming clusters...")
    cluster_keywords_map = {}
    for kw, label in zip(keywords, labels):
        if label not in cluster_keywords_map:
            cluster_keywords_map[label] = []
        cluster_keywords_map[label].append(kw)

    namer = ClusterNamer(api_key=anthropic_api_key)
    cluster_names = namer.name_all_clusters(cluster_keywords_map)
    logger.info(f"  Named {len(cluster_names)} clusters")

    logger.info("Step 6: Updating ChromaDB with clusters and scores...")
    keyword_metrics = df.set_index('keyword').to_dict('index')

    all_scores = score_all_keywords([
        {
            'keyword': kw,
            'total_impressions': keyword_metrics[kw]['total_impressions'],
            'avg_position': keyword_metrics[kw].get('avg_position', 100),
            'avg_ctr': keyword_metrics[kw]['avg_ctr']
        }
        for kw in keywords
    ])
    scores_by_keyword = {item['keyword']: item['opportunity_score'] for item in all_scores}

    metadata_updates = []
    for kw, label in zip(keywords, labels):
        cluster_info = cluster_names.get(label, {'name': 'Unknown', 'description': ''})
        metadata_updates.append({
            'cluster_id': int(label),
            'cluster_name': cluster_info['name'],
            'cluster_description': cluster_info['description'],
            'opportunity_score': float(scores_by_keyword[kw])
        })

    store.batch_update_metadata(keywords, metadata_updates)

    logger.info("Preprocessing complete!")

    return {
        'n_keywords': len(keywords),
        'n_clusters': cluster_stats['n_clusters'],
        'cluster_stats': cluster_stats,
        'cluster_names': cluster_names,
        'chroma_dir': chroma_dir
    }


if __name__ == '__main__':
    import sys
    from dotenv import load_dotenv

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    load_dotenv()

    voyage_key = os.getenv('VOYAGE_API_KEY')
    anthropic_key = os.getenv('ANTHROPIC_API_KEY')

    if not voyage_key or not anthropic_key:
        logger.error("Missing required API keys. Set VOYAGE_API_KEY and ANTHROPIC_API_KEY in .env")
        sys.exit(1)

    result = run_preprocessing(
        csv_path='data/arckeywords.csv',
        chroma_dir='.chromadb',
        voyage_api_key=voyage_key,
        anthropic_api_key=anthropic_key
    )

    print("\n--- Results ---")
    print(f"Keywords: {result['n_keywords']}")
    print(f"Clusters: {result['n_clusters']}")
    print("\nCluster names:")
    for cid, info in result['cluster_names'].items():
        print(f"  {cid}: {info['name']}")
