#!/usr/bin/env python3
"""
Unified SEO Analysis Pipeline - runs preprocessing + agent in one command.

Usage:
    python run_pipeline.py [--csv PATH] [--output PATH]

Environment:
    ANTHROPIC_API_KEY: Required for cluster naming and agent

Note: This script requires ChromaDB to already have embeddings.
      Run the preprocessing scripts first if the database is empty.
"""
import asyncio
import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

# Add src and agent directories to path
sys.path.insert(0, str(Path(__file__).parent / "src"))
sys.path.insert(0, str(Path(__file__).parent / "seo-opportunity-agent"))

from data_loader import load_and_aggregate_keywords
from vector_store import KeywordVectorStore
from clustering import cluster_keywords, get_cluster_stats
from cluster_namer import ClusterNamer
from scoring import score_all_keywords
from main import run_agent

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def run_preprocessing_with_existing_embeddings(
    csv_path: str,
    chroma_dir: str,
    anthropic_key: str
) -> dict:
    """
    Run preprocessing using existing embeddings from ChromaDB.

    Re-runs clustering, naming, and scoring but does NOT regenerate embeddings.

    Args:
        csv_path: Path to keyword CSV (for metrics lookup)
        chroma_dir: ChromaDB directory path
        anthropic_key: Anthropic API key for cluster naming

    Returns:
        Dict with pipeline stats
    """
    store = KeywordVectorStore(persist_dir=chroma_dir)
    count = store.collection.count()

    if count == 0:
        logger.error("ChromaDB is empty. Please run the initial preprocessing first.")
        logger.error("Example: python -m src.preprocess")
        sys.exit(1)

    logger.info(f"Found {count} existing embeddings in ChromaDB - reusing them")

    # Get keywords and embeddings from ChromaDB
    keywords, embeddings = store.get_embeddings_array()
    embeddings_array = np.array(embeddings)

    # Load CSV to get metrics for scoring
    df = load_and_aggregate_keywords(csv_path)
    keyword_metrics = df.set_index('keyword').to_dict('index')

    # Run clustering
    logger.info("Running KMeans clustering...")
    labels = cluster_keywords(embeddings_array, n_clusters=50)
    cluster_stats = get_cluster_stats(labels)
    logger.info(f"Created {cluster_stats['n_clusters']} clusters")

    # Build cluster keyword map
    cluster_keywords_map = {}
    for kw, label in zip(keywords, labels):
        if label not in cluster_keywords_map:
            cluster_keywords_map[label] = []
        cluster_keywords_map[label].append(kw)

    # Name clusters
    logger.info("Naming clusters...")
    namer = ClusterNamer(api_key=anthropic_key)
    cluster_names = namer.name_all_clusters(cluster_keywords_map)
    logger.info(f"Named {len(cluster_names)} clusters")

    # Calculate opportunity scores
    logger.info("Calculating opportunity scores...")
    all_scores = score_all_keywords([
        {
            'keyword': kw,
            'total_impressions': keyword_metrics.get(kw, {}).get('total_impressions', 0),
            'avg_position': keyword_metrics.get(kw, {}).get('avg_position', 100),
            'avg_ctr': keyword_metrics.get(kw, {}).get('avg_ctr', 0)
        }
        for kw in keywords
    ])
    scores_by_keyword = {item['keyword']: item['opportunity_score'] for item in all_scores}

    # Update ChromaDB with new clusters and scores
    logger.info("Updating ChromaDB metadata...")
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

    return {
        'n_keywords': len(keywords),
        'n_clusters': cluster_stats['n_clusters']
    }


async def run_pipeline(args):
    """Run the complete SEO analysis pipeline."""
    load_dotenv()

    print("=" * 60)
    print("SEO Analysis Pipeline")
    print("=" * 60)

    # Step 1: Run preprocessing (reuses existing embeddings)
    if not args.skip_preprocess:
        anthropic_key = os.getenv('ANTHROPIC_API_KEY')

        if not anthropic_key:
            logger.error("ANTHROPIC_API_KEY required for cluster naming")
            sys.exit(1)

        print("\n[Step 1/2] Running preprocessing (reusing existing embeddings)...")
        result = run_preprocessing_with_existing_embeddings(
            csv_path=args.csv,
            chroma_dir=".chromadb",
            anthropic_key=anthropic_key
        )
        print(f"  ✓ {result['n_keywords']} keywords processed")
        print(f"  ✓ {result['n_clusters']} clusters identified")

    # Step 2: Run agent
    if not args.skip_agent:
        print("\n[Step 2/2] Running analysis agent...")
        await run_agent(args.output)

    print("\n" + "=" * 60)
    print("Pipeline complete!")
    print(f"Report: {args.output}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Run the complete SEO analysis pipeline"
    )
    parser.add_argument(
        "--csv",
        default="data/arckeywords.csv",
        help="Input CSV file path (default: data/arckeywords.csv)"
    )
    parser.add_argument(
        "--output", "-o",
        default="outputs/results/opportunity_report.md",
        help="Output report path (default: outputs/results/opportunity_report.md)"
    )
    parser.add_argument(
        "--skip-preprocess",
        action="store_true",
        help="Skip preprocessing, run agent only"
    )
    parser.add_argument(
        "--skip-agent",
        action="store_true",
        help="Skip agent, run preprocessing only"
    )

    args = parser.parse_args()
    asyncio.run(run_pipeline(args))


if __name__ == "__main__":
    main()
