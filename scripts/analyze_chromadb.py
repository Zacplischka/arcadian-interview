#!/usr/bin/env python3
"""
ChromaDB Keyword Analysis Script

This script analyzes the keyword data stored in ChromaDB and generates
marketing insights. No API key required - runs entirely locally.

Usage:
    source .venv/bin/activate
    python scripts/analyze_chromadb.py

Output:
    - Console summary of findings
    - insights.json file with structured insights
"""

import json
import chromadb
from collections import defaultdict
from pathlib import Path

# Expected CTR by position (industry benchmarks)
EXPECTED_CTR = {
    1: 0.28, 2: 0.15, 3: 0.11, 4: 0.08, 5: 0.06,
    6: 0.05, 7: 0.04, 8: 0.03, 9: 0.025, 10: 0.02
}


def connect_to_db(db_path: str = ".chromadb", collection_name: str = "keywords"):
    """Connect to ChromaDB and return collection."""
    client = chromadb.PersistentClient(path=db_path)

    # List available collections
    collections = [c.name for c in client.list_collections()]
    print(f"Available collections: {collections}")

    if collection_name not in collections:
        raise ValueError(f"Collection '{collection_name}' not found. Available: {collections}")

    return client.get_collection(name=collection_name)


def get_all_data(collection, limit: int = 20000):
    """Fetch all keyword data from collection."""
    results = collection.get(limit=limit, include=["metadatas", "documents"])
    print(f"Loaded {len(results['ids'])} keywords")
    return results


def analyze_clusters(results: dict) -> list[dict]:
    """Aggregate keywords by cluster and calculate metrics."""
    clusters = defaultdict(lambda: {
        "keywords": [],
        "total_impressions": 0,
        "total_clicks": 0,
        "positions": [],
        "ctrs": [],
        "opportunity_scores": [],
        "name": "Unknown",
        "description": ""
    })

    for i, meta in enumerate(results.get("metadatas", [])):
        if not meta:
            continue

        cluster_id = meta.get("cluster_id", -1)
        cluster = clusters[cluster_id]
        cluster["name"] = meta.get("cluster_name", f"Cluster {cluster_id}")
        cluster["description"] = meta.get("cluster_description", "")
        cluster["keywords"].append(results["documents"][i])
        cluster["total_impressions"] += meta.get("total_impressions", 0)
        cluster["total_clicks"] += meta.get("total_clicks", 0)

        if meta.get("avg_position"):
            cluster["positions"].append(meta["avg_position"])
        if meta.get("avg_ctr") is not None:
            cluster["ctrs"].append(meta["avg_ctr"])
        if meta.get("opportunity_score") is not None:
            cluster["opportunity_scores"].append(meta["opportunity_score"])

    # Build summary list
    cluster_list = []
    for cluster_id, data in clusters.items():
        size = len(data["keywords"])
        cluster_list.append({
            "cluster_id": cluster_id,
            "name": data["name"],
            "description": data["description"][:200] if data["description"] else "",
            "size": size,
            "total_impressions": data["total_impressions"],
            "total_clicks": data["total_clicks"],
            "avg_position": round(sum(data["positions"]) / len(data["positions"]), 2) if data["positions"] else None,
            "avg_ctr": round(sum(data["ctrs"]) / len(data["ctrs"]) * 100, 2) if data["ctrs"] else None,
            "avg_opportunity_score": round(sum(data["opportunity_scores"]) / len(data["opportunity_scores"]), 3) if data["opportunity_scores"] else None,
            "sample_keywords": data["keywords"][:5]
        })

    return sorted(cluster_list, key=lambda x: x["total_impressions"], reverse=True)


def find_striking_distance(results: dict, min_pos: float = 11, max_pos: float = 20, min_impressions: int = 50) -> list[dict]:
    """Find keywords close to page 1 (positions 11-20)."""
    striking = []

    for i, meta in enumerate(results.get("metadatas", [])):
        if not meta:
            continue

        pos = meta.get("avg_position")
        impressions = meta.get("total_impressions", 0)

        if pos and min_pos <= pos <= max_pos and impressions >= min_impressions:
            striking.append({
                "keyword": results["documents"][i],
                "position": round(pos, 1),
                "impressions": impressions,
                "cluster_name": meta.get("cluster_name"),
                "opportunity_score": meta.get("opportunity_score", 0)
            })

    return sorted(striking, key=lambda x: x["impressions"], reverse=True)


def find_ctr_gaps(results: dict, min_gap: float = 0.3, min_impressions: int = 100) -> list[dict]:
    """Find keywords with CTR below expected for their position."""
    gaps = []

    for i, meta in enumerate(results.get("metadatas", [])):
        if not meta:
            continue

        pos = meta.get("avg_position")
        actual_ctr = meta.get("avg_ctr", 0)
        impressions = meta.get("total_impressions", 0)

        if pos and 1 <= pos <= 10 and impressions >= min_impressions:
            expected = EXPECTED_CTR.get(round(pos), 0.02)
            gap = (expected - actual_ctr) / expected if expected > 0 else 0

            if gap >= min_gap:
                gaps.append({
                    "keyword": results["documents"][i],
                    "position": round(pos, 1),
                    "actual_ctr": round(actual_ctr * 100, 2),
                    "expected_ctr": round(expected * 100, 1),
                    "gap_pct": round(gap * 100, 1),
                    "impressions": impressions,
                    "cluster_name": meta.get("cluster_name"),
                    "potential_extra_clicks": round(impressions * expected * gap)
                })

    return sorted(gaps, key=lambda x: x["potential_extra_clicks"], reverse=True)


def find_top_opportunities(results: dict, min_score: float = 5) -> list[dict]:
    """Find keywords with highest opportunity scores."""
    opportunities = []

    for i, meta in enumerate(results.get("metadatas", [])):
        if not meta:
            continue

        score = meta.get("opportunity_score", 0)

        if score >= min_score:
            opportunities.append({
                "keyword": results["documents"][i],
                "opportunity_score": score,
                "impressions": meta.get("total_impressions", 0),
                "position": round(meta.get("avg_position", 0), 1) if meta.get("avg_position") else None,
                "ctr": round(meta.get("avg_ctr", 0) * 100, 2) if meta.get("avg_ctr") else None,
                "cluster_name": meta.get("cluster_name")
            })

    return sorted(opportunities, key=lambda x: x["opportunity_score"], reverse=True)


def calculate_aggregates(results: dict) -> dict:
    """Calculate overall aggregate metrics."""
    total_impressions = 0
    total_clicks = 0
    positions = []

    for meta in results.get("metadatas", []):
        if not meta:
            continue
        total_impressions += meta.get("total_impressions", 0)
        total_clicks += meta.get("total_clicks", 0)
        if meta.get("avg_position"):
            positions.append(meta["avg_position"])

    return {
        "total_keywords": len(results.get("ids", [])),
        "total_impressions": total_impressions,
        "total_clicks": total_clicks,
        "overall_ctr": round(total_clicks / total_impressions * 100, 2) if total_impressions else 0,
        "avg_position": round(sum(positions) / len(positions), 1) if positions else None
    }


def print_analysis(clusters, striking, ctr_gaps, opportunities, aggregates):
    """Print analysis results to console."""
    print("\n" + "=" * 70)
    print("KEYWORD ANALYSIS RESULTS")
    print("=" * 70)

    print(f"\n📊 AGGREGATE STATS")
    print(f"   Total keywords: {aggregates['total_keywords']:,}")
    print(f"   Total impressions: {aggregates['total_impressions']:,}")
    print(f"   Total clicks: {aggregates['total_clicks']:,}")
    print(f"   Overall CTR: {aggregates['overall_ctr']}%")
    print(f"   Avg position: {aggregates['avg_position']}")

    print(f"\n📁 TOP CLUSTERS BY IMPRESSIONS")
    for c in clusters[:10]:
        print(f"   {c['name']}")
        print(f"      Size: {c['size']}, Impressions: {c['total_impressions']:,}, Pos: {c['avg_position']}")

    print(f"\n🎯 STRIKING DISTANCE KEYWORDS (Position 11-20)")
    for kw in striking[:10]:
        print(f"   {kw['keyword']}")
        print(f"      Position: {kw['position']}, Impressions: {kw['impressions']:,}")

    print(f"\n⚠️  CTR GAPS (Underperforming vs Expected)")
    for kw in ctr_gaps[:10]:
        print(f"   {kw['keyword']}")
        print(f"      Position: {kw['position']}, CTR: {kw['actual_ctr']}% (expected {kw['expected_ctr']}%)")
        print(f"      Potential extra clicks: {kw['potential_extra_clicks']}")

    print(f"\n🚀 TOP OPPORTUNITIES")
    for kw in opportunities[:10]:
        print(f"   {kw['keyword']}")
        print(f"      Score: {kw['opportunity_score']:.1f}, Impressions: {kw['impressions']:,}")


def main():
    """Run the full analysis."""
    # Connect to database
    print("Connecting to ChromaDB...")
    collection = connect_to_db(".chromadb", "keywords")

    # Fetch data
    print("Fetching keyword data...")
    results = get_all_data(collection)

    # Run analyses
    print("Analyzing clusters...")
    clusters = analyze_clusters(results)

    print("Finding striking distance keywords...")
    striking = find_striking_distance(results)

    print("Analyzing CTR gaps...")
    ctr_gaps = find_ctr_gaps(results)

    print("Finding top opportunities...")
    opportunities = find_top_opportunities(results)

    print("Calculating aggregates...")
    aggregates = calculate_aggregates(results)

    # Print results
    print_analysis(clusters, striking, ctr_gaps, opportunities, aggregates)

    # Save to JSON
    output = {
        "aggregates": aggregates,
        "clusters": clusters[:20],
        "striking_distance": striking[:30],
        "ctr_gaps": ctr_gaps[:30],
        "top_opportunities": opportunities[:30]
    }

    output_path = Path("analysis_output.json")
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n✅ Full analysis saved to: {output_path}")


if __name__ == "__main__":
    main()
