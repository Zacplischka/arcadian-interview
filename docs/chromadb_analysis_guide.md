# ChromaDB Keyword Analysis Guide

This document explains how to query and analyze the keyword data stored in ChromaDB.

## Prerequisites

```bash
# Activate the virtual environment
source .venv/bin/activate

# Required packages (already in requirements.txt)
pip install chromadb pandas
```

## Database Structure

### Location
```
.chromadb/
├── chroma.sqlite3          # Main database
└── 47b82f89-.../           # Embedding vectors
```

### Collection: `keywords`
- **17,845 documents** (keywords)
- Each keyword has embeddings + metadata

### Metadata Fields

| Field | Type | Description |
|-------|------|-------------|
| `keyword` | string | The search keyword |
| `cluster_id` | int | Assigned cluster (0-49) |
| `cluster_name` | string | Human-readable cluster name |
| `cluster_description` | string | What the cluster represents |
| `total_impressions` | int | Search impressions |
| `total_clicks` | int | Clicks received |
| `avg_position` | float | Average SERP position |
| `avg_ctr` | float | Click-through rate (decimal) |
| `opportunity_score` | float | Calculated opportunity metric |
| `page_urls` | string | URLs ranking for this keyword |
| `date_range` | string | Data collection period |
| `record_count` | int | Number of data points |

---

## Basic Connection

```python
import chromadb

# Connect to persistent database
client = chromadb.PersistentClient(path=".chromadb")

# Get the keywords collection
collection = client.get_collection(name="keywords")

# Check total count
print(f"Total keywords: {collection.count()}")
```

---

## Common Queries

### 1. Get All Data (up to limit)

```python
results = collection.get(
    limit=10000,
    include=["metadatas", "documents"]
)

# Access data
for i, doc in enumerate(results["documents"]):
    meta = results["metadatas"][i]
    print(f"Keyword: {doc}")
    print(f"  Impressions: {meta.get('total_impressions')}")
    print(f"  Position: {meta.get('avg_position')}")
```

### 2. Get Keywords by Cluster

```python
# Get all keywords in cluster 7 (AI Business Consulting)
results = collection.get(
    where={"cluster_id": 7},
    limit=500,
    include=["metadatas", "documents"]
)

for i, doc in enumerate(results["documents"]):
    meta = results["metadatas"][i]
    print(f"{doc}: {meta.get('total_impressions')} impressions")
```

### 3. Filter by Impressions

```python
# Keywords with 1000+ impressions
results = collection.get(
    where={"total_impressions": {"$gte": 1000}},
    limit=500,
    include=["metadatas", "documents"]
)
```

### 4. Filter by Position Range (Striking Distance)

```python
# Keywords ranking position 11-20 (page 2, close to page 1)
results = collection.get(
    where={
        "$and": [
            {"avg_position": {"$gte": 11}},
            {"avg_position": {"$lte": 20}}
        ]
    },
    limit=500,
    include=["metadatas", "documents"]
)
```

### 5. Semantic Search (Find Similar Keywords)

```python
# Find keywords semantically similar to a query
results = collection.query(
    query_texts=["artificial intelligence consulting services"],
    n_results=20,
    include=["metadatas", "documents", "distances"]
)

# Results include similarity scores
for i, doc in enumerate(results["documents"][0]):
    distance = results["distances"][0][i]
    similarity = 1 - distance  # Convert distance to similarity
    print(f"{doc}: {similarity:.3f} similarity")
```

### 6. Combined Filters

```python
# High impression keywords in striking distance
results = collection.get(
    where={
        "$and": [
            {"avg_position": {"$gte": 11}},
            {"avg_position": {"$lte": 20}},
            {"total_impressions": {"$gte": 100}}
        ]
    },
    limit=100,
    include=["metadatas", "documents"]
)
```

---

## Analysis Scripts

### Cluster Summary

```python
import chromadb
from collections import defaultdict

client = chromadb.PersistentClient(path=".chromadb")
collection = client.get_collection(name="keywords")

results = collection.get(limit=20000, include=["metadatas", "documents"])

# Aggregate by cluster
clusters = defaultdict(lambda: {
    "keywords": [],
    "total_impressions": 0,
    "total_clicks": 0,
    "positions": [],
    "name": "Unknown"
})

for i, meta in enumerate(results.get("metadatas", [])):
    if not meta:
        continue
    cluster_id = meta.get("cluster_id", -1)
    cluster = clusters[cluster_id]
    cluster["name"] = meta.get("cluster_name", f"Cluster {cluster_id}")
    cluster["keywords"].append(results["documents"][i])
    cluster["total_impressions"] += meta.get("total_impressions", 0)
    cluster["total_clicks"] += meta.get("total_clicks", 0)
    if meta.get("avg_position"):
        cluster["positions"].append(meta["avg_position"])

# Print summary sorted by impressions
for cid, data in sorted(clusters.items(), key=lambda x: x[1]["total_impressions"], reverse=True)[:10]:
    avg_pos = sum(data["positions"]) / len(data["positions"]) if data["positions"] else 0
    print(f"{data['name']}")
    print(f"  Keywords: {len(data['keywords'])}")
    print(f"  Impressions: {data['total_impressions']:,}")
    print(f"  Avg Position: {avg_pos:.1f}")
    print()
```

### CTR Gap Analysis

```python
# Find keywords with CTR below expected for their position
EXPECTED_CTR = {
    1: 0.28, 2: 0.15, 3: 0.11, 4: 0.08, 5: 0.06,
    6: 0.05, 7: 0.04, 8: 0.03, 9: 0.025, 10: 0.02
}

results = collection.get(
    where={"$and": [
        {"total_impressions": {"$gte": 100}},
        {"avg_position": {"$lte": 10}}
    ]},
    limit=1000,
    include=["metadatas", "documents"]
)

underperformers = []
for i, meta in enumerate(results.get("metadatas", [])):
    if not meta:
        continue
    pos = meta.get("avg_position")
    actual_ctr = meta.get("avg_ctr", 0)
    impressions = meta.get("total_impressions", 0)

    if pos and 1 <= pos <= 10:
        expected = EXPECTED_CTR.get(round(pos), 0.02)
        gap = (expected - actual_ctr) / expected if expected > 0 else 0

        if gap > 0.5:  # CTR is 50%+ below expected
            underperformers.append({
                "keyword": results["documents"][i],
                "position": round(pos, 1),
                "actual_ctr": f"{actual_ctr*100:.2f}%",
                "expected_ctr": f"{expected*100:.1f}%",
                "gap": f"{gap*100:.0f}%",
                "impressions": impressions,
                "potential_clicks": round(impressions * expected * gap)
            })

# Sort by potential clicks
underperformers.sort(key=lambda x: x["potential_clicks"], reverse=True)

print("Keywords with CTR significantly below expected:")
for kw in underperformers[:10]:
    print(f"  {kw['keyword']}")
    print(f"    Position: {kw['position']}, CTR: {kw['actual_ctr']} (expected {kw['expected_ctr']})")
    print(f"    Potential extra clicks: {kw['potential_clicks']}")
```

### Opportunity Scoring

```python
# Find highest opportunity keywords
results = collection.get(
    where={"opportunity_score": {"$gte": 5}},
    limit=500,
    include=["metadatas", "documents"]
)

opportunities = []
for i, meta in enumerate(results.get("metadatas", [])):
    if not meta:
        continue
    opportunities.append({
        "keyword": results["documents"][i],
        "score": meta.get("opportunity_score", 0),
        "impressions": meta.get("total_impressions", 0),
        "position": meta.get("avg_position"),
        "cluster": meta.get("cluster_name")
    })

opportunities.sort(key=lambda x: x["score"], reverse=True)

print("Top Opportunities:")
for opp in opportunities[:20]:
    print(f"  {opp['keyword']}")
    print(f"    Score: {opp['score']:.2f}, Impressions: {opp['impressions']:,}, Position: {opp['position']:.1f}")
```

---

## ChromaDB Query Operators

| Operator | Description | Example |
|----------|-------------|---------|
| `$eq` | Equals | `{"cluster_id": {"$eq": 7}}` |
| `$ne` | Not equals | `{"cluster_id": {"$ne": -1}}` |
| `$gt` | Greater than | `{"total_impressions": {"$gt": 1000}}` |
| `$gte` | Greater or equal | `{"avg_position": {"$gte": 11}}` |
| `$lt` | Less than | `{"avg_position": {"$lt": 20}}` |
| `$lte` | Less or equal | `{"avg_position": {"$lte": 10}}` |
| `$in` | In list | `{"cluster_id": {"$in": [7, 16, 20]}}` |
| `$nin` | Not in list | `{"cluster_id": {"$nin": [-1]}}` |
| `$and` | All conditions | `{"$and": [{...}, {...}]}` |
| `$or` | Any condition | `{"$or": [{...}, {...}]}` |

---

## Full Analysis Script

Save this as `analyze_keywords.py`:

```python
#!/usr/bin/env python3
"""
Full keyword analysis script for ChromaDB.
Usage: python analyze_keywords.py
"""

import json
import chromadb
from collections import defaultdict

def main():
    # Connect
    client = chromadb.PersistentClient(path=".chromadb")
    collection = client.get_collection(name="keywords")

    # Get all data
    results = collection.get(limit=20000, include=["metadatas", "documents"])
    print(f"Loaded {len(results['ids'])} keywords")

    # Aggregate stats
    total_impressions = 0
    total_clicks = 0
    clusters = defaultdict(lambda: {
        "keywords": [], "impressions": 0, "clicks": 0,
        "positions": [], "name": "Unknown"
    })

    striking_distance = []
    high_opportunity = []

    for i, meta in enumerate(results.get("metadatas", [])):
        if not meta:
            continue

        keyword = results["documents"][i]
        impressions = meta.get("total_impressions", 0)
        clicks = meta.get("total_clicks", 0)
        position = meta.get("avg_position")
        opp_score = meta.get("opportunity_score", 0)
        cluster_id = meta.get("cluster_id", -1)

        total_impressions += impressions
        total_clicks += clicks

        # Cluster aggregation
        cluster = clusters[cluster_id]
        cluster["name"] = meta.get("cluster_name", f"Cluster {cluster_id}")
        cluster["keywords"].append(keyword)
        cluster["impressions"] += impressions
        cluster["clicks"] += clicks
        if position:
            cluster["positions"].append(position)

        # Striking distance (position 11-20, decent impressions)
        if position and 11 <= position <= 20 and impressions >= 50:
            striking_distance.append({
                "keyword": keyword,
                "position": round(position, 1),
                "impressions": impressions,
                "cluster": meta.get("cluster_name")
            })

        # High opportunity
        if opp_score >= 10:
            high_opportunity.append({
                "keyword": keyword,
                "score": opp_score,
                "impressions": impressions,
                "position": round(position, 1) if position else None
            })

    # Print results
    print(f"\n{'='*60}")
    print("AGGREGATE STATS")
    print(f"{'='*60}")
    print(f"Total impressions: {total_impressions:,}")
    print(f"Total clicks: {total_clicks:,}")
    print(f"Overall CTR: {total_clicks/total_impressions*100:.2f}%" if total_impressions else "N/A")

    print(f"\n{'='*60}")
    print("TOP CLUSTERS BY IMPRESSIONS")
    print(f"{'='*60}")
    cluster_list = []
    for cid, data in clusters.items():
        avg_pos = sum(data["positions"]) / len(data["positions"]) if data["positions"] else None
        cluster_list.append({
            "name": data["name"],
            "keywords": len(data["keywords"]),
            "impressions": data["impressions"],
            "clicks": data["clicks"],
            "avg_position": round(avg_pos, 1) if avg_pos else None
        })

    cluster_list.sort(key=lambda x: x["impressions"], reverse=True)
    for c in cluster_list[:10]:
        print(f"\n{c['name']}")
        print(f"  Keywords: {c['keywords']}, Impressions: {c['impressions']:,}")
        print(f"  Clicks: {c['clicks']}, Avg Position: {c['avg_position']}")

    print(f"\n{'='*60}")
    print("STRIKING DISTANCE KEYWORDS (Position 11-20)")
    print(f"{'='*60}")
    striking_distance.sort(key=lambda x: x["impressions"], reverse=True)
    for kw in striking_distance[:15]:
        print(f"  {kw['keyword']}")
        print(f"    Position: {kw['position']}, Impressions: {kw['impressions']:,}")

    print(f"\n{'='*60}")
    print("TOP OPPORTUNITIES")
    print(f"{'='*60}")
    high_opportunity.sort(key=lambda x: x["score"], reverse=True)
    for kw in high_opportunity[:15]:
        print(f"  {kw['keyword']}")
        print(f"    Score: {kw['score']:.1f}, Impressions: {kw['impressions']:,}, Position: {kw['position']}")

if __name__ == "__main__":
    main()
```

Run with:
```bash
source .venv/bin/activate
python analyze_keywords.py
```

---

## Notes

1. **Field names matter**: The database uses `total_impressions`, `avg_position`, `avg_ctr` (not `impressions`, `position`, `ctr`)

2. **Limit parameter**: ChromaDB returns max 10,000 results by default. Use pagination for larger datasets.

3. **Embeddings**: Keywords have vector embeddings from Voyage AI, enabling semantic search via `collection.query()`

4. **Opportunity score**: Pre-calculated metric combining impressions, position, and CTR potential
