# Agent Phase Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build an autonomous agent using Claude Agent SDK that queries preprocessed keyword data and generates 5+ non-obvious marketing insights.

**Architecture:** Custom MCP tools wrap ChromaDB queries, allowing the agent to explore clusters, identify opportunities, and reason about patterns. The agent returns structured JSON insights consumed by the report phase.

**Tech Stack:** Python 3.10+, claude-agent-sdk, chromadb, pydantic

---

## Agent Phase Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          AGENT PHASE COMPONENTS                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────────────┐    ┌──────────────────┐    ┌──────────────────────┐   │
│  │   Tool Layer     │    │   Agent Core     │    │   Output Parser      │   │
│  │                  │    │                  │    │                      │   │
│  │ - ChromaDB conn  │───▶│ - System prompt  │───▶│ - Insight schema     │   │
│  │ - 7 query tools  │    │ - Query loop     │    │ - JSON validation    │   │
│  │ - MCP decorator  │    │ - Token budget   │    │ - Report formatter   │   │
│  └──────────────────┘    └──────────────────┘    └──────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Task 1: Create Project Structure for Agent Phase

**Files:**
- Create: `src/__init__.py`
- Create: `src/agent/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/agent/__init__.py`

**Step 1: Create directory structure**

```bash
mkdir -p src/agent tests/agent
```

**Step 2: Create package init files**

Create `src/__init__.py`:
```python
"""Keyword Analysis Pipeline."""
```

Create `src/agent/__init__.py`:
```python
"""Agent phase: LLM-powered insight generation."""
```

Create `tests/__init__.py`:
```python
"""Test suite for keyword analysis pipeline."""
```

Create `tests/agent/__init__.py`:
```python
"""Tests for agent phase."""
```

**Step 3: Commit**

```bash
git add src/ tests/
git commit -m "$(cat <<'EOF'
chore: create project structure for agent phase

Co-Authored-By: Claude Opus 4.5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 2: Define Insight Schema with Pydantic

**Files:**
- Create: `src/agent/schemas.py`
- Create: `tests/agent/test_schemas.py`

**Step 1: Write the failing test**

Create `tests/agent/test_schemas.py`:
```python
"""Tests for insight schemas."""
import pytest
from pydantic import ValidationError


def test_insight_has_required_fields():
    """An insight must have observation, why_it_matters, and suggested_action."""
    from src.agent.schemas import Insight

    insight = Insight(
        observation="Keywords in positions 11-20 have high impressions but low CTR",
        why_it_matters="These are striking distance opportunities that could rank page 1 with optimization",
        suggested_action="Prioritize content updates for top 50 striking distance keywords",
        supporting_data={"keyword_count": 50, "avg_impressions": 1500}
    )

    assert insight.observation == "Keywords in positions 11-20 have high impressions but low CTR"
    assert insight.why_it_matters is not None
    assert insight.suggested_action is not None


def test_insight_rejects_empty_observation():
    """Observation cannot be empty."""
    from src.agent.schemas import Insight

    with pytest.raises(ValidationError):
        Insight(
            observation="",
            why_it_matters="Matters because reasons",
            suggested_action="Do something"
        )


def test_insight_report_contains_multiple_insights():
    """InsightReport must contain a list of insights."""
    from src.agent.schemas import Insight, InsightReport

    insights = [
        Insight(
            observation=f"Observation {i}",
            why_it_matters=f"Matters {i}",
            suggested_action=f"Action {i}"
        )
        for i in range(5)
    ]

    report = InsightReport(insights=insights, metadata={"total_keywords": 431000})
    assert len(report.insights) == 5


def test_insight_report_requires_minimum_insights():
    """InsightReport should have at least 5 insights for production use."""
    from src.agent.schemas import InsightReport, Insight

    # This should raise because we need minimum 5 insights
    with pytest.raises(ValidationError):
        InsightReport(insights=[], metadata={})
```

**Step 2: Run test to verify it fails**

```bash
pytest tests/agent/test_schemas.py -v
```
Expected: FAIL with "ModuleNotFoundError" or "cannot import"

**Step 3: Write minimal implementation**

Create `src/agent/schemas.py`:
```python
"""Pydantic schemas for agent insights."""
from typing import Any
from pydantic import BaseModel, Field, field_validator


class Insight(BaseModel):
    """A single marketing insight generated by the agent."""

    observation: str = Field(
        ...,
        min_length=1,
        description="What the agent observed in the data"
    )
    why_it_matters: str = Field(
        ...,
        min_length=1,
        description="Business impact and relevance to marketing strategy"
    )
    suggested_action: str = Field(
        ...,
        min_length=1,
        description="Concrete, actionable recommendation"
    )
    supporting_data: dict[str, Any] = Field(
        default_factory=dict,
        description="Quantitative evidence supporting the insight"
    )
    confidence: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="Agent's confidence in this insight (0-1)"
    )
    cluster_ids: list[int] = Field(
        default_factory=list,
        description="Related cluster IDs if applicable"
    )


class InsightReport(BaseModel):
    """Complete report of insights from the agent."""

    insights: list[Insight] = Field(
        ...,
        min_length=5,
        description="List of generated insights (minimum 5)"
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Report metadata (keywords analyzed, date range, etc.)"
    )
    agent_reasoning: str = Field(
        default="",
        description="Optional: agent's reasoning process summary"
    )

    @field_validator('insights')
    @classmethod
    def validate_insights_not_empty(cls, v: list[Insight]) -> list[Insight]:
        if len(v) < 5:
            raise ValueError("InsightReport requires at least 5 insights")
        return v
```

**Step 4: Run test to verify it passes**

```bash
pytest tests/agent/test_schemas.py -v
```
Expected: PASS

**Step 5: Commit**

```bash
git add src/agent/schemas.py tests/agent/test_schemas.py
git commit -m "$(cat <<'EOF'
feat(agent): add Pydantic schemas for insights

- Insight model with observation, why_it_matters, suggested_action
- InsightReport model requiring minimum 5 insights
- Validation for non-empty fields and confidence bounds

Co-Authored-By: Claude Opus 4.5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 3: Create ChromaDB Connection Utility

**Files:**
- Create: `src/agent/db.py`
- Create: `tests/agent/test_db.py`

**Step 1: Write the failing test**

Create `tests/agent/test_db.py`:
```python
"""Tests for ChromaDB connection utility."""
import pytest
import tempfile


def test_get_collection_returns_collection():
    """get_collection should return an existing ChromaDB collection."""
    import chromadb
    from src.agent.db import get_collection

    with tempfile.TemporaryDirectory() as tmpdir:
        client = chromadb.PersistentClient(path=tmpdir)
        collection = client.create_collection(
            name="keywords",
            metadata={"description": "test collection"}
        )
        collection.add(
            ids=["kw_1"],
            documents=["digital marketing"],
            metadatas=[{"cluster_id": 1, "impressions": 100}]
        )

        result = get_collection(db_path=tmpdir, collection_name="keywords")
        assert result is not None
        assert result.count() == 1


def test_get_collection_raises_on_missing():
    """get_collection should raise if collection doesn't exist."""
    from src.agent.db import get_collection, CollectionNotFoundError

    with tempfile.TemporaryDirectory() as tmpdir:
        with pytest.raises(CollectionNotFoundError):
            get_collection(db_path=tmpdir, collection_name="nonexistent")


def test_get_db_stats_returns_metadata():
    """get_db_stats should return basic stats about the collection."""
    import chromadb
    from src.agent.db import get_collection, get_db_stats

    with tempfile.TemporaryDirectory() as tmpdir:
        client = chromadb.PersistentClient(path=tmpdir)
        collection = client.create_collection(name="keywords")
        collection.add(
            ids=["kw_1", "kw_2"],
            documents=["seo services", "ppc management"],
            metadatas=[
                {"cluster_id": 1, "impressions": 100, "clicks": 10},
                {"cluster_id": 2, "impressions": 200, "clicks": 5}
            ]
        )

        coll = get_collection(db_path=tmpdir, collection_name="keywords")
        stats = get_db_stats(coll)

        assert stats["total_keywords"] == 2
        assert "cluster_count" in stats
```

**Step 2: Run test to verify it fails**

```bash
pytest tests/agent/test_db.py -v
```
Expected: FAIL with "cannot import"

**Step 3: Write minimal implementation**

Create `src/agent/db.py`:
```python
"""ChromaDB connection utilities for the agent phase."""
from typing import Any
import chromadb
from chromadb.api.models.Collection import Collection


class CollectionNotFoundError(Exception):
    """Raised when the requested ChromaDB collection does not exist."""
    pass


def get_collection(
    db_path: str,
    collection_name: str = "keywords"
) -> Collection:
    """
    Get an existing ChromaDB collection.

    Args:
        db_path: Path to the ChromaDB persistent storage
        collection_name: Name of the collection to retrieve

    Returns:
        ChromaDB Collection object

    Raises:
        CollectionNotFoundError: If the collection doesn't exist
    """
    client = chromadb.PersistentClient(path=db_path)

    existing_collections = [c.name for c in client.list_collections()]
    if collection_name not in existing_collections:
        raise CollectionNotFoundError(
            f"Collection '{collection_name}' not found in {db_path}. "
            f"Available: {existing_collections}"
        )

    return client.get_collection(name=collection_name)


def get_db_stats(collection: Collection) -> dict[str, Any]:
    """
    Get basic statistics about the keyword collection.

    Args:
        collection: ChromaDB collection

    Returns:
        Dict with total_keywords, cluster_count, etc.
    """
    total = collection.count()

    sample = collection.get(limit=min(1000, total), include=["metadatas"])

    cluster_ids = set()
    for meta in sample.get("metadatas", []):
        if meta and "cluster_id" in meta:
            cluster_ids.add(meta["cluster_id"])

    return {
        "total_keywords": total,
        "cluster_count": len(cluster_ids),
        "sample_size": len(sample.get("ids", []))
    }
```

**Step 4: Run test to verify it passes**

```bash
pytest tests/agent/test_db.py -v
```
Expected: PASS

**Step 5: Commit**

```bash
git add src/agent/db.py tests/agent/test_db.py
git commit -m "$(cat <<'EOF'
feat(agent): add ChromaDB connection utilities

- get_collection() retrieves existing collection
- get_db_stats() returns keyword and cluster counts
- CollectionNotFoundError for missing collections

Co-Authored-By: Claude Opus 4.5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 4: Implement Agent Tools - Cluster Summary Tool

**Files:**
- Create: `src/agent/tools.py`
- Create: `tests/agent/test_tools.py`

**Step 1: Write the failing test**

Create `tests/agent/test_tools.py`:
```python
"""Tests for agent tools."""
import pytest
import tempfile
import chromadb


@pytest.fixture
def test_collection():
    """Create a test ChromaDB collection with sample keyword data."""
    with tempfile.TemporaryDirectory() as tmpdir:
        client = chromadb.PersistentClient(path=tmpdir)
        collection = client.create_collection(name="keywords")

        test_data = [
            ("kw_1", "seo services melbourne", {"cluster_id": 1, "cluster_name": "SEO Services", "impressions": 500, "clicks": 25, "position": 8.5, "ctr": 0.05, "opportunity_score": 45.0}),
            ("kw_2", "seo agency", {"cluster_id": 1, "cluster_name": "SEO Services", "impressions": 300, "clicks": 15, "position": 12.0, "ctr": 0.05, "opportunity_score": 30.0}),
            ("kw_3", "seo consultant", {"cluster_id": 1, "cluster_name": "SEO Services", "impressions": 200, "clicks": 10, "position": 15.0, "ctr": 0.05, "opportunity_score": 20.0}),
            ("kw_4", "google ads management", {"cluster_id": 2, "cluster_name": "PPC Management", "impressions": 1000, "clicks": 50, "position": 5.0, "ctr": 0.05, "opportunity_score": 80.0}),
            ("kw_5", "ppc agency melbourne", {"cluster_id": 2, "cluster_name": "PPC Management", "impressions": 400, "clicks": 20, "position": 9.0, "ctr": 0.05, "opportunity_score": 35.0}),
            ("kw_6", "web design melbourne", {"cluster_id": 3, "cluster_name": "Web Design", "impressions": 800, "clicks": 40, "position": 6.0, "ctr": 0.05, "opportunity_score": 70.0}),
        ]

        collection.add(
            ids=[d[0] for d in test_data],
            documents=[d[1] for d in test_data],
            metadatas=[d[2] for d in test_data]
        )

        yield collection, tmpdir


def test_get_cluster_summary_returns_all_clusters(test_collection):
    """get_cluster_summary should return metrics for all clusters."""
    collection, db_path = test_collection
    from src.agent.tools import get_cluster_summary

    result = get_cluster_summary(collection)

    assert len(result["clusters"]) == 3
    cluster_names = [c["name"] for c in result["clusters"]]
    assert "SEO Services" in cluster_names
    assert "PPC Management" in cluster_names
    assert "Web Design" in cluster_names


def test_get_cluster_summary_calculates_metrics(test_collection):
    """Cluster summary should include size, avg position, total impressions."""
    collection, db_path = test_collection
    from src.agent.tools import get_cluster_summary

    result = get_cluster_summary(collection)

    seo_cluster = next(c for c in result["clusters"] if c["name"] == "SEO Services")
    assert seo_cluster["size"] == 3
    assert seo_cluster["total_impressions"] == 1000
    assert "avg_position" in seo_cluster
    assert "avg_opportunity_score" in seo_cluster
```

**Step 2: Run test to verify it fails**

```bash
pytest tests/agent/test_tools.py::test_get_cluster_summary_returns_all_clusters -v
```
Expected: FAIL with "cannot import"

**Step 3: Write minimal implementation**

Create `src/agent/tools.py`:
```python
"""Agent tools for querying keyword data from ChromaDB.

These tools are designed to be wrapped with the Claude Agent SDK @tool decorator
when used in the agent. Each function returns a dict that can be JSON-serialized.
"""
from typing import Any
from collections import defaultdict
from chromadb.api.models.Collection import Collection


def get_cluster_summary(collection: Collection, limit: int = 10000) -> dict[str, Any]:
    """
    Get an overview of all keyword clusters with aggregated metrics.

    Returns metrics per cluster: size, total impressions, avg position,
    avg CTR, and avg opportunity score.

    Args:
        collection: ChromaDB collection with keyword data
        limit: Max keywords to scan (for performance)

    Returns:
        Dict with 'clusters' list and 'total_clusters' count
    """
    results = collection.get(
        limit=limit,
        include=["metadatas", "documents"]
    )

    clusters: dict[int, dict[str, Any]] = defaultdict(lambda: {
        "keywords": [],
        "total_impressions": 0,
        "total_clicks": 0,
        "positions": [],
        "ctrs": [],
        "opportunity_scores": [],
        "name": "Unknown"
    })

    for i, meta in enumerate(results.get("metadatas", [])):
        if not meta:
            continue

        cluster_id = meta.get("cluster_id", -1)
        cluster = clusters[cluster_id]

        cluster["name"] = meta.get("cluster_name", f"Cluster {cluster_id}")
        cluster["keywords"].append(results["documents"][i] if results.get("documents") else "")
        cluster["total_impressions"] += meta.get("impressions", 0)
        cluster["total_clicks"] += meta.get("clicks", 0)

        if "position" in meta:
            cluster["positions"].append(meta["position"])
        if "ctr" in meta:
            cluster["ctrs"].append(meta["ctr"])
        if "opportunity_score" in meta:
            cluster["opportunity_scores"].append(meta["opportunity_score"])

    cluster_list = []
    for cluster_id, data in clusters.items():
        size = len(data["keywords"])
        cluster_list.append({
            "cluster_id": cluster_id,
            "name": data["name"],
            "size": size,
            "total_impressions": data["total_impressions"],
            "total_clicks": data["total_clicks"],
            "avg_position": round(sum(data["positions"]) / len(data["positions"]), 2) if data["positions"] else None,
            "avg_ctr": round(sum(data["ctrs"]) / len(data["ctrs"]), 4) if data["ctrs"] else None,
            "avg_opportunity_score": round(sum(data["opportunity_scores"]) / len(data["opportunity_scores"]), 2) if data["opportunity_scores"] else None,
            "sample_keywords": data["keywords"][:5]
        })

    cluster_list.sort(key=lambda x: x["total_impressions"], reverse=True)

    return {
        "total_clusters": len(cluster_list),
        "clusters": cluster_list
    }
```

**Step 4: Run test to verify it passes**

```bash
pytest tests/agent/test_tools.py -v
```
Expected: PASS

**Step 5: Commit**

```bash
git add src/agent/tools.py tests/agent/test_tools.py
git commit -m "$(cat <<'EOF'
feat(agent): add get_cluster_summary tool

Returns aggregated metrics per cluster including size,
impressions, avg position, and opportunity scores

Co-Authored-By: Claude Opus 4.5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 5: Implement Agent Tools - Cluster Keywords Tool

**Files:**
- Modify: `src/agent/tools.py`
- Modify: `tests/agent/test_tools.py`

**Step 1: Write the failing test**

Add to `tests/agent/test_tools.py`:
```python
def test_get_cluster_keywords_returns_keywords_for_cluster(test_collection):
    """get_cluster_keywords should return keywords for a specific cluster."""
    collection, db_path = test_collection
    from src.agent.tools import get_cluster_keywords

    result = get_cluster_keywords(collection, cluster_id=1)

    assert result["cluster_id"] == 1
    assert result["cluster_name"] == "SEO Services"
    assert len(result["keywords"]) == 3

    kw = result["keywords"][0]
    assert "keyword" in kw
    assert "impressions" in kw
    assert "position" in kw


def test_get_cluster_keywords_sorts_by_impressions(test_collection):
    """Keywords should be sorted by impressions descending."""
    collection, db_path = test_collection
    from src.agent.tools import get_cluster_keywords

    result = get_cluster_keywords(collection, cluster_id=1)

    impressions = [kw["impressions"] for kw in result["keywords"]]
    assert impressions == sorted(impressions, reverse=True)
```

**Step 2: Run test to verify it fails**

```bash
pytest tests/agent/test_tools.py::test_get_cluster_keywords_returns_keywords_for_cluster -v
```
Expected: FAIL

**Step 3: Write minimal implementation**

Add to `src/agent/tools.py`:
```python
def get_cluster_keywords(
    collection: Collection,
    cluster_id: int,
    limit: int = 100
) -> dict[str, Any]:
    """
    Get detailed keywords for a specific cluster.

    Args:
        collection: ChromaDB collection
        cluster_id: The cluster ID to retrieve
        limit: Max keywords to return

    Returns:
        Dict with cluster info and list of keywords with metrics
    """
    results = collection.get(
        where={"cluster_id": cluster_id},
        limit=limit,
        include=["metadatas", "documents"]
    )

    if not results.get("ids"):
        return {
            "cluster_id": cluster_id,
            "cluster_name": "Unknown",
            "keywords": []
        }

    cluster_name = "Unknown"
    keywords = []

    for i, doc in enumerate(results.get("documents", [])):
        meta = results["metadatas"][i] if results.get("metadatas") else {}

        if meta.get("cluster_name"):
            cluster_name = meta["cluster_name"]

        keywords.append({
            "keyword": doc,
            "impressions": meta.get("impressions", 0),
            "clicks": meta.get("clicks", 0),
            "position": meta.get("position"),
            "ctr": meta.get("ctr"),
            "opportunity_score": meta.get("opportunity_score"),
            "pages": meta.get("pages", [])
        })

    keywords.sort(key=lambda x: x["impressions"], reverse=True)

    return {
        "cluster_id": cluster_id,
        "cluster_name": cluster_name,
        "keyword_count": len(keywords),
        "keywords": keywords[:limit]
    }
```

**Step 4: Run test to verify it passes**

```bash
pytest tests/agent/test_tools.py -v
```
Expected: PASS

**Step 5: Commit**

```bash
git add src/agent/tools.py tests/agent/test_tools.py
git commit -m "$(cat <<'EOF'
feat(agent): add get_cluster_keywords tool

Retrieves detailed keywords for a specific cluster,
sorted by impressions

Co-Authored-By: Claude Opus 4.5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 6: Implement Agent Tools - Striking Distance Tool

**Files:**
- Modify: `src/agent/tools.py`
- Modify: `tests/agent/test_tools.py`

**Step 1: Write the failing test**

Add to `tests/agent/test_tools.py`:
```python
def test_find_striking_distance_returns_keywords_in_range(test_collection):
    """find_striking_distance returns keywords in positions 11-20."""
    collection, db_path = test_collection
    from src.agent.tools import find_striking_distance

    result = find_striking_distance(collection, min_position=11, max_position=20)

    # kw_2 is at position 12, kw_3 is at position 15
    assert len(result["keywords"]) == 2
    for kw in result["keywords"]:
        assert 11 <= kw["position"] <= 20


def test_find_striking_distance_filters_by_min_impressions(test_collection):
    """Should respect min_impressions filter."""
    collection, db_path = test_collection
    from src.agent.tools import find_striking_distance

    result = find_striking_distance(
        collection,
        min_position=11,
        max_position=20,
        min_impressions=250
    )

    assert len(result["keywords"]) == 1
    assert result["keywords"][0]["impressions"] >= 250
```

**Step 2: Run test to verify it fails**

```bash
pytest tests/agent/test_tools.py::test_find_striking_distance_returns_keywords_in_range -v
```
Expected: FAIL

**Step 3: Write minimal implementation**

Add to `src/agent/tools.py`:
```python
def find_striking_distance(
    collection: Collection,
    min_position: float = 11,
    max_position: float = 20,
    min_impressions: int = 0,
    limit: int = 50
) -> dict[str, Any]:
    """
    Find keywords in 'striking distance' - close to page 1 but not there yet.

    These are high-value optimization targets: they rank on page 2 but
    with some effort could reach page 1 where CTR increases dramatically.

    Args:
        collection: ChromaDB collection
        min_position: Lower bound of position range (default: 11)
        max_position: Upper bound of position range (default: 20)
        min_impressions: Minimum impressions to be considered
        limit: Max keywords to return

    Returns:
        Dict with keywords in striking distance, sorted by impressions
    """
    results = collection.get(
        where={
            "$and": [
                {"position": {"$gte": min_position}},
                {"position": {"$lte": max_position}},
                {"impressions": {"$gte": min_impressions}}
            ]
        },
        limit=limit * 2,
        include=["metadatas", "documents"]
    )

    keywords = []
    for i, doc in enumerate(results.get("documents", [])):
        meta = results["metadatas"][i] if results.get("metadatas") else {}

        keywords.append({
            "keyword": doc,
            "position": meta.get("position"),
            "impressions": meta.get("impressions", 0),
            "clicks": meta.get("clicks", 0),
            "ctr": meta.get("ctr"),
            "opportunity_score": meta.get("opportunity_score"),
            "cluster_id": meta.get("cluster_id"),
            "cluster_name": meta.get("cluster_name")
        })

    keywords.sort(key=lambda x: x["impressions"], reverse=True)

    return {
        "position_range": f"{min_position}-{max_position}",
        "min_impressions_filter": min_impressions,
        "keyword_count": len(keywords[:limit]),
        "keywords": keywords[:limit]
    }
```

**Step 4: Run test to verify it passes**

```bash
pytest tests/agent/test_tools.py -v
```
Expected: PASS

**Step 5: Commit**

```bash
git add src/agent/tools.py tests/agent/test_tools.py
git commit -m "$(cat <<'EOF'
feat(agent): add find_striking_distance tool

Identifies keywords in positions 11-20 that are close
to ranking on page 1 with optimization

Co-Authored-By: Claude Opus 4.5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 7: Implement Agent Tools - CTR Gap Tool

**Files:**
- Modify: `src/agent/tools.py`
- Modify: `tests/agent/test_tools.py`

**Step 1: Write the failing test**

Add to `tests/agent/test_tools.py`:
```python
def test_find_ctr_gaps_identifies_underperforming_keywords():
    """find_ctr_gaps should find keywords with CTR below expected for position."""
    import chromadb
    import tempfile
    from src.agent.tools import find_ctr_gaps

    with tempfile.TemporaryDirectory() as tmpdir:
        client = chromadb.PersistentClient(path=tmpdir)
        collection = client.create_collection(name="keywords")

        test_data = [
            ("kw_1", "good keyword", {"position": 5.0, "ctr": 0.08, "impressions": 500, "cluster_id": 1}),
            ("kw_2", "bad ctr keyword", {"position": 3.0, "ctr": 0.02, "impressions": 1000, "cluster_id": 1}),
            ("kw_3", "terrible ctr", {"position": 1.0, "ctr": 0.05, "impressions": 2000, "cluster_id": 1}),
        ]

        collection.add(
            ids=[d[0] for d in test_data],
            documents=[d[1] for d in test_data],
            metadatas=[d[2] for d in test_data]
        )

        result = find_ctr_gaps(collection)

        assert len(result["keywords"]) >= 2
        keywords_found = [kw["keyword"] for kw in result["keywords"]]
        assert "terrible ctr" in keywords_found
        assert "bad ctr keyword" in keywords_found

        for kw in result["keywords"]:
            assert "expected_ctr" in kw
            assert "ctr_gap" in kw
```

**Step 2: Run test to verify it fails**

```bash
pytest tests/agent/test_tools.py::test_find_ctr_gaps_identifies_underperforming_keywords -v
```
Expected: FAIL

**Step 3: Write minimal implementation**

Add to `src/agent/tools.py`:
```python
# Expected CTR by position (based on industry benchmarks)
EXPECTED_CTR_BY_POSITION = {
    1: 0.28, 2: 0.15, 3: 0.11, 4: 0.08, 5: 0.06,
    6: 0.05, 7: 0.04, 8: 0.03, 9: 0.025, 10: 0.02,
}


def get_expected_ctr(position: float) -> float:
    """Get expected CTR for a given position based on industry benchmarks."""
    rounded_pos = min(max(1, round(position)), 10)
    if rounded_pos <= 10:
        return EXPECTED_CTR_BY_POSITION.get(rounded_pos, 0.02)
    elif rounded_pos <= 20:
        return 0.01
    else:
        return 0.005


def find_ctr_gaps(
    collection: Collection,
    min_gap_percentage: float = 0.3,
    min_impressions: int = 100,
    limit: int = 50
) -> dict[str, Any]:
    """
    Find keywords where actual CTR is significantly below expected for position.

    These represent title/description optimization opportunities.

    Args:
        collection: ChromaDB collection
        min_gap_percentage: Minimum gap as fraction (0.3 = 30% below expected)
        min_impressions: Minimum impressions to be considered
        limit: Max keywords to return

    Returns:
        Dict with keywords that have CTR gaps, sorted by opportunity
    """
    results = collection.get(
        where={
            "$and": [
                {"impressions": {"$gte": min_impressions}},
                {"position": {"$lte": 20}}
            ]
        },
        limit=limit * 3,
        include=["metadatas", "documents"]
    )

    keywords_with_gaps = []

    for i, doc in enumerate(results.get("documents", [])):
        meta = results["metadatas"][i] if results.get("metadatas") else {}

        position = meta.get("position")
        actual_ctr = meta.get("ctr", 0)

        if position is None:
            continue

        expected_ctr = get_expected_ctr(position)

        if expected_ctr > 0:
            gap_percentage = (expected_ctr - actual_ctr) / expected_ctr
        else:
            gap_percentage = 0

        if gap_percentage >= min_gap_percentage:
            keywords_with_gaps.append({
                "keyword": doc,
                "position": position,
                "actual_ctr": actual_ctr,
                "expected_ctr": expected_ctr,
                "ctr_gap": round(gap_percentage, 3),
                "impressions": meta.get("impressions", 0),
                "cluster_id": meta.get("cluster_id"),
                "cluster_name": meta.get("cluster_name"),
                "optimization_potential": round(meta.get("impressions", 0) * gap_percentage, 2)
            })

    keywords_with_gaps.sort(key=lambda x: x["optimization_potential"], reverse=True)

    return {
        "min_gap_filter": f"{min_gap_percentage * 100}%",
        "keyword_count": len(keywords_with_gaps[:limit]),
        "keywords": keywords_with_gaps[:limit]
    }
```

**Step 4: Run test to verify it passes**

```bash
pytest tests/agent/test_tools.py -v
```
Expected: PASS

**Step 5: Commit**

```bash
git add src/agent/tools.py tests/agent/test_tools.py
git commit -m "$(cat <<'EOF'
feat(agent): add find_ctr_gaps tool

Identifies keywords with CTR below expected for their
position, suggesting title/description optimization needs

Co-Authored-By: Claude Opus 4.5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 8: Implement Agent Tools - Top Opportunities Tool

**Files:**
- Modify: `src/agent/tools.py`
- Modify: `tests/agent/test_tools.py`

**Step 1: Write the failing test**

Add to `tests/agent/test_tools.py`:
```python
def test_get_top_opportunities_returns_highest_scored(test_collection):
    """get_top_opportunities should return keywords sorted by opportunity_score."""
    collection, db_path = test_collection
    from src.agent.tools import get_top_opportunities

    result = get_top_opportunities(collection, limit=3)

    assert len(result["keywords"]) == 3
    scores = [kw["opportunity_score"] for kw in result["keywords"]]
    assert scores == sorted(scores, reverse=True)
    assert result["keywords"][0]["opportunity_score"] == 80.0
```

**Step 2: Run test to verify it fails**

```bash
pytest tests/agent/test_tools.py::test_get_top_opportunities_returns_highest_scored -v
```
Expected: FAIL

**Step 3: Write minimal implementation**

Add to `src/agent/tools.py`:
```python
def get_top_opportunities(
    collection: Collection,
    min_score: float = 0,
    limit: int = 50
) -> dict[str, Any]:
    """
    Get keywords with the highest opportunity scores.

    Args:
        collection: ChromaDB collection
        min_score: Minimum opportunity score to include
        limit: Max keywords to return

    Returns:
        Dict with top opportunity keywords
    """
    results = collection.get(
        where={"opportunity_score": {"$gte": min_score}},
        limit=limit * 2,
        include=["metadatas", "documents"]
    )

    keywords = []
    for i, doc in enumerate(results.get("documents", [])):
        meta = results["metadatas"][i] if results.get("metadatas") else {}

        keywords.append({
            "keyword": doc,
            "opportunity_score": meta.get("opportunity_score", 0),
            "impressions": meta.get("impressions", 0),
            "position": meta.get("position"),
            "ctr": meta.get("ctr"),
            "clicks": meta.get("clicks", 0),
            "cluster_id": meta.get("cluster_id"),
            "cluster_name": meta.get("cluster_name")
        })

    keywords.sort(key=lambda x: x["opportunity_score"], reverse=True)

    return {
        "min_score_filter": min_score,
        "keyword_count": len(keywords[:limit]),
        "keywords": keywords[:limit]
    }
```

**Step 4: Run test to verify it passes**

```bash
pytest tests/agent/test_tools.py -v
```
Expected: PASS

**Step 5: Commit**

```bash
git add src/agent/tools.py tests/agent/test_tools.py
git commit -m "$(cat <<'EOF'
feat(agent): add get_top_opportunities tool

Returns keywords with highest opportunity scores,
sorted by optimization ROI potential

Co-Authored-By: Claude Opus 4.5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 9: Implement Agent Tools - Compare Clusters Tool

**Files:**
- Modify: `src/agent/tools.py`
- Modify: `tests/agent/test_tools.py`

**Step 1: Write the failing test**

Add to `tests/agent/test_tools.py`:
```python
def test_compare_clusters_returns_comparison(test_collection):
    """compare_clusters should compare metrics between two clusters."""
    collection, db_path = test_collection
    from src.agent.tools import compare_clusters

    result = compare_clusters(collection, cluster_id_a=1, cluster_id_b=2)

    assert "cluster_a" in result
    assert "cluster_b" in result
    assert "comparison" in result
    assert result["cluster_a"]["cluster_id"] == 1
    assert result["cluster_b"]["cluster_id"] == 2
    assert "impressions_leader" in result["comparison"]
```

**Step 2: Run test to verify it fails**

```bash
pytest tests/agent/test_tools.py::test_compare_clusters_returns_comparison -v
```
Expected: FAIL

**Step 3: Write minimal implementation**

Add to `src/agent/tools.py`:
```python
def compare_clusters(
    collection: Collection,
    cluster_id_a: int,
    cluster_id_b: int
) -> dict[str, Any]:
    """
    Compare two clusters on key metrics.

    Args:
        collection: ChromaDB collection
        cluster_id_a: First cluster ID
        cluster_id_b: Second cluster ID

    Returns:
        Dict with both cluster metrics and comparison analysis
    """
    def get_cluster_metrics(cluster_id: int) -> dict[str, Any]:
        results = collection.get(
            where={"cluster_id": cluster_id},
            limit=5000,
            include=["metadatas", "documents"]
        )

        if not results.get("ids"):
            return {
                "cluster_id": cluster_id,
                "name": "Unknown",
                "size": 0,
                "total_impressions": 0,
                "total_clicks": 0,
                "avg_position": None,
                "avg_ctr": None,
                "avg_opportunity_score": None
            }

        impressions, clicks, positions, ctrs, scores = [], [], [], [], []
        name = "Unknown"

        for meta in results.get("metadatas", []):
            if not meta:
                continue
            name = meta.get("cluster_name", name)
            impressions.append(meta.get("impressions", 0))
            clicks.append(meta.get("clicks", 0))
            if meta.get("position"):
                positions.append(meta["position"])
            if meta.get("ctr"):
                ctrs.append(meta["ctr"])
            if meta.get("opportunity_score"):
                scores.append(meta["opportunity_score"])

        return {
            "cluster_id": cluster_id,
            "name": name,
            "size": len(results["ids"]),
            "total_impressions": sum(impressions),
            "total_clicks": sum(clicks),
            "avg_position": round(sum(positions) / len(positions), 2) if positions else None,
            "avg_ctr": round(sum(ctrs) / len(ctrs), 4) if ctrs else None,
            "avg_opportunity_score": round(sum(scores) / len(scores), 2) if scores else None
        }

    cluster_a = get_cluster_metrics(cluster_id_a)
    cluster_b = get_cluster_metrics(cluster_id_b)

    comparison = {}

    if cluster_a["total_impressions"] > cluster_b["total_impressions"]:
        comparison["impressions_leader"] = cluster_a["name"]
    else:
        comparison["impressions_leader"] = cluster_b["name"]

    if cluster_a["avg_position"] and cluster_b["avg_position"]:
        if cluster_a["avg_position"] < cluster_b["avg_position"]:
            comparison["position_leader"] = cluster_a["name"]
        else:
            comparison["position_leader"] = cluster_b["name"]

    if cluster_a["avg_ctr"] and cluster_b["avg_ctr"]:
        if cluster_a["avg_ctr"] > cluster_b["avg_ctr"]:
            comparison["ctr_leader"] = cluster_a["name"]
        else:
            comparison["ctr_leader"] = cluster_b["name"]

    return {
        "cluster_a": cluster_a,
        "cluster_b": cluster_b,
        "comparison": comparison
    }
```

**Step 4: Run test to verify it passes**

```bash
pytest tests/agent/test_tools.py -v
```
Expected: PASS

**Step 5: Commit**

```bash
git add src/agent/tools.py tests/agent/test_tools.py
git commit -m "$(cat <<'EOF'
feat(agent): add compare_clusters tool

Compares two clusters on impressions, position, CTR,
and opportunity score with leader identification

Co-Authored-By: Claude Opus 4.5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 10: Implement Agent Tools - Semantic Search Tool

**Files:**
- Modify: `src/agent/tools.py`
- Modify: `tests/agent/test_tools.py`

**Step 1: Write the failing test**

Add to `tests/agent/test_tools.py`:
```python
def test_search_keywords_finds_semantically_similar():
    """search_keywords should find keywords by semantic similarity."""
    import chromadb
    import tempfile
    from src.agent.tools import search_keywords

    with tempfile.TemporaryDirectory() as tmpdir:
        client = chromadb.PersistentClient(path=tmpdir)
        collection = client.create_collection(
            name="keywords",
            metadata={"hnsw:space": "cosine"}
        )

        collection.add(
            ids=["kw_1", "kw_2", "kw_3"],
            documents=[
                "digital marketing agency melbourne",
                "seo services for small business",
                "how to make pizza at home"
            ],
            metadatas=[
                {"cluster_id": 1, "impressions": 500},
                {"cluster_id": 1, "impressions": 300},
                {"cluster_id": 2, "impressions": 100}
            ]
        )

        result = search_keywords(collection, query="marketing services", n_results=2)

        assert len(result["keywords"]) == 2
        keywords = [kw["keyword"] for kw in result["keywords"]]
        assert "how to make pizza at home" not in keywords
```

**Step 2: Run test to verify it fails**

```bash
pytest tests/agent/test_tools.py::test_search_keywords_finds_semantically_similar -v
```
Expected: FAIL

**Step 3: Write minimal implementation**

Add to `src/agent/tools.py`:
```python
def search_keywords(
    collection: Collection,
    query: str,
    n_results: int = 20,
    min_impressions: int = 0
) -> dict[str, Any]:
    """
    Semantic search across keywords using vector similarity.

    Args:
        collection: ChromaDB collection (must have embeddings)
        query: Search query (will be embedded)
        n_results: Number of results to return
        min_impressions: Minimum impressions filter

    Returns:
        Dict with matching keywords and similarity scores
    """
    where_filter = None
    if min_impressions > 0:
        where_filter = {"impressions": {"$gte": min_impressions}}

    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        where=where_filter,
        include=["metadatas", "documents", "distances"]
    )

    keywords = []
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for i, doc in enumerate(documents):
        meta = metadatas[i] if i < len(metadatas) else {}
        distance = distances[i] if i < len(distances) else None

        keywords.append({
            "keyword": doc,
            "similarity_score": round(1 - distance, 4) if distance is not None else None,
            "impressions": meta.get("impressions", 0),
            "position": meta.get("position"),
            "cluster_id": meta.get("cluster_id"),
            "cluster_name": meta.get("cluster_name"),
            "opportunity_score": meta.get("opportunity_score")
        })

    return {
        "query": query,
        "result_count": len(keywords),
        "keywords": keywords
    }
```

**Step 4: Run test to verify it passes**

```bash
pytest tests/agent/test_tools.py -v
```
Expected: PASS

**Step 5: Commit**

```bash
git add src/agent/tools.py tests/agent/test_tools.py
git commit -m "$(cat <<'EOF'
feat(agent): add search_keywords semantic search tool

Uses ChromaDB vector similarity to find keywords
related to a query concept

Co-Authored-By: Claude Opus 4.5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 11: Create MCP Tool Wrappers

**Files:**
- Create: `src/agent/mcp_tools.py`
- Create: `tests/agent/test_mcp_tools.py`

**Step 1: Write the failing test**

Create `tests/agent/test_mcp_tools.py`:
```python
"""Tests for MCP tool wrappers."""
import pytest


def test_tool_wrappers_have_correct_structure():
    """MCP tool wrappers should be importable and have names/descriptions."""
    from src.agent.mcp_tools import AGENT_TOOLS

    assert len(AGENT_TOOLS) >= 6

    for tool in AGENT_TOOLS:
        assert hasattr(tool, 'name')
        assert hasattr(tool, 'description')
        assert hasattr(tool, 'func')


def test_tool_wrapper_returns_json_serializable():
    """Tool wrappers should return JSON-serializable results."""
    import json
    import tempfile
    import chromadb
    from src.agent.mcp_tools import create_tool_executor

    with tempfile.TemporaryDirectory() as tmpdir:
        client = chromadb.PersistentClient(path=tmpdir)
        collection = client.create_collection(name="keywords")
        collection.add(
            ids=["kw_1"],
            documents=["test keyword"],
            metadatas=[{"cluster_id": 1, "impressions": 100}]
        )

        executor = create_tool_executor(db_path=tmpdir)
        result = executor("get_cluster_summary", {})

        json_str = json.dumps(result)
        assert json_str is not None
```

**Step 2: Run test to verify it fails**

```bash
pytest tests/agent/test_mcp_tools.py -v
```
Expected: FAIL

**Step 3: Write minimal implementation**

Create `src/agent/mcp_tools.py`:
```python
"""MCP tool wrappers for Claude Agent SDK integration."""
from typing import Any, Callable
from dataclasses import dataclass
from src.agent.db import get_collection
from src.agent import tools


@dataclass
class AgentTool:
    """Represents a tool available to the agent."""
    name: str
    description: str
    func: Callable
    input_schema: dict[str, Any]


AGENT_TOOLS = [
    AgentTool(
        name="get_cluster_summary",
        description="Get an overview of all keyword clusters with aggregated metrics.",
        func=tools.get_cluster_summary,
        input_schema={"type": "object", "properties": {"limit": {"type": "integer", "default": 10000}}, "required": []}
    ),
    AgentTool(
        name="get_cluster_keywords",
        description="Get detailed keywords for a specific cluster.",
        func=tools.get_cluster_keywords,
        input_schema={"type": "object", "properties": {"cluster_id": {"type": "integer"}, "limit": {"type": "integer", "default": 100}}, "required": ["cluster_id"]}
    ),
    AgentTool(
        name="find_striking_distance",
        description="Find keywords ranking on page 2 (positions 11-20) with good impressions.",
        func=tools.find_striking_distance,
        input_schema={"type": "object", "properties": {"min_position": {"type": "number", "default": 11}, "max_position": {"type": "number", "default": 20}, "min_impressions": {"type": "integer", "default": 0}, "limit": {"type": "integer", "default": 50}}, "required": []}
    ),
    AgentTool(
        name="find_ctr_gaps",
        description="Find keywords where CTR is significantly below expected for their position.",
        func=tools.find_ctr_gaps,
        input_schema={"type": "object", "properties": {"min_gap_percentage": {"type": "number", "default": 0.3}, "min_impressions": {"type": "integer", "default": 100}, "limit": {"type": "integer", "default": 50}}, "required": []}
    ),
    AgentTool(
        name="get_top_opportunities",
        description="Get keywords with the highest opportunity scores.",
        func=tools.get_top_opportunities,
        input_schema={"type": "object", "properties": {"min_score": {"type": "number", "default": 0}, "limit": {"type": "integer", "default": 50}}, "required": []}
    ),
    AgentTool(
        name="compare_clusters",
        description="Compare two clusters on key metrics like impressions, position, CTR.",
        func=tools.compare_clusters,
        input_schema={"type": "object", "properties": {"cluster_id_a": {"type": "integer"}, "cluster_id_b": {"type": "integer"}}, "required": ["cluster_id_a", "cluster_id_b"]}
    ),
    AgentTool(
        name="search_keywords",
        description="Semantic search across keywords using vector similarity.",
        func=tools.search_keywords,
        input_schema={"type": "object", "properties": {"query": {"type": "string"}, "n_results": {"type": "integer", "default": 20}, "min_impressions": {"type": "integer", "default": 0}}, "required": ["query"]}
    ),
]


def create_tool_executor(db_path: str, collection_name: str = "keywords") -> Callable:
    """Create a tool executor function bound to a specific ChromaDB collection."""
    collection = get_collection(db_path, collection_name)
    tool_map = {tool.name: tool.func for tool in AGENT_TOOLS}

    def execute_tool(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool_name not in tool_map:
            raise ValueError(f"Unknown tool: {tool_name}")
        func = tool_map[tool_name]
        return func(collection, **args)

    return execute_tool
```

**Step 4: Run test to verify it passes**

```bash
pytest tests/agent/test_mcp_tools.py -v
```
Expected: PASS

**Step 5: Commit**

```bash
git add src/agent/mcp_tools.py tests/agent/test_mcp_tools.py
git commit -m "$(cat <<'EOF'
feat(agent): add MCP tool wrappers for Agent SDK

- AgentTool dataclass with name, description, schema
- AGENT_TOOLS list with all 7 query tools
- create_tool_executor factory for bound execution

Co-Authored-By: Claude Opus 4.5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 12: Create Agent System Prompt

**Files:**
- Create: `src/agent/prompts.py`
- Create: `tests/agent/test_prompts.py`

**Step 1: Write the failing test**

Create `tests/agent/test_prompts.py`:
```python
"""Tests for agent prompts."""
import pytest


def test_system_prompt_exists():
    """System prompt should be defined."""
    from src.agent.prompts import SYSTEM_PROMPT

    assert SYSTEM_PROMPT is not None
    assert len(SYSTEM_PROMPT) > 100


def test_system_prompt_mentions_insight_structure():
    """System prompt should describe required insight structure."""
    from src.agent.prompts import SYSTEM_PROMPT

    assert "observation" in SYSTEM_PROMPT.lower()
    assert "why it matters" in SYSTEM_PROMPT.lower() or "why_it_matters" in SYSTEM_PROMPT.lower()
    assert "action" in SYSTEM_PROMPT.lower()


def test_system_prompt_mentions_minimum_insights():
    """System prompt should require minimum 5 insights."""
    from src.agent.prompts import SYSTEM_PROMPT

    assert "5" in SYSTEM_PROMPT or "five" in SYSTEM_PROMPT.lower()
```

**Step 2: Run test to verify it fails**

```bash
pytest tests/agent/test_prompts.py -v
```
Expected: FAIL

**Step 3: Write minimal implementation**

Create `src/agent/prompts.py`:
```python
"""Prompts for the keyword analysis agent."""
from typing import Any


SYSTEM_PROMPT = """You are a senior digital marketing analyst examining Google Search Console keyword data for Arcadian Digital, a digital marketing agency in Melbourne, Australia.

## Your Mission

Analyze the keyword data using the provided tools and generate **at least 5 non-obvious, actionable marketing insights**. Surface patterns, anomalies, and opportunities that would not be immediately apparent from a spreadsheet view.

## Available Tools

- `get_cluster_summary`: Overview of all keyword clusters with metrics
- `get_cluster_keywords`: Drill into a specific cluster's keywords
- `find_striking_distance`: Keywords in positions 11-20 (page 2, close to page 1)
- `find_ctr_gaps`: Keywords with CTR below expected for their position
- `get_top_opportunities`: Highest opportunity-scored keywords
- `compare_clusters`: Compare two clusters on key metrics
- `search_keywords`: Semantic search across keywords

## Analysis Strategy

1. **Start broad**: Use `get_cluster_summary` to understand the keyword landscape
2. **Identify patterns**: Look for clusters with unusual metrics
3. **Drill down**: Use `get_cluster_keywords` to investigate interesting clusters
4. **Find opportunities**: Use striking distance, CTR gaps, and top opportunities tools
5. **Cross-reference**: Use `compare_clusters` and `search_keywords` to find connections

## Insight Requirements

Each insight MUST include:

1. **Observation**: What specific pattern or anomaly did you find? Include numbers.
2. **Why It Matters**: What is the business impact?
3. **Suggested Action**: What concrete action should the marketing team take?

## Quality Standards

- **Non-obvious**: Don't state the obvious
- **Quantified**: Include specific numbers and comparisons
- **Actionable**: Actions must be specific enough to implement
- **Strategic**: Connect insights to business outcomes

## Output Format

Output your insights in this JSON format:

```json
{
  "insights": [
    {
      "observation": "Your observation with specific data",
      "why_it_matters": "Business impact explanation",
      "suggested_action": "Concrete recommended action",
      "supporting_data": {"key_metric": "value"},
      "confidence": 0.85,
      "cluster_ids": [1, 2]
    }
  ],
  "metadata": {
    "keywords_analyzed": 431000,
    "clusters_examined": 15
  },
  "agent_reasoning": "Brief summary of your analytical approach"
}
```

Begin your analysis now."""


def format_stats_context(stats: dict[str, Any]) -> str:
    """Format collection statistics into a context string."""
    total_kw = stats.get("total_keywords", 0)
    formatted_total = f"{total_kw:,}" if isinstance(total_kw, int) else str(total_kw)

    context_parts = [
        f"Dataset Overview:",
        f"- Total keywords: {formatted_total}",
        f"- Number of clusters: {stats.get('cluster_count', 'unknown')}",
    ]

    if stats.get("date_range"):
        context_parts.append(f"- Date range: {stats['date_range']}")

    return "\n".join(context_parts)
```

**Step 4: Run test to verify it passes**

```bash
pytest tests/agent/test_prompts.py -v
```
Expected: PASS

**Step 5: Commit**

```bash
git add src/agent/prompts.py tests/agent/test_prompts.py
git commit -m "$(cat <<'EOF'
feat(agent): add system prompt and context formatter

- Detailed system prompt for marketing analysis agent
- format_stats_context for dataset overview
- JSON output format specification

Co-Authored-By: Claude Opus 4.5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 13: Create Main Agent Runner

**Files:**
- Create: `src/agent/runner.py`
- Create: `tests/agent/test_runner.py`

**Step 1: Write the failing test**

Create `tests/agent/test_runner.py`:
```python
"""Tests for agent runner."""
import pytest


def test_parse_agent_output_extracts_json():
    """parse_agent_output should extract JSON from agent response."""
    from src.agent.runner import parse_agent_output

    raw_output = '''Let me analyze this data...

```json
{
  "insights": [
    {
      "observation": "Test observation",
      "why_it_matters": "Test importance",
      "suggested_action": "Test action"
    }
  ],
  "metadata": {}
}
```

I hope this helps!'''

    result = parse_agent_output(raw_output)

    assert "insights" in result
    assert len(result["insights"]) == 1


def test_parse_agent_output_handles_raw_json():
    """parse_agent_output should handle raw JSON without code blocks."""
    from src.agent.runner import parse_agent_output
    import json

    raw_json = json.dumps({
        "insights": [{"observation": "Test", "why_it_matters": "Test", "suggested_action": "Test"}],
        "metadata": {}
    })

    result = parse_agent_output(raw_json)
    assert "insights" in result
```

**Step 2: Run test to verify it fails**

```bash
pytest tests/agent/test_runner.py -v
```
Expected: FAIL

**Step 3: Write minimal implementation**

Create `src/agent/runner.py`:
```python
"""Main agent runner using Claude Agent SDK."""
import json
import re
from typing import Any
from claude_agent_sdk import query, tool

from src.agent.db import get_collection, get_db_stats
from src.agent.prompts import SYSTEM_PROMPT, format_stats_context
from src.agent.mcp_tools import AGENT_TOOLS
from src.agent.schemas import InsightReport, Insight


def parse_agent_output(raw_output: str) -> dict[str, Any]:
    """Extract JSON from agent output."""
    code_block_match = re.search(r'```(?:json)?\s*([\s\S]*?)```', raw_output)
    if code_block_match:
        json_str = code_block_match.group(1).strip()
    else:
        json_match = re.search(r'\{[\s\S]*\}', raw_output)
        if json_match:
            json_str = json_match.group(0)
        else:
            raise ValueError("No JSON found in agent output")

    return json.loads(json_str)


def create_agent_tools(db_path: str, collection_name: str = "keywords"):
    """Create decorated tool functions for the Agent SDK."""
    collection = get_collection(db_path, collection_name)
    decorated_tools = []

    for agent_tool in AGENT_TOOLS:
        def make_tool_func(tool_def):
            def tool_func(**kwargs):
                return tool_def.func(collection, **kwargs)
            tool_func.__name__ = tool_def.name
            tool_func.__doc__ = tool_def.description
            return tool_func

        func = make_tool_func(agent_tool)
        decorated = tool(
            name=agent_tool.name,
            description=agent_tool.description,
            input_schema=agent_tool.input_schema
        )(func)
        decorated_tools.append(decorated)

    return decorated_tools


async def run_agent(
    db_path: str,
    collection_name: str = "keywords",
    max_turns: int = 20,
    model: str = "claude-sonnet-4-20250514"
) -> InsightReport:
    """Run the keyword analysis agent."""
    collection = get_collection(db_path, collection_name)
    stats = get_db_stats(collection)
    stats_context = format_stats_context(stats)

    tools = create_agent_tools(db_path, collection_name)

    initial_prompt = f"""## Dataset Context

{stats_context}

## Your Task

Analyze this keyword data and generate at least 5 non-obvious, actionable marketing insights.

Begin your analysis."""

    final_output = ""
    async for message in query(
        prompt=initial_prompt,
        system_prompt=SYSTEM_PROMPT,
        tools=tools,
        max_turns=max_turns,
        model=model
    ):
        if message.type == "assistant":
            for content in message.content:
                if content.type == "text":
                    final_output = content.text

    parsed = parse_agent_output(final_output)

    insights = [
        Insight(
            observation=i["observation"],
            why_it_matters=i["why_it_matters"],
            suggested_action=i["suggested_action"],
            supporting_data=i.get("supporting_data", {}),
            confidence=i.get("confidence", 0.8),
            cluster_ids=i.get("cluster_ids", [])
        )
        for i in parsed.get("insights", [])
    ]

    return InsightReport(
        insights=insights,
        metadata=parsed.get("metadata", {}),
        agent_reasoning=parsed.get("agent_reasoning", "")
    )
```

**Step 4: Run test to verify it passes**

```bash
pytest tests/agent/test_runner.py -v
```
Expected: PASS

**Step 5: Commit**

```bash
git add src/agent/runner.py tests/agent/test_runner.py
git commit -m "$(cat <<'EOF'
feat(agent): add main agent runner

- parse_agent_output extracts JSON from response
- create_agent_tools binds tools to collection
- run_agent executes the analysis pipeline

Co-Authored-By: Claude Opus 4.5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 14: Create CLI Entry Point

**Files:**
- Create: `src/agent/cli.py`
- Modify: `src/agent/__init__.py`

**Step 1: Write the implementation**

Create `src/agent/cli.py`:
```python
"""CLI entry point for the keyword analysis agent."""
import asyncio
import json
import argparse
from pathlib import Path

from src.agent.runner import run_agent


def main():
    """Run the keyword analysis agent from command line."""
    parser = argparse.ArgumentParser(
        description="Run keyword analysis agent to generate marketing insights"
    )
    parser.add_argument("--db-path", required=True, help="Path to ChromaDB storage")
    parser.add_argument("--collection", default="keywords", help="Collection name")
    parser.add_argument("--max-turns", type=int, default=20, help="Maximum agent turns")
    parser.add_argument("--output", default="insights.json", help="Output file path")
    parser.add_argument("--model", default="claude-sonnet-4-20250514", help="Claude model")

    args = parser.parse_args()

    print(f"Starting keyword analysis agent...")
    print(f"Database: {args.db_path}")
    print(f"Collection: {args.collection}")

    report = asyncio.run(run_agent(
        db_path=args.db_path,
        collection_name=args.collection,
        max_turns=args.max_turns,
        model=args.model
    ))

    output_path = Path(args.output)
    with open(output_path, "w") as f:
        json.dump(report.model_dump(), f, indent=2)

    print(f"\nGenerated {len(report.insights)} insights")
    print(f"Saved to: {output_path}")

    print("\n" + "=" * 60)
    print("INSIGHT SUMMARY")
    print("=" * 60)

    for i, insight in enumerate(report.insights, 1):
        print(f"\n{i}. {insight.observation[:80]}...")
        print(f"   Action: {insight.suggested_action[:60]}...")


if __name__ == "__main__":
    main()
```

**Step 2: Update `src/agent/__init__.py`**

```python
"""Agent phase: LLM-powered insight generation.

Run from CLI:
    python -m src.agent.cli --db-path ./data/chromadb --output insights.json
"""
from src.agent.schemas import Insight, InsightReport
from src.agent.runner import run_agent

__all__ = ["Insight", "InsightReport", "run_agent"]
```

**Step 3: Commit**

```bash
git add src/agent/cli.py src/agent/__init__.py
git commit -m "$(cat <<'EOF'
feat(agent): add CLI entry point

- argparse CLI with db-path, collection, max-turns options
- Saves InsightReport to JSON
- Prints insight summary

Co-Authored-By: Claude Opus 4.5 <noreply@anthropic.com>
EOF
)"
```

---

## Summary

This plan implements the Agent Phase with 14 tasks:

| Task | Component | Description |
|------|-----------|-------------|
| 1 | Project Structure | Create `src/agent/` and `tests/agent/` directories |
| 2 | Schemas | Pydantic models for Insight and InsightReport |
| 3 | DB Utils | ChromaDB connection and stats helpers |
| 4-10 | Tools | 7 query tools (cluster summary, keywords, striking distance, CTR gaps, opportunities, compare, search) |
| 11 | MCP Wrappers | Agent SDK tool integration |
| 12 | Prompts | System prompt and context formatter |
| 13 | Runner | Main agent execution logic |
| 14 | CLI | Command-line interface |

**Execution:**
```bash
python -m src.agent.cli --db-path ./data/chromadb --output insights.json
```

The agent will autonomously explore keyword data and generate 5+ marketing insights.