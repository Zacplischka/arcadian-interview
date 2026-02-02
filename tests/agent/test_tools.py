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
        collection.add(ids=[d[0] for d in test_data], documents=[d[1] for d in test_data], metadatas=[d[2] for d in test_data])
        yield collection, tmpdir


def test_get_cluster_summary_returns_all_clusters(test_collection):
    collection, _ = test_collection
    from src.agent.tools import get_cluster_summary
    result = get_cluster_summary(collection)
    assert len(result["clusters"]) == 3
    cluster_names = [c["name"] for c in result["clusters"]]
    assert "SEO Services" in cluster_names and "PPC Management" in cluster_names and "Web Design" in cluster_names


def test_get_cluster_summary_calculates_metrics(test_collection):
    collection, _ = test_collection
    from src.agent.tools import get_cluster_summary
    result = get_cluster_summary(collection)
    seo_cluster = next(c for c in result["clusters"] if c["name"] == "SEO Services")
    assert seo_cluster["size"] == 3 and seo_cluster["total_impressions"] == 1000
    assert "avg_position" in seo_cluster and "avg_opportunity_score" in seo_cluster


def test_get_cluster_keywords_returns_keywords_for_cluster(test_collection):
    collection, _ = test_collection
    from src.agent.tools import get_cluster_keywords
    result = get_cluster_keywords(collection, cluster_id=1)
    assert result["cluster_id"] == 1 and result["cluster_name"] == "SEO Services" and len(result["keywords"]) == 3
    kw = result["keywords"][0]
    assert "keyword" in kw and "impressions" in kw and "position" in kw


def test_get_cluster_keywords_sorts_by_impressions(test_collection):
    collection, _ = test_collection
    from src.agent.tools import get_cluster_keywords
    result = get_cluster_keywords(collection, cluster_id=1)
    impressions = [kw["impressions"] for kw in result["keywords"]]
    assert impressions == sorted(impressions, reverse=True)


def test_find_striking_distance_returns_keywords_in_range(test_collection):
    collection, _ = test_collection
    from src.agent.tools import find_striking_distance
    result = find_striking_distance(collection, min_position=11, max_position=20)
    assert len(result["keywords"]) == 2
    for kw in result["keywords"]:
        assert 11 <= kw["position"] <= 20


def test_find_striking_distance_filters_by_min_impressions(test_collection):
    collection, _ = test_collection
    from src.agent.tools import find_striking_distance
    result = find_striking_distance(collection, min_position=11, max_position=20, min_impressions=250)
    assert len(result["keywords"]) == 1 and result["keywords"][0]["impressions"] >= 250


def test_find_ctr_gaps_identifies_underperforming_keywords():
    from src.agent.tools import find_ctr_gaps
    with tempfile.TemporaryDirectory() as tmpdir:
        client = chromadb.PersistentClient(path=tmpdir)
        collection = client.create_collection(name="keywords")
        test_data = [
            ("kw_1", "good keyword", {"position": 5.0, "ctr": 0.08, "impressions": 500, "cluster_id": 1}),
            ("kw_2", "bad ctr keyword", {"position": 3.0, "ctr": 0.02, "impressions": 1000, "cluster_id": 1}),
            ("kw_3", "terrible ctr", {"position": 1.0, "ctr": 0.05, "impressions": 2000, "cluster_id": 1}),
        ]
        collection.add(ids=[d[0] for d in test_data], documents=[d[1] for d in test_data], metadatas=[d[2] for d in test_data])
        result = find_ctr_gaps(collection)
        assert len(result["keywords"]) >= 2
        keywords_found = [kw["keyword"] for kw in result["keywords"]]
        assert "terrible ctr" in keywords_found and "bad ctr keyword" in keywords_found
        for kw in result["keywords"]:
            assert "expected_ctr" in kw and "ctr_gap" in kw


def test_get_top_opportunities_returns_highest_scored(test_collection):
    collection, _ = test_collection
    from src.agent.tools import get_top_opportunities
    result = get_top_opportunities(collection, limit=3)
    assert len(result["keywords"]) == 3
    scores = [kw["opportunity_score"] for kw in result["keywords"]]
    assert scores == sorted(scores, reverse=True) and result["keywords"][0]["opportunity_score"] == 80.0


def test_compare_clusters_returns_comparison(test_collection):
    collection, _ = test_collection
    from src.agent.tools import compare_clusters
    result = compare_clusters(collection, cluster_id_a=1, cluster_id_b=2)
    assert "cluster_a" in result and "cluster_b" in result and "comparison" in result
    assert result["cluster_a"]["cluster_id"] == 1 and result["cluster_b"]["cluster_id"] == 2
    assert "impressions_leader" in result["comparison"]


def test_search_keywords_finds_semantically_similar():
    from src.agent.tools import search_keywords
    with tempfile.TemporaryDirectory() as tmpdir:
        client = chromadb.PersistentClient(path=tmpdir)
        collection = client.create_collection(name="keywords", metadata={"hnsw:space": "cosine"})
        collection.add(
            ids=["kw_1", "kw_2", "kw_3"],
            documents=["digital marketing agency melbourne", "seo services for small business", "how to make pizza at home"],
            metadatas=[{"cluster_id": 1, "impressions": 500}, {"cluster_id": 1, "impressions": 300}, {"cluster_id": 2, "impressions": 100}]
        )
        result = search_keywords(collection, query="marketing services", n_results=2)
        assert len(result["keywords"]) == 2
        keywords = [kw["keyword"] for kw in result["keywords"]]
        assert "how to make pizza at home" not in keywords
