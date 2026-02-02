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
