# tests/test_vector_store.py
import tempfile
import shutil
from src.vector_store import KeywordVectorStore


def test_vector_store_add_and_retrieve():
    """Should store keywords with embeddings and metadata."""
    temp_dir = tempfile.mkdtemp()
    try:
        store = KeywordVectorStore(persist_dir=temp_dir)

        keywords = ['seo agency', 'digital marketing']
        embeddings = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
        metadata = [
            {'total_clicks': 100, 'total_impressions': 1000},
            {'total_clicks': 50, 'total_impressions': 500}
        ]

        store.add_keywords(keywords, embeddings, metadata)

        results = store.get_all_keywords()
        assert len(results) == 2
        assert 'seo agency' in [r['keyword'] for r in results]
    finally:
        shutil.rmtree(temp_dir)


def test_vector_store_semantic_search():
    """Should return semantically similar keywords."""
    temp_dir = tempfile.mkdtemp()
    try:
        store = KeywordVectorStore(persist_dir=temp_dir)

        keywords = ['seo services', 'search optimization', 'web design']
        embeddings = [
            [0.9, 0.1, 0.0],
            [0.85, 0.15, 0.0],
            [0.0, 0.1, 0.9]
        ]
        metadata = [{'cluster_id': -1}] * 3

        store.add_keywords(keywords, embeddings, metadata)

        query_embedding = [0.88, 0.12, 0.0]
        results = store.search(query_embedding, n_results=2)

        assert len(results) == 2
        assert 'web design' not in [r['keyword'] for r in results]
    finally:
        shutil.rmtree(temp_dir)


def test_vector_store_update_metadata():
    """Should update metadata for existing keywords."""
    temp_dir = tempfile.mkdtemp()
    try:
        store = KeywordVectorStore(persist_dir=temp_dir)

        store.add_keywords(['test'], [[0.1, 0.2]], [{'cluster_id': -1}])
        store.update_metadata('test', {'cluster_id': 5, 'cluster_name': 'Testing'})

        results = store.get_all_keywords()
        assert results[0]['cluster_id'] == 5
        assert results[0]['cluster_name'] == 'Testing'
    finally:
        shutil.rmtree(temp_dir)
