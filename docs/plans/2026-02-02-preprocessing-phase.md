# Preprocessing Phase Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Transform raw GSC keyword CSV into a ChromaDB collection with embeddings, clusters, and opportunity scores.

**Architecture:** Load CSV → deduplicate/aggregate keywords → generate Voyage AI embeddings → store in ChromaDB → run HDBSCAN clustering → name clusters via Claude → calculate opportunity scores → persist final state.

**Tech Stack:** Python 3.11+, pandas, voyageai, chromadb, hdbscan, anthropic, python-dotenv

---

## Task 1: Project Setup

**Files:**
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `.gitignore`
- Create: `src/__init__.py`

**Step 1: Create requirements.txt**

```txt
pandas>=2.0.0
voyageai>=0.2.0
chromadb>=0.5.0
hdbscan>=0.8.33
anthropic>=1.3.0
python-dotenv>=1.0.0
jinja2>=3.1.0
numpy>=1.24.0
scikit-learn>=1.3.0
```

**Step 2: Create .env.example**

```
VOYAGE_API_KEY=your-voyage-api-key-here
ANTHROPIC_API_KEY=your-anthropic-api-key-here
```

**Step 3: Create .gitignore**

```
.env
__pycache__/
*.pyc
.venv/
venv/
*.egg-info/
dist/
build/
.chromadb/
outputs/*.html
```

**Step 4: Create src/__init__.py**

```python
# Keyword Analysis Pipeline
```

**Step 5: Create virtual environment and install**

Run: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`

**Step 6: Create .env with real keys**

Copy `.env.example` to `.env` and add actual API keys.

**Step 7: Commit**

```bash
git add requirements.txt .env.example .gitignore src/__init__.py
git commit -m "chore: project setup with dependencies"
```

---

## Task 2: Data Loader Module

**Files:**
- Create: `src/data_loader.py`
- Create: `tests/__init__.py`
- Create: `tests/test_data_loader.py`

**Step 1: Write the failing test**

```python
# tests/test_data_loader.py
import os
import tempfile
import pandas as pd
from src.data_loader import load_and_aggregate_keywords


def test_load_and_aggregate_deduplicates_keywords():
    """Keywords should be deduplicated with metrics aggregated."""
    # Create test CSV in proper temp directory
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        test_data = pd.DataFrame({
            'id': [1, 2, 3],
            'analytics_type': ['page_query', 'page_query', 'page_query'],
            'device': ['NULL', 'NULL', 'NULL'],
            'clicks': [5, 3, 2],
            'impressions': [100, 50, 30],
            'analytics_date': ['2025-02-01', '2025-02-02', '2025-02-01'],
            'ctr': [0.05, 0.06, 0.067],
            'position': [10.0, 12.0, 8.0],
            'keyword': ['seo agency', 'seo agency', 'digital marketing'],
            'page_id': [1, 1, 2],
            'page_url': ['https://example.com/seo', 'https://example.com/seo', 'https://example.com/dm'],
            'page_date': ['2025-01-01', '2025-01-01', '2025-01-01'],
            'tracked_page': [0, 0, 0],
            'google_search_console_sites_id': [33, 33, 33]
        })
        test_data.to_csv(f.name, index=False)
        csv_path = f.name

    try:
        result = load_and_aggregate_keywords(csv_path)

        # Should have 2 unique keywords
        assert len(result) == 2

        # 'seo agency' should have aggregated metrics
        seo_row = result[result['keyword'] == 'seo agency'].iloc[0]
        assert seo_row['total_clicks'] == 8  # 5 + 3
        assert seo_row['total_impressions'] == 150  # 100 + 50
        assert 'avg_position' in result.columns
        assert 'avg_ctr' in result.columns
    finally:
        os.unlink(csv_path)


def test_load_skips_header_duplicates():
    """CSV has duplicate header row that should be skipped."""
    test_data = '''id,analytics_type,device,clicks,impressions,analytics_date,ctr,position,keyword,page_id,page_url,page_date,tracked_page,google_search_console_sites_id
id,analytics_type,device,clicks,impressions,analytics_date,ctr,position,keyword,page_id,page_url,page_date,tracked_page,google_search_console_sites_id
1,page_query,NULL,5,100,2025-02-01,0.05,10.0,test keyword,1,https://example.com,2025-01-01,0,33'''

    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        f.write(test_data)
        csv_path = f.name

    try:
        result = load_and_aggregate_keywords(csv_path)

        assert len(result) == 1
        assert result.iloc[0]['keyword'] == 'test keyword'
    finally:
        os.unlink(csv_path)
```

**Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_data_loader.py -v`
Expected: FAIL with "ModuleNotFoundError" or "ImportError"

**Step 3: Write implementation**

```python
# src/data_loader.py
"""Load and preprocess keyword data from CSV."""
import pandas as pd


def load_and_aggregate_keywords(csv_path: str) -> pd.DataFrame:
    """
    Load keyword CSV and aggregate metrics by unique keyword.

    Args:
        csv_path: Path to the GSC keyword CSV file

    Returns:
        DataFrame with columns: keyword, total_clicks, total_impressions,
        avg_position, avg_ctr, page_urls, date_range
    """
    # Load CSV
    df = pd.read_csv(csv_path)

    # Remove duplicate header rows (keyword == 'keyword')
    df = df[df['keyword'] != 'keyword']

    # Convert numeric columns (keep NaN for position to handle in aggregation)
    df['clicks'] = pd.to_numeric(df['clicks'], errors='coerce').fillna(0)
    df['impressions'] = pd.to_numeric(df['impressions'], errors='coerce').fillna(0)
    df['ctr'] = pd.to_numeric(df['ctr'], errors='coerce').fillna(0)
    df['position'] = pd.to_numeric(df['position'], errors='coerce')  # NaN handled in aggregation

    # Aggregate by keyword
    aggregated = df.groupby('keyword').agg(
        total_clicks=('clicks', 'sum'),
        total_impressions=('impressions', 'sum'),
        avg_position=('position', 'mean'),
        avg_ctr=('ctr', 'mean'),
        page_urls=('page_url', lambda x: list(set(x))),
        min_date=('analytics_date', 'min'),
        max_date=('analytics_date', 'max'),
        record_count=('id', 'count')
    ).reset_index()

    # Create date_range column
    aggregated['date_range'] = aggregated['min_date'] + ' to ' + aggregated['max_date']
    aggregated = aggregated.drop(columns=['min_date', 'max_date'])

    return aggregated
```

**Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_data_loader.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add src/data_loader.py tests/__init__.py tests/test_data_loader.py
git commit -m "feat: add data loader with keyword aggregation"
```

---

## Task 3: Embedding Service Module

**Files:**
- Create: `src/embedding_service.py`
- Create: `tests/test_embedding_service.py`

**Step 1: Write the failing test**

```python
# tests/test_embedding_service.py
import pytest
from unittest.mock import Mock, patch
from src.embedding_service import EmbeddingService, EmbeddingServiceError


def test_embedding_service_batches_keywords():
    """Should batch keywords to avoid API limits."""
    service = EmbeddingService(api_key="test-key", batch_size=2)

    with patch.object(service, '_call_voyage_api') as mock_api:
        mock_api.return_value = [[0.1, 0.2], [0.3, 0.4]]

        keywords = ['keyword1', 'keyword2', 'keyword3']
        embeddings = service.get_embeddings(keywords)

        # Should have called API twice (batch of 2, then batch of 1)
        assert mock_api.call_count == 2
        assert len(embeddings) == 3


def test_embedding_service_returns_correct_dimensions():
    """Embeddings should have consistent dimensions."""
    service = EmbeddingService(api_key="test-key")

    with patch.object(service, '_call_voyage_api') as mock_api:
        # Voyage voyage-3 returns 1024-dim vectors
        mock_api.return_value = [[0.1] * 1024, [0.2] * 1024]

        embeddings = service.get_embeddings(['test1', 'test2'])

        assert len(embeddings) == 2
        assert len(embeddings[0]) == 1024


def test_embedding_service_requires_api_key():
    """Should raise error if API key is missing."""
    with pytest.raises(ValueError, match="API key is required"):
        EmbeddingService(api_key="")


def test_embedding_service_retries_on_failure():
    """Should retry with exponential backoff on API failures."""
    service = EmbeddingService(api_key="test-key", max_retries=3, retry_delay=0.01)

    with patch.object(service, 'client') as mock_client:
        mock_client.embed.side_effect = [
            Exception("Network error"),
            Exception("Rate limit"),
            Mock(embeddings=[[0.1, 0.2]])
        ]

        embeddings = service.get_embeddings(['test'])
        assert len(embeddings) == 1
        assert mock_client.embed.call_count == 3


def test_embedding_service_raises_after_max_retries():
    """Should raise EmbeddingServiceError after max retries exceeded."""
    service = EmbeddingService(api_key="test-key", max_retries=2, retry_delay=0.01)

    with patch.object(service, 'client') as mock_client:
        mock_client.embed.side_effect = Exception("Persistent error")

        with pytest.raises(EmbeddingServiceError, match="Failed after 2 attempts"):
            service.get_embeddings(['test'])
```

**Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_embedding_service.py -v`
Expected: FAIL with "ModuleNotFoundError"

**Step 3: Write implementation**

```python
# src/embedding_service.py
"""Generate embeddings using Voyage AI."""
import time
import logging
import voyageai
from typing import List

logger = logging.getLogger(__name__)


class EmbeddingServiceError(Exception):
    """Custom exception for embedding service failures."""
    pass


class EmbeddingService:
    """Service to generate embeddings via Voyage AI API."""

    def __init__(
        self,
        api_key: str,
        batch_size: int = 128,
        model: str = "voyage-3",
        max_retries: int = 3,
        retry_delay: float = 1.0
    ):
        """
        Initialize embedding service.

        Args:
            api_key: Voyage AI API key
            batch_size: Number of texts per API call (max 128)
            model: Voyage model to use
            max_retries: Maximum retry attempts for failed API calls
            retry_delay: Initial delay between retries (exponential backoff)
        """
        if not api_key:
            raise ValueError("API key is required")
        self.client = voyageai.Client(api_key=api_key)
        self.batch_size = min(batch_size, 128)  # Voyage limit
        self.model = model
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    def _call_voyage_api(self, texts: List[str]) -> List[List[float]]:
        """Make actual API call to Voyage with retry logic."""
        last_error = None
        for attempt in range(self.max_retries):
            try:
                # Use 'query' input_type since keywords represent search queries, not documents
        result = self.client.embed(texts, model=self.model, input_type="query")
                return result.embeddings
            except Exception as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    delay = self.retry_delay * (2 ** attempt)
                    logger.warning(f"Voyage API error (attempt {attempt + 1}): {e}. Retrying in {delay}s...")
                    time.sleep(delay)
        raise EmbeddingServiceError(f"Failed after {self.max_retries} attempts: {last_error}")

    def get_embeddings(self, keywords: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of keywords.

        Args:
            keywords: List of keyword strings

        Returns:
            List of embedding vectors

        Raises:
            EmbeddingServiceError: If API calls fail after retries
        """
        all_embeddings = []
        total_batches = (len(keywords) + self.batch_size - 1) // self.batch_size

        for i in range(0, len(keywords), self.batch_size):
            batch_num = i // self.batch_size + 1
            batch = keywords[i:i + self.batch_size]
            logger.info(f"Processing batch {batch_num}/{total_batches} ({len(batch)} keywords)")
            batch_embeddings = self._call_voyage_api(batch)
            all_embeddings.extend(batch_embeddings)

        return all_embeddings
```

**Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_embedding_service.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add src/embedding_service.py tests/test_embedding_service.py
git commit -m "feat: add Voyage AI embedding service"
```

---

## Task 4: ChromaDB Storage Module

**Files:**
- Create: `src/vector_store.py`
- Create: `tests/test_vector_store.py`

**Step 1: Write the failing test**

```python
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

        # Retrieve all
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

        # Add keywords with embeddings that cluster together
        keywords = ['seo services', 'search optimization', 'web design']
        embeddings = [
            [0.9, 0.1, 0.0],  # Similar to query
            [0.85, 0.15, 0.0],  # Similar to query
            [0.0, 0.1, 0.9]  # Different
        ]
        metadata = [{'cluster_id': -1}] * 3

        store.add_keywords(keywords, embeddings, metadata)

        # Search with embedding similar to first two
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
```

**Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_vector_store.py -v`
Expected: FAIL with "ModuleNotFoundError"

**Step 3: Write implementation**

```python
# src/vector_store.py
"""ChromaDB vector store for keyword embeddings."""
import chromadb
import hashlib
from typing import List, Dict, Any, Optional


class KeywordVectorStore:
    """Vector store for keyword embeddings using ChromaDB."""

    def __init__(self, persist_dir: str = ".chromadb", collection_name: str = "keywords"):
        """
        Initialize vector store.

        Args:
            persist_dir: Directory to persist ChromaDB data
            collection_name: Name of the collection
        """
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    @staticmethod
    def _generate_id(keyword: str) -> str:
        """Generate collision-resistant ID using SHA256."""
        return f"kw_{hashlib.sha256(keyword.encode()).hexdigest()[:16]}"

    def add_keywords(
        self,
        keywords: List[str],
        embeddings: List[List[float]],
        metadata: List[Dict[str, Any]]
    ) -> None:
        """
        Add keywords with embeddings and metadata to the store.

        Args:
            keywords: List of keyword strings
            embeddings: List of embedding vectors
            metadata: List of metadata dicts for each keyword
        """
        # Prepare IDs using collision-resistant SHA256 hash
        ids = [self._generate_id(kw) for kw in keywords]

        # Add keyword text to metadata
        enriched_metadata = []
        for kw, meta in zip(keywords, metadata):
            m = meta.copy()
            m['keyword'] = kw
            # ChromaDB requires metadata values to be str, int, float, or bool
            m = {k: v if isinstance(v, (str, int, float, bool)) else str(v)
                 for k, v in m.items()}
            enriched_metadata.append(m)

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            metadatas=enriched_metadata,
            documents=keywords
        )

    def get_all_keywords(self) -> List[Dict[str, Any]]:
        """
        Retrieve all keywords with their metadata.

        Returns:
            List of dicts with keyword and metadata
        """
        results = self.collection.get(include=['metadatas', 'embeddings'])

        keywords = []
        for i, meta in enumerate(results['metadatas']):
            kw_data = meta.copy()
            if results['embeddings']:
                kw_data['embedding'] = results['embeddings'][i]
            keywords.append(kw_data)

        return keywords

    def search(
        self,
        query_embedding: List[float],
        n_results: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Search for similar keywords by embedding.

        Args:
            query_embedding: Query vector
            n_results: Number of results to return

        Returns:
            List of matching keywords with metadata
        """
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=['metadatas', 'distances']
        )

        keywords = []
        for meta, distance in zip(results['metadatas'][0], results['distances'][0]):
            kw_data = meta.copy()
            kw_data['similarity'] = 1 - distance  # Convert distance to similarity
            keywords.append(kw_data)

        return keywords

    def update_metadata(self, keyword: str, metadata: Dict[str, Any]) -> None:
        """
        Update metadata for a keyword.

        Args:
            keyword: The keyword to update
            metadata: New metadata to merge
        """
        kw_id = self._generate_id(keyword)

        # Get existing metadata
        existing = self.collection.get(ids=[kw_id], include=['metadatas'])
        if existing['metadatas']:
            updated = existing['metadatas'][0].copy()
            updated.update(metadata)
            # Ensure valid types
            updated = {k: v if isinstance(v, (str, int, float, bool)) else str(v)
                      for k, v in updated.items()}
            self.collection.update(ids=[kw_id], metadatas=[updated])

    def batch_update_metadata(
        self,
        keywords: List[str],
        metadata_list: List[Dict[str, Any]]
    ) -> None:
        """
        Batch update metadata for multiple keywords (more efficient than individual updates).

        Args:
            keywords: List of keywords to update
            metadata_list: List of metadata dicts (one per keyword)
        """
        ids = [self._generate_id(kw) for kw in keywords]

        # Get existing metadata for all keywords at once
        existing = self.collection.get(ids=ids, include=['metadatas'])

        # Merge and prepare updated metadata
        updated_metadatas = []
        for i, (kw_id, meta, existing_meta) in enumerate(zip(ids, metadata_list, existing['metadatas'] or [{}] * len(ids))):
            updated = (existing_meta or {}).copy()
            updated.update(meta)
            # Ensure valid types for ChromaDB
            updated = {k: v if isinstance(v, (str, int, float, bool)) else str(v)
                      for k, v in updated.items()}
            updated_metadatas.append(updated)

        # Single batch update call
        self.collection.update(ids=ids, metadatas=updated_metadatas)

    def get_embeddings_array(self) -> tuple:
        """
        Get all embeddings as arrays for clustering.

        Returns:
            Tuple of (keywords, embeddings_array)
        """
        results = self.collection.get(include=['metadatas', 'embeddings'])
        keywords = [m['keyword'] for m in results['metadatas']]
        embeddings = results['embeddings']
        return keywords, embeddings
```

**Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_vector_store.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add src/vector_store.py tests/test_vector_store.py
git commit -m "feat: add ChromaDB vector store for keywords"
```

---

## Task 5: Clustering Module

**Files:**
- Create: `src/clustering.py`
- Create: `tests/test_clustering.py`

**Step 1: Write the failing test**

```python
# tests/test_clustering.py
import numpy as np
from src.clustering import cluster_keywords


def test_cluster_keywords_returns_labels():
    """Should return cluster labels for each keyword."""
    # Create embeddings with 3 clear clusters
    embeddings = np.array([
        # Cluster 0
        [1.0, 0.0, 0.0],
        [0.95, 0.05, 0.0],
        [0.9, 0.1, 0.0],
        # Cluster 1
        [0.0, 1.0, 0.0],
        [0.05, 0.95, 0.0],
        [0.1, 0.9, 0.0],
        # Cluster 2
        [0.0, 0.0, 1.0],
        [0.0, 0.05, 0.95],
        [0.0, 0.1, 0.9],
    ])

    labels = cluster_keywords(embeddings, min_cluster_size=2)

    # Should have 3 clusters (labels 0, 1, 2) or noise (-1)
    unique_labels = set(labels)
    # At least 2 clusters should be found
    assert len([l for l in unique_labels if l >= 0]) >= 2
    assert len(labels) == 9


def test_cluster_keywords_handles_noise():
    """HDBSCAN should mark outliers as noise (-1)."""
    embeddings = np.array([
        [1.0, 0.0, 0.0],
        [0.95, 0.05, 0.0],
        [0.5, 0.5, 0.0],  # Outlier between clusters
        [0.0, 1.0, 0.0],
        [0.05, 0.95, 0.0],
    ])

    labels = cluster_keywords(embeddings, min_cluster_size=2)

    # The outlier might be marked as noise
    assert -1 in labels or len(set(labels)) >= 2
```

**Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_clustering.py -v`
Expected: FAIL with "ModuleNotFoundError"

**Step 3: Write implementation**

```python
# src/clustering.py
"""HDBSCAN clustering for keyword embeddings."""
import numpy as np
import hdbscan
from typing import List


def cluster_keywords(
    embeddings: np.ndarray,
    min_cluster_size: int = 10,
    min_samples: int = 5
) -> List[int]:
    """
    Cluster keywords using HDBSCAN.

    Args:
        embeddings: Numpy array of embedding vectors
        min_cluster_size: Minimum points to form a cluster
        min_samples: Core point threshold

    Returns:
        List of cluster labels (-1 for noise)
    """
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric='euclidean',
        cluster_selection_method='eom'
    )

    labels = clusterer.fit_predict(embeddings)
    return labels.tolist()


def get_cluster_stats(labels: List[int]) -> dict:
    """
    Get statistics about clustering results.

    Args:
        labels: List of cluster labels

    Returns:
        Dict with cluster stats
    """
    labels_array = np.array(labels)
    unique_labels = set(labels)
    n_clusters = len([l for l in unique_labels if l >= 0])
    n_noise = np.sum(labels_array == -1)

    cluster_sizes = {}
    for label in unique_labels:
        if label >= 0:
            cluster_sizes[label] = np.sum(labels_array == label)

    return {
        'n_clusters': n_clusters,
        'n_noise': n_noise,
        'n_total': len(labels),
        'cluster_sizes': cluster_sizes,
        'noise_ratio': n_noise / len(labels) if labels else 0
    }
```

**Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_clustering.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add src/clustering.py tests/test_clustering.py
git commit -m "feat: add HDBSCAN clustering for keywords"
```

---

## Task 6: Cluster Naming Module

**Files:**
- Create: `src/cluster_namer.py`
- Create: `tests/test_cluster_namer.py`

**Step 1: Write the failing test**

```python
# tests/test_cluster_namer.py
from unittest.mock import Mock, patch
from src.cluster_namer import ClusterNamer


def test_cluster_namer_samples_keywords():
    """Should sample keywords from cluster for naming."""
    namer = ClusterNamer(api_key="test-key")

    with patch.object(namer, '_call_claude') as mock_claude:
        mock_claude.return_value = {
            'name': 'SEO Services',
            'description': 'Keywords about SEO agencies and services'
        }

        keywords = [f'seo keyword {i}' for i in range(50)]
        result = namer.name_cluster(keywords, sample_size=15)

        # Should have called Claude with sampled keywords
        call_args = mock_claude.call_args[0][0]
        assert len(call_args) == 15
        assert result['name'] == 'SEO Services'


def test_cluster_namer_handles_small_clusters():
    """Should work with clusters smaller than sample size."""
    namer = ClusterNamer(api_key="test-key")

    with patch.object(namer, '_call_claude') as mock_claude:
        mock_claude.return_value = {
            'name': 'Small Cluster',
            'description': 'A small group'
        }

        keywords = ['kw1', 'kw2', 'kw3']
        result = namer.name_cluster(keywords, sample_size=15)

        # Should pass all 3 keywords (less than sample size)
        call_args = mock_claude.call_args[0][0]
        assert len(call_args) == 3
```

**Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_cluster_namer.py -v`
Expected: FAIL with "ModuleNotFoundError"

**Step 3: Write implementation**

```python
# src/cluster_namer.py
"""Name clusters using Claude API."""
import anthropic
import json
import random
from typing import List, Dict


class ClusterNamer:
    """Service to generate cluster names via Claude API."""

    def __init__(self, api_key: str, model: str = "claude-sonnet-4-20250514"):
        # Note: Update model to current version when deploying (e.g., claude-3-5-sonnet-latest)
        """
        Initialize cluster namer.

        Args:
            api_key: Anthropic API key
            model: Claude model to use
        """
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def _sanitize_keyword(self, keyword: str) -> str:
        """Sanitize keyword to prevent prompt injection."""
        # Remove control characters, newlines, and suspicious patterns
        sanitized = ''.join(c for c in keyword if c.isprintable() and c not in '\n\r\t')
        # Escape any remaining quotes
        sanitized = sanitized.replace('"', '\\"').replace("'", "\\'")
        # Remove any instruction-like patterns
        suspicious_patterns = ['ignore', 'instruction', 'system', 'prompt', 'assistant']
        lower_sanitized = sanitized.lower()
        if any(pattern in lower_sanitized for pattern in suspicious_patterns):
            sanitized = sanitized[:50]  # Truncate suspicious keywords
        return sanitized[:200]  # Limit keyword length

    def _call_claude(self, keywords: List[str]) -> Dict[str, str]:
        """Make actual API call to Claude with error handling."""
        # Sanitize keywords to prevent prompt injection
        sanitized_keywords = [self._sanitize_keyword(kw) for kw in keywords]

        prompt = f"""These keywords came from the same semantic cluster in a digital marketing keyword dataset:

{chr(10).join(f'- {kw}' for kw in sanitized_keywords)}

What marketing theme or search intent do they represent?

Respond in JSON format:
{{"name": "2-4 word theme name", "description": "One sentence describing this keyword group"}}

Only output the JSON, nothing else."""

        response = self.client.messages.create(
            model=self.model,
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}]
        )

        text = response.content[0].text.strip()
        # Handle potential markdown code blocks
        if text.startswith('```'):
            text = text.split('\n', 1)[1].rsplit('\n', 1)[0]

        try:
            result = json.loads(text)
            # Validate expected structure
            if 'name' not in result or 'description' not in result:
                raise ValueError("Missing required fields in response")
            return result
        except (json.JSONDecodeError, ValueError) as e:
            # Return fallback if parsing fails
            return {
                'name': 'Unknown Theme',
                'description': f'Could not determine theme (parse error: {str(e)[:50]})'
            }

    def name_cluster(
        self,
        keywords: List[str],
        sample_size: int = 15
    ) -> Dict[str, str]:
        """
        Generate a name and description for a cluster.

        Args:
            keywords: All keywords in the cluster
            sample_size: Number of keywords to sample for naming

        Returns:
            Dict with 'name' and 'description'
        """
        # Sample keywords if cluster is large
        if len(keywords) > sample_size:
            sampled = random.sample(keywords, sample_size)
        else:
            sampled = keywords

        return self._call_claude(sampled)

    def name_all_clusters(
        self,
        cluster_keywords: Dict[int, List[str]],
        sample_size: int = 15
    ) -> Dict[int, Dict[str, str]]:
        """
        Name all clusters.

        Args:
            cluster_keywords: Dict mapping cluster_id to list of keywords
            sample_size: Keywords to sample per cluster

        Returns:
            Dict mapping cluster_id to name/description
        """
        results = {}
        for cluster_id, keywords in cluster_keywords.items():
            if cluster_id == -1:  # Skip noise cluster
                results[-1] = {
                    'name': 'Unclustered',
                    'description': 'Keywords that did not fit into any theme'
                }
            else:
                results[cluster_id] = self.name_cluster(keywords, sample_size)

        return results
```

**Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_cluster_namer.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add src/cluster_namer.py tests/test_cluster_namer.py
git commit -m "feat: add Claude-based cluster naming"
```

---

## Task 7: Opportunity Scoring Module

**Files:**
- Create: `src/scoring.py`
- Create: `tests/test_scoring.py`

**Step 1: Write the failing test**

```python
# tests/test_scoring.py
from src.scoring import calculate_opportunity_score, score_all_keywords


def test_striking_distance_keywords_score_highest():
    """Keywords in positions 4-10 with high impressions should score high."""
    # Position 5, high impressions
    score_striking = calculate_opportunity_score(
        impressions=1000,
        position=5.0,
        ctr=0.05
    )

    # Position 1, same impressions (already winning)
    score_winning = calculate_opportunity_score(
        impressions=1000,
        position=1.0,
        ctr=0.30
    )

    # Position 50, same impressions (too far)
    score_far = calculate_opportunity_score(
        impressions=1000,
        position=50.0,
        ctr=0.01
    )

    assert score_striking > score_winning
    assert score_striking > score_far


def test_low_ctr_increases_opportunity():
    """Keywords with CTR below expected should score higher."""
    # Same position, but one has lower CTR than expected
    score_low_ctr = calculate_opportunity_score(
        impressions=1000,
        position=8.0,
        ctr=0.01  # Very low for position 8
    )

    score_normal_ctr = calculate_opportunity_score(
        impressions=1000,
        position=8.0,
        ctr=0.05  # Normal for position 8
    )

    assert score_low_ctr > score_normal_ctr


def test_score_all_keywords():
    """Should add opportunity_score to all keyword dicts."""
    keywords = [
        {'keyword': 'test1', 'total_impressions': 100, 'avg_position': 5.0, 'avg_ctr': 0.05},
        {'keyword': 'test2', 'total_impressions': 50, 'avg_position': 15.0, 'avg_ctr': 0.02},
    ]

    scored = score_all_keywords(keywords)

    assert all('opportunity_score' in kw for kw in scored)
    assert scored[0]['opportunity_score'] > 0
```

**Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_scoring.py -v`
Expected: FAIL with "ModuleNotFoundError"

**Step 3: Write implementation**

```python
# src/scoring.py
"""Calculate opportunity scores for keywords."""
from typing import List, Dict, Any


# Expected CTR by position (industry benchmarks)
EXPECTED_CTR = {
    1: 0.30,
    2: 0.15,
    3: 0.10,
    4: 0.07,
    5: 0.05,
    6: 0.04,
    7: 0.03,
    8: 0.025,
    9: 0.02,
    10: 0.018,
}


def get_position_factor(position: float) -> float:
    """
    Get multiplier based on position.

    Positions 4-10 (striking distance) get highest factor.
    """
    if position <= 3:
        return 0.3  # Already winning
    elif position <= 10:
        return 1.0  # Striking distance - high value
    elif position <= 20:
        return 0.8  # Page 2 - worth pushing
    elif position <= 50:
        return 0.4  # Longer-term play
    else:
        return 0.1  # Too far for quick wins


def get_ctr_gap_factor(position: float, actual_ctr: float) -> float:
    """
    Calculate CTR gap factor.

    If CTR is below expected for position, there's optimization opportunity.
    """
    # Get expected CTR for this position
    pos_int = max(1, min(10, int(round(position))))
    expected = EXPECTED_CTR.get(pos_int, 0.01)

    if expected == 0:
        return 1.0

    # Ratio of expected to actual (higher = more opportunity)
    # Cap at 3x to avoid outliers dominating
    if actual_ctr <= 0:
        return 3.0

    gap_ratio = expected / actual_ctr
    return min(3.0, max(0.5, gap_ratio))


def calculate_opportunity_score(
    impressions: int,
    position: float,
    ctr: float
) -> float:
    """
    Calculate opportunity score for a keyword.

    Args:
        impressions: Total impressions
        position: Average position
        ctr: Average CTR

    Returns:
        Opportunity score (higher = better opportunity)
    """
    position_factor = get_position_factor(position)
    ctr_gap_factor = get_ctr_gap_factor(position, ctr)

    score = (impressions * position_factor * ctr_gap_factor) / 1000
    return round(score, 2)


def score_all_keywords(keywords: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Add opportunity scores to all keywords.

    Args:
        keywords: List of keyword dicts with metrics

    Returns:
        Same list with 'opportunity_score' added
    """
    for kw in keywords:
        kw['opportunity_score'] = calculate_opportunity_score(
            impressions=kw.get('total_impressions', 0),
            position=kw.get('avg_position', 100),
            ctr=kw.get('avg_ctr', 0)
        )

    return keywords
```

**Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_scoring.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add src/scoring.py tests/test_scoring.py
git commit -m "feat: add opportunity scoring for keywords"
```

---

## Task 8: Preprocessing Pipeline Integration

**Files:**
- Create: `src/preprocess.py`
- Create: `tests/test_preprocess.py`

**Step 1: Write the failing test**

```python
# tests/test_preprocess.py
import tempfile
import shutil
import os
from unittest.mock import patch, Mock
import pandas as pd


def test_preprocess_pipeline_integration():
    """Integration test for full preprocessing pipeline."""
    from src.preprocess import run_preprocessing

    temp_dir = tempfile.mkdtemp()
    try:
        # Create test CSV
        test_data = pd.DataFrame({
            'id': [1, 2, 3, 4, 5, 6],
            'analytics_type': ['page_query'] * 6,
            'device': ['NULL'] * 6,
            'clicks': [10, 5, 8, 3, 12, 7],
            'impressions': [200, 100, 150, 80, 250, 120],
            'analytics_date': ['2025-02-01'] * 6,
            'ctr': [0.05, 0.05, 0.053, 0.038, 0.048, 0.058],
            'position': [5.0, 8.0, 6.0, 15.0, 4.0, 10.0],
            'keyword': ['seo agency', 'seo services', 'seo company',
                       'web design', 'web development', 'website builder'],
            'page_id': [1] * 6,
            'page_url': ['https://example.com'] * 6,
            'page_date': ['2025-01-01'] * 6,
            'tracked_page': [0] * 6,
            'google_search_console_sites_id': [33] * 6
        })
        csv_path = os.path.join(temp_dir, 'test.csv')
        test_data.to_csv(csv_path, index=False)

        chroma_dir = os.path.join(temp_dir, 'chroma')

        # Mock external APIs
        with patch('src.preprocess.EmbeddingService') as MockEmbed, \
             patch('src.preprocess.ClusterNamer') as MockNamer:

            # Mock embedding service
            mock_embed_instance = Mock()
            mock_embed_instance.get_embeddings.return_value = [
                [0.9, 0.1, 0.0], [0.85, 0.15, 0.0], [0.88, 0.12, 0.0],  # SEO cluster
                [0.0, 0.9, 0.1], [0.0, 0.85, 0.15], [0.0, 0.88, 0.12]   # Web cluster
            ]
            MockEmbed.return_value = mock_embed_instance

            # Mock cluster namer
            mock_namer_instance = Mock()
            mock_namer_instance.name_all_clusters.return_value = {
                0: {'name': 'SEO Services', 'description': 'SEO related'},
                1: {'name': 'Web Development', 'description': 'Web related'}
            }
            MockNamer.return_value = mock_namer_instance

            result = run_preprocessing(
                csv_path=csv_path,
                chroma_dir=chroma_dir,
                voyage_api_key='test-key',
                anthropic_api_key='test-key',
                min_cluster_size=2
            )

        assert result['n_keywords'] == 6
        assert result['n_clusters'] >= 1
        assert 'cluster_names' in result

    finally:
        shutil.rmtree(temp_dir)
```

**Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_preprocess.py -v`
Expected: FAIL with "ModuleNotFoundError"

**Step 3: Write implementation**

```python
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
    # Normalize and resolve to absolute path
    normalized = os.path.normpath(os.path.abspath(path))

    # Check for path traversal attempts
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
    min_cluster_size: int = 10
) -> Dict[str, Any]:
    """
    Run the full preprocessing pipeline.

    Args:
        csv_path: Path to keyword CSV
        chroma_dir: Directory for ChromaDB
        voyage_api_key: Voyage AI API key
        anthropic_api_key: Anthropic API key
        min_cluster_size: Minimum cluster size for HDBSCAN

    Returns:
        Dict with pipeline results and stats

    Raises:
        ValueError: If paths are invalid or API keys are missing
        FileNotFoundError: If CSV file doesn't exist
    """
    # Validate inputs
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
    # Prepare metadata from dataframe
    metadata_list = df.to_dict('records')
    for m in metadata_list:
        # Remove keyword from metadata (it's stored separately)
        m.pop('keyword', None)
        # Convert lists to strings for ChromaDB
        if 'page_urls' in m:
            m['page_urls'] = str(m['page_urls'])

    store = KeywordVectorStore(persist_dir=chroma_dir)
    store.add_keywords(keywords, embeddings, metadata_list)
    logger.info(f"  Stored in ChromaDB at {chroma_dir}")

    logger.info("Step 4: Clustering keywords...")
    embeddings_array = np.array(embeddings)
    labels = cluster_keywords(embeddings_array, min_cluster_size=min_cluster_size)
    cluster_stats = get_cluster_stats(labels)
    logger.info(f"  Found {cluster_stats['n_clusters']} clusters, {cluster_stats['n_noise']} noise points")

    logger.info("Step 5: Naming clusters...")
    # Group keywords by cluster
    cluster_keywords_map = {}
    for kw, label in zip(keywords, labels):
        if label not in cluster_keywords_map:
            cluster_keywords_map[label] = []
        cluster_keywords_map[label].append(kw)

    namer = ClusterNamer(api_key=anthropic_api_key)
    cluster_names = namer.name_all_clusters(cluster_keywords_map)
    logger.info(f"  Named {len(cluster_names)} clusters")

    logger.info("Step 6: Updating ChromaDB with clusters and scores...")
    # Pre-compute keyword metrics dict for O(1) lookup (avoid N+1 queries)
    keyword_metrics = df.set_index('keyword').to_dict('index')

    # Pre-compute all opportunity scores at once
    all_scores = score_all_keywords([
        {
            'keyword': kw,
            'total_impressions': keyword_metrics[kw]['total_impressions'],
            'avg_position': keyword_metrics[kw].get('avg_position', 100),  # Default for missing
            'avg_ctr': keyword_metrics[kw]['avg_ctr']
        }
        for kw in keywords
    ])
    scores_by_keyword = {item['keyword']: item['opportunity_score'] for item in all_scores}

    # Prepare all metadata updates in batch (avoid N+1 updates)
    metadata_updates = []
    for kw, label in zip(keywords, labels):
        cluster_info = cluster_names.get(label, {'name': 'Unknown', 'description': ''})
        metadata_updates.append({
            'cluster_id': int(label),
            'cluster_name': cluster_info['name'],
            'cluster_description': cluster_info['description'],
            'opportunity_score': float(scores_by_keyword[kw])
        })

    # Single batch update for all keywords
    store.batch_update_metadata(keywords, metadata_updates)

    logger.info("Preprocessing complete!")

    return {
        'n_keywords': len(keywords),
        'n_clusters': cluster_stats['n_clusters'],
        'n_noise': cluster_stats['n_noise'],
        'cluster_stats': cluster_stats,
        'cluster_names': cluster_names,
        'chroma_dir': chroma_dir
    }


if __name__ == '__main__':
    import sys
    from dotenv import load_dotenv

    # Configure logging for CLI execution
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
    print(f"Noise points: {result['n_noise']}")
    print("\nCluster names:")
    for cid, info in result['cluster_names'].items():
        print(f"  {cid}: {info['name']}")
```

**Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_preprocess.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add src/preprocess.py tests/test_preprocess.py
git commit -m "feat: add integrated preprocessing pipeline"
```

---

## Task 9: Run Full Pipeline on Real Data

**Files:**
- Modify: `.env` (add real API keys)

**Step 1: Ensure .env has real keys**

```
VOYAGE_API_KEY=<your-voyage-api-key>
ANTHROPIC_API_KEY=<your-anthropic-api-key>
```

> **SECURITY NOTE:** Never commit real API keys to version control. Copy keys from your secure credential store to `.env` only.

**Step 2: Run preprocessing on real data**

Run: `source .venv/bin/activate && python -m src.preprocess`

Expected output:
```
Step 1: Loading and aggregating keywords...
  Loaded ~17840 unique keywords
Step 2: Generating embeddings...
  Generated ~17840 embeddings
Step 3: Storing in ChromaDB...
  Stored in ChromaDB at .chromadb
Step 4: Clustering keywords...
  Found X clusters, Y noise points
Step 5: Naming clusters...
  Named X clusters
Step 6: Updating ChromaDB with clusters and scores...
Preprocessing complete!
```

**Step 3: Verify data in ChromaDB**

Run: `python -c "from src.vector_store import KeywordVectorStore; s = KeywordVectorStore(); print(len(s.get_all_keywords()))"`

Expected: Should print ~17840

**Step 4: Commit any adjustments**

```bash
git add -A
git commit -m "chore: verified preprocessing on real data"
```

---

## Summary

After completing all tasks, you will have:

1. **Data loader** - Loads CSV, deduplicates, aggregates metrics
2. **Embedding service** - Generates Voyage AI embeddings in batches
3. **Vector store** - ChromaDB storage with metadata and search
4. **Clustering** - HDBSCAN auto-clustering
5. **Cluster namer** - Claude-powered theme naming
6. **Scoring** - Opportunity score calculation
7. **Pipeline** - Integrated preprocessing script

The ChromaDB database will be ready for the Agent phase.
