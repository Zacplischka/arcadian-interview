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
        metadata: List[Dict[str, Any]],
        batch_size: int = 5000
    ) -> None:
        """
        Add keywords with embeddings and metadata to the store.

        Args:
            keywords: List of keyword strings
            embeddings: List of embedding vectors
            metadata: List of metadata dicts for each keyword
            batch_size: Number of items to add per batch (ChromaDB limit ~5461)
        """
        ids = [self._generate_id(kw) for kw in keywords]

        enriched_metadata = []
        for kw, meta in zip(keywords, metadata):
            m = meta.copy()
            m['keyword'] = kw
            m = {k: v if isinstance(v, (str, int, float, bool)) else str(v)
                 for k, v in m.items()}
            enriched_metadata.append(m)

        # Add in batches to avoid ChromaDB limits
        for i in range(0, len(keywords), batch_size):
            end = min(i + batch_size, len(keywords))
            self.collection.add(
                ids=ids[i:end],
                embeddings=embeddings[i:end],
                metadatas=enriched_metadata[i:end],
                documents=keywords[i:end]
            )

    def get_all_keywords(self) -> List[Dict[str, Any]]:
        """Retrieve all keywords with their metadata."""
        results = self.collection.get(include=['metadatas', 'embeddings'])

        keywords = []
        for i, meta in enumerate(results['metadatas']):
            kw_data = meta.copy()
            if results['embeddings'] is not None and len(results['embeddings']) > 0:
                kw_data['embedding'] = results['embeddings'][i]
            keywords.append(kw_data)

        return keywords

    def search(
        self,
        query_embedding: List[float],
        n_results: int = 10
    ) -> List[Dict[str, Any]]:
        """Search for similar keywords by embedding."""
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=['metadatas', 'distances']
        )

        keywords = []
        for meta, distance in zip(results['metadatas'][0], results['distances'][0]):
            kw_data = meta.copy()
            kw_data['similarity'] = 1 - distance
            keywords.append(kw_data)

        return keywords

    def update_metadata(self, keyword: str, metadata: Dict[str, Any]) -> None:
        """Update metadata for a keyword."""
        kw_id = self._generate_id(keyword)

        existing = self.collection.get(ids=[kw_id], include=['metadatas'])
        if existing['metadatas']:
            updated = existing['metadatas'][0].copy()
            updated.update(metadata)
            updated = {k: v if isinstance(v, (str, int, float, bool)) else str(v)
                      for k, v in updated.items()}
            self.collection.update(ids=[kw_id], metadatas=[updated])

    def batch_update_metadata(
        self,
        keywords: List[str],
        metadata_list: List[Dict[str, Any]],
        batch_size: int = 5000
    ) -> None:
        """Batch update metadata for multiple keywords."""
        ids = [self._generate_id(kw) for kw in keywords]

        # Process in batches
        for i in range(0, len(keywords), batch_size):
            end = min(i + batch_size, len(keywords))
            batch_ids = ids[i:end]
            batch_metadata = metadata_list[i:end]

            existing = self.collection.get(ids=batch_ids, include=['metadatas'])

            updated_metadatas = []
            for j, (kw_id, meta, existing_meta) in enumerate(zip(batch_ids, batch_metadata, existing['metadatas'] or [{}] * len(batch_ids))):
                updated = (existing_meta or {}).copy()
                updated.update(meta)
                updated = {k: v if isinstance(v, (str, int, float, bool)) else str(v)
                          for k, v in updated.items()}
                updated_metadatas.append(updated)

            self.collection.update(ids=batch_ids, metadatas=updated_metadatas)

    def get_embeddings_array(self) -> tuple:
        """Get all embeddings as arrays for clustering."""
        results = self.collection.get(include=['metadatas', 'embeddings'])
        keywords = [m['keyword'] for m in results['metadatas']]
        embeddings = results['embeddings']
        return keywords, embeddings
