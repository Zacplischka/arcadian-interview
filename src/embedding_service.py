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
