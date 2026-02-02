# tests/test_embedding_service.py
import pytest
from unittest.mock import Mock, patch
from src.embedding_service import EmbeddingService, EmbeddingServiceError


def test_embedding_service_batches_keywords():
    """Should batch keywords to avoid API limits."""
    service = EmbeddingService(api_key="test-key", batch_size=2)

    with patch.object(service, '_call_voyage_api') as mock_api:
        # Return different sized responses for each batch
        mock_api.side_effect = [
            [[0.1, 0.2], [0.3, 0.4]],  # First batch of 2
            [[0.5, 0.6]]               # Second batch of 1
        ]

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
