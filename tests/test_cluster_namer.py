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

        call_args = mock_claude.call_args[0][0]
        assert len(call_args) == 3
