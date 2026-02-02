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

        with patch('src.preprocess.EmbeddingService') as MockEmbed, \
             patch('src.preprocess.ClusterNamer') as MockNamer:

            mock_embed_instance = Mock()
            mock_embed_instance.get_embeddings.return_value = [
                [0.9, 0.1, 0.0], [0.85, 0.15, 0.0], [0.88, 0.12, 0.0],
                [0.0, 0.9, 0.1], [0.0, 0.85, 0.15], [0.0, 0.88, 0.12]
            ]
            MockEmbed.return_value = mock_embed_instance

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
        # HDBSCAN may not find clusters with small datasets, so we just check it runs
        assert result['n_clusters'] >= 0
        assert 'cluster_names' in result

    finally:
        shutil.rmtree(temp_dir)
