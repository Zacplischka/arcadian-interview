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
