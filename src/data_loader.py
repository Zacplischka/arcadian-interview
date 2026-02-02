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
    # Load CSV, skip malformed rows
    df = pd.read_csv(csv_path, on_bad_lines='skip')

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
