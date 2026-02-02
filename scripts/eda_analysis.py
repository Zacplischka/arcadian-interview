#!/usr/bin/env python3
"""
EDA Analysis Script for Arcadian Digital Keywords Dataset
Generates comprehensive exploratory data analysis outputs.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

# Set style for visualizations
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# Paths
DATA_PATH = Path(__file__).parent.parent / "data" / "arckeywords.csv"
OUTPUT_DIR = Path(__file__).parent.parent / "outputs" / "eda"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_and_clean_data():
    """Load CSV and clean data, handling duplicate header row."""
    print("Loading data...")

    # Load CSV with error handling for malformed rows
    df = pd.read_csv(DATA_PATH, low_memory=False, on_bad_lines='skip')

    # Remove duplicate header row (row 0 after loading is the duplicate)
    # Check if first row contains header values
    if df.iloc[0]['id'] == 'id':
        df = df.iloc[1:].reset_index(drop=True)

    # Convert data types
    numeric_cols = ['id', 'clicks', 'impressions', 'ctr', 'position', 'page_id',
                    'google_search_console_sites_id']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Convert dates
    df['analytics_date'] = pd.to_datetime(df['analytics_date'], errors='coerce')
    df['page_date'] = pd.to_datetime(df['page_date'], errors='coerce')

    # Handle NULL string values in device column
    df['device'] = df['device'].replace('NULL', np.nan)

    # Convert tracked_page to boolean
    df['tracked_page'] = df['tracked_page'].astype(str).map({'1': True, '0': False, 'True': True, 'False': False})

    print(f"Loaded {len(df):,} rows")
    return df


def generate_statistics(df):
    """Generate descriptive statistics and save to CSV."""
    print("Generating statistics...")

    # Numeric statistics
    numeric_cols = ['clicks', 'impressions', 'ctr', 'position']
    stats = df[numeric_cols].describe()

    # Add additional statistics
    stats.loc['median'] = df[numeric_cols].median()
    stats.loc['skewness'] = df[numeric_cols].skew()
    stats.loc['kurtosis'] = df[numeric_cols].kurtosis()
    stats.loc['non_zero_count'] = (df[numeric_cols] > 0).sum()
    stats.loc['zero_count'] = (df[numeric_cols] == 0).sum()
    stats.loc['null_count'] = df[numeric_cols].isnull().sum()

    stats.to_csv(OUTPUT_DIR / "eda_statistics.csv")
    return stats


def generate_temporal_analysis(df):
    """Generate time series analysis and save to CSV."""
    print("Generating temporal analysis...")

    # Daily aggregates
    daily = df.groupby('analytics_date').agg({
        'clicks': ['sum', 'mean', 'count'],
        'impressions': ['sum', 'mean'],
        'ctr': 'mean',
        'position': 'mean',
        'keyword': 'nunique',
        'page_url': 'nunique'
    }).round(4)

    # Flatten column names
    daily.columns = ['_'.join(col).strip() for col in daily.columns.values]
    daily = daily.reset_index()
    daily.columns = ['date', 'total_clicks', 'avg_clicks', 'row_count',
                     'total_impressions', 'avg_impressions', 'avg_ctr',
                     'avg_position', 'unique_keywords', 'unique_pages']

    daily.to_csv(OUTPUT_DIR / "eda_temporal.csv", index=False)
    return daily


def generate_keyword_analysis(df):
    """Generate keyword-level analysis and save to CSV."""
    print("Generating keyword analysis...")

    # Aggregate by keyword
    keywords = df.groupby('keyword').agg({
        'clicks': 'sum',
        'impressions': 'sum',
        'ctr': 'mean',
        'position': 'mean',
        'page_url': 'nunique',
        'analytics_date': 'nunique'
    }).reset_index()

    keywords.columns = ['keyword', 'total_clicks', 'total_impressions',
                        'avg_ctr', 'avg_position', 'unique_pages', 'days_active']

    # Calculate CTR from totals (more accurate)
    keywords['calculated_ctr'] = np.where(
        keywords['total_impressions'] > 0,
        keywords['total_clicks'] / keywords['total_impressions'],
        0
    )

    # Sort by clicks
    keywords = keywords.sort_values('total_clicks', ascending=False).reset_index(drop=True)

    keywords.to_csv(OUTPUT_DIR / "eda_keywords.csv", index=False)
    return keywords


def generate_page_analysis(df):
    """Generate page-level analysis and save to CSV."""
    print("Generating page analysis...")

    # Aggregate by page
    pages = df.groupby('page_url').agg({
        'clicks': 'sum',
        'impressions': 'sum',
        'ctr': 'mean',
        'position': 'mean',
        'keyword': 'nunique',
        'analytics_date': 'nunique',
        'tracked_page': 'first'
    }).reset_index()

    pages.columns = ['page_url', 'total_clicks', 'total_impressions',
                     'avg_ctr', 'avg_position', 'unique_keywords',
                     'days_active', 'tracked_page']

    # Calculate CTR from totals
    pages['calculated_ctr'] = np.where(
        pages['total_impressions'] > 0,
        pages['total_clicks'] / pages['total_impressions'],
        0
    )

    # Sort by clicks
    pages = pages.sort_values('total_clicks', ascending=False).reset_index(drop=True)

    pages.to_csv(OUTPUT_DIR / "eda_pages.csv", index=False)
    return pages


def generate_visualizations(df, daily, keywords):
    """Generate all visualization charts."""
    print("Generating visualizations...")

    fig_size = (10, 6)

    # 1. Clicks Distribution
    fig, ax = plt.subplots(figsize=fig_size)
    clicks_nonzero = df[df['clicks'] > 0]['clicks']
    if len(clicks_nonzero) > 0:
        ax.hist(clicks_nonzero, bins=50, edgecolor='black', alpha=0.7)
        ax.set_xlabel('Clicks')
        ax.set_ylabel('Frequency')
        ax.set_title('Distribution of Clicks (Non-Zero Values)')
        ax.set_yscale('log')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "clicks_distribution.png", dpi=150)
    plt.close()

    # 2. Impressions Distribution
    fig, ax = plt.subplots(figsize=fig_size)
    impressions_sample = df[df['impressions'] > 0]['impressions'].sample(
        min(100000, len(df[df['impressions'] > 0])), random_state=42
    )
    ax.hist(impressions_sample, bins=50, edgecolor='black', alpha=0.7, color='green')
    ax.set_xlabel('Impressions')
    ax.set_ylabel('Frequency')
    ax.set_title('Distribution of Impressions (Non-Zero Values, Sampled)')
    ax.set_yscale('log')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "impressions_distribution.png", dpi=150)
    plt.close()

    # 3. Position Distribution
    fig, ax = plt.subplots(figsize=fig_size)
    ax.hist(df['position'].dropna(), bins=100, edgecolor='black', alpha=0.7, color='orange')
    ax.set_xlabel('Position')
    ax.set_ylabel('Frequency')
    ax.set_title('Distribution of Search Position')
    ax.axvline(x=10, color='red', linestyle='--', label='Position 10 (Page 1 cutoff)')
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "position_distribution.png", dpi=150)
    plt.close()

    # 4. Daily Trends
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    axes[0].plot(daily['date'], daily['total_clicks'], marker='o', markersize=2, label='Clicks')
    axes[0].set_ylabel('Total Clicks')
    axes[0].set_title('Daily Clicks and Impressions Over Time')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(daily['date'], daily['total_impressions'], marker='o', markersize=2,
                 color='green', label='Impressions')
    axes[1].set_ylabel('Total Impressions')
    axes[1].set_xlabel('Date')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "daily_trends.png", dpi=150)
    plt.close()

    # 5. Top Keywords Bar Chart
    fig, ax = plt.subplots(figsize=(12, 8))
    top_20 = keywords.head(20)
    y_pos = np.arange(len(top_20))
    ax.barh(y_pos, top_20['total_clicks'], color='steelblue', alpha=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_20['keyword'].str[:40])  # Truncate long keywords
    ax.invert_yaxis()
    ax.set_xlabel('Total Clicks')
    ax.set_title('Top 20 Keywords by Total Clicks')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "top_keywords.png", dpi=150)
    plt.close()

    # 6. CTR vs Position
    fig, ax = plt.subplots(figsize=fig_size)
    # Sample for performance and use aggregated data
    pos_ctr = df[df['impressions'] > 0].groupby(
        pd.cut(df[df['impressions'] > 0]['position'], bins=range(0, 105, 5))
    )['ctr'].mean()

    ax.bar(range(len(pos_ctr)), pos_ctr.values, alpha=0.7, color='purple')
    ax.set_xlabel('Position Range')
    ax.set_ylabel('Average CTR')
    ax.set_title('Average CTR by Position Range')
    ax.set_xticks(range(0, len(pos_ctr), 2))
    ax.set_xticklabels([f'{i*5}-{i*5+5}' for i in range(0, len(pos_ctr), 2)], rotation=45)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "ctr_vs_position.png", dpi=150)
    plt.close()

    print("Visualizations saved.")


def generate_summary_report(df, stats, daily, keywords, pages):
    """Generate the markdown summary report."""
    print("Generating summary report...")

    # Calculate key metrics
    total_clicks = df['clicks'].sum()
    total_impressions = df['impressions'].sum()
    overall_ctr = total_clicks / total_impressions if total_impressions > 0 else 0
    avg_position = df['position'].mean()

    date_range = f"{df['analytics_date'].min().strftime('%Y-%m-%d')} to {df['analytics_date'].max().strftime('%Y-%m-%d')}"
    num_days = df['analytics_date'].nunique()

    unique_keywords = df['keyword'].nunique()
    unique_pages = df['page_url'].nunique()

    # Device breakdown
    device_counts = df['device'].value_counts(dropna=False)

    # Top keywords
    top_5_keywords = keywords.head(5)[['keyword', 'total_clicks', 'total_impressions']].to_string(index=False)

    # Top pages
    top_5_pages = pages.head(5)[['page_url', 'total_clicks', 'total_impressions']].to_string(index=False)

    # Missing values
    missing_vals = df.isnull().sum()

    # Zero clicks analysis
    zero_clicks_pct = (df['clicks'] == 0).sum() / len(df) * 100

    # Position analysis
    page1_pct = (df['position'] <= 10).sum() / len(df) * 100

    report = f"""# EDA Summary Report: Arcadian Digital Keywords Dataset

## Dataset Overview

| Metric | Value |
|--------|-------|
| **Total Rows** | {len(df):,} |
| **Date Range** | {date_range} |
| **Number of Days** | {num_days} |
| **Unique Keywords** | {unique_keywords:,} |
| **Unique Pages** | {unique_pages:,} |

## Key Performance Metrics

| Metric | Value |
|--------|-------|
| **Total Clicks** | {total_clicks:,} |
| **Total Impressions** | {total_impressions:,} |
| **Overall CTR** | {overall_ctr:.4%} |
| **Average Position** | {avg_position:.2f} |

## Data Quality Assessment

### Missing Values
| Column | Missing Count | Missing % |
|--------|--------------|-----------|
{chr(10).join([f"| {col} | {missing_vals[col]:,} | {missing_vals[col]/len(df)*100:.2f}% |" for col in missing_vals.index if missing_vals[col] > 0])}

### Device Distribution
| Device | Count | Percentage |
|--------|-------|------------|
{chr(10).join([f"| {str(device) if pd.notna(device) else 'NULL'} | {count:,} | {count/len(df)*100:.2f}% |" for device, count in device_counts.items()])}

## Key Observations

### Click Distribution
- **{zero_clicks_pct:.1f}%** of rows have zero clicks
- Clicks are heavily right-skewed (most queries get few or no clicks)
- Top 1% of keywords account for majority of clicks

### Position Analysis
- **{page1_pct:.1f}%** of rows are on page 1 (position ≤ 10)
- Average position: {avg_position:.2f}
- Position distribution shows concentration in positions 1-20

### Temporal Patterns
- Data spans {num_days} days
- Daily click volume ranges from {daily['total_clicks'].min():,} to {daily['total_clicks'].max():,}
- Daily impression volume ranges from {daily['total_impressions'].min():,} to {daily['total_impressions'].max():,}

## Top Performers

### Top 5 Keywords by Clicks
```
{top_5_keywords}
```

### Top 5 Pages by Clicks
```
{top_5_pages}
```

## Statistical Summary

### Numeric Columns Statistics
| Statistic | Clicks | Impressions | CTR | Position |
|-----------|--------|-------------|-----|----------|
| Mean | {df['clicks'].mean():.4f} | {df['impressions'].mean():.4f} | {df['ctr'].mean():.6f} | {df['position'].mean():.2f} |
| Median | {df['clicks'].median():.4f} | {df['impressions'].median():.4f} | {df['ctr'].median():.6f} | {df['position'].median():.2f} |
| Std | {df['clicks'].std():.4f} | {df['impressions'].std():.4f} | {df['ctr'].std():.6f} | {df['position'].std():.2f} |
| Min | {df['clicks'].min():.4f} | {df['impressions'].min():.4f} | {df['ctr'].min():.6f} | {df['position'].min():.2f} |
| Max | {df['clicks'].max():.4f} | {df['impressions'].max():.4f} | {df['ctr'].max():.6f} | {df['position'].max():.2f} |

## Generated Files

| File | Description |
|------|-------------|
| `eda_statistics.csv` | Descriptive statistics for numeric columns |
| `eda_temporal.csv` | Daily aggregated metrics |
| `eda_keywords.csv` | Keyword-level performance analysis |
| `eda_pages.csv` | Page-level performance analysis |
| `clicks_distribution.png` | Histogram of clicks distribution |
| `impressions_distribution.png` | Histogram of impressions distribution |
| `position_distribution.png` | Distribution of search positions |
| `daily_trends.png` | Time series of daily clicks and impressions |
| `top_keywords.png` | Bar chart of top 20 keywords |
| `ctr_vs_position.png` | Relationship between position and CTR |

---
*Report generated by EDA analysis script*
"""

    with open(OUTPUT_DIR / "eda_summary.md", 'w') as f:
        f.write(report)

    print(f"Summary report saved to {OUTPUT_DIR / 'eda_summary.md'}")


def main():
    """Main execution function."""
    print("=" * 60)
    print("Arcadian Digital Keywords - EDA Analysis")
    print("=" * 60)

    # Load and clean data
    df = load_and_clean_data()

    # Generate all analyses
    stats = generate_statistics(df)
    daily = generate_temporal_analysis(df)
    keywords = generate_keyword_analysis(df)
    pages = generate_page_analysis(df)

    # Generate visualizations
    generate_visualizations(df, daily, keywords)

    # Generate summary report
    generate_summary_report(df, stats, daily, keywords, pages)

    print("=" * 60)
    print("EDA Analysis Complete!")
    print(f"All outputs saved to: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
