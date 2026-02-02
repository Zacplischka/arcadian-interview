# SEO Keyword Opportunity Analysis Pipeline

A Python-based pipeline that analyzes digital marketing keywords using vector embeddings, clustering, and an AI agent to generate actionable SEO insights.

## Project Overview

This project analyzes **17,845 unique keywords** from Arcadian's 2025 Google Search Console data. The pipeline:

1. Stores keyword embeddings in ChromaDB (pre-computed)
2. Clusters keywords into 50 semantic groups using KMeans
3. Names each cluster using Claude AI
4. Calculates opportunity scores based on position, impressions, and CTR
5. Generates an actionable report via an AI agent

## Quick Start

### Prerequisites
- Python 3.10+
- Anthropic API key

### Setup

```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY
```

### Run the Pipeline

**Fastest option** (uses pre-computed embeddings, skips preprocessing):
```bash
python run_pipeline.py --skip-preprocess
```

This runs just the AI agent to generate the report using the existing ChromaDB data.

**Full pipeline** (re-clusters, re-names, re-scores):
```bash
python run_pipeline.py
```

Output is saved to: `outputs/results/opportunity_report.md`

## Project Structure

```
.
├── run_pipeline.py              # Main entry point - unified CLI
├── data/
│   └── arckeywords.csv          # Source keyword data (GSC export)
├── src/
│   ├── data_loader.py           # CSV loading and aggregation
│   ├── embedding_service.py     # Voyage AI embedding generation
│   ├── vector_store.py          # ChromaDB interface
│   ├── clustering.py            # KMeans clustering
│   ├── cluster_namer.py         # Claude API for naming clusters
│   ├── scoring.py               # Opportunity score calculation
│   └── preprocess.py            # Full preprocessing pipeline
├── seo-opportunity-agent/
│   └── main.py                  # AI agent for report generation
├── .chromadb/                   # Pre-populated vector database
├── outputs/
│   └── results/                 # Generated reports
└── requirements.txt
```

## How It Works

### 1. Data Loading (`src/data_loader.py`)
Loads the CSV and aggregates metrics by unique keyword:
- Total clicks and impressions
- Average position and CTR
- Associated page URLs

### 2. Vector Embeddings (Pre-computed)
Keywords were embedded using **Voyage AI** (`voyage-3-lite` model) and stored in ChromaDB. The `.chromadb/` directory contains **17,845 keyword embeddings** ready to use.

> **Note:** Embeddings are already computed. You do NOT need a `VOYAGE_API_KEY` to run the pipeline.

### 3. Clustering (`src/clustering.py`)
Uses **KMeans** to group keywords into 50 semantic clusters based on embedding similarity.

### 4. Cluster Naming (`src/cluster_namer.py`)
Each cluster is named by Claude (Sonnet model):
- Samples 15 keywords from the cluster
- Asks Claude to identify the marketing theme
- Returns a name and description (e.g., "Brand Awareness", "Product Comparisons")

### 5. Opportunity Scoring (`src/scoring.py`)
Calculates a composite score based on:
- **Impressions**: Higher = more search demand
- **Position**: 4-20 gets highest weight (striking distance)
- **CTR Gap**: Below expected CTR = optimization opportunity

### 6. Report Generation (`seo-opportunity-agent/main.py`)
An AI agent queries ChromaDB and produces a markdown report with:
- Executive summary
- Top 30 keyword opportunities
- Striking distance keywords (position 11-20)
- Actionable insights

## CLI Options

```bash
python run_pipeline.py [OPTIONS]

Options:
  --csv PATH           Input CSV file (default: data/arckeywords.csv)
  --output, -o PATH    Output report path (default: outputs/results/opportunity_report.md)
  --skip-preprocess    Skip preprocessing, run agent only (fastest)
  --skip-agent         Skip agent, run preprocessing only
```

## What Each Run Mode Does

| Mode | Embeddings | Clustering | Scoring | Agent Report |
|------|------------|------------|---------|--------------|
| `run_pipeline.py` | Reused | Re-run | Re-run | Generated |
| `--skip-preprocess` | Reused | Skip | Skip | Generated |
| `--skip-agent` | Reused | Re-run | Re-run | Skip |

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `ANTHROPIC_API_KEY` | Yes | For cluster naming and agent |
| `VOYAGE_API_KEY` | No | Only needed if regenerating embeddings |

## ChromaDB Details

The vector database (`.chromadb/`) contains:
- **Collection**: `keywords`
- **Records**: 17,845 keywords
- **Embedding model**: Voyage AI `voyage-3-lite` (1024 dimensions)
- **ID scheme**: SHA256 hash of keyword text

Each record stores:
- Keyword text
- Embedding vector
- Metrics (impressions, clicks, position, CTR)
- Cluster assignment and name
- Opportunity score

## API Costs

Running the full pipeline consumes API credits:
- **Cluster naming**: ~50 Claude API calls (one per cluster)
- **Agent report**: ~5-15 Claude API calls

Using `--skip-preprocess` only runs the agent (~5-15 calls).

## Extending with Additional Data Sources

The current pipeline uses only Google Search Console (GSC) data, which provides search performance metrics. Connecting additional data sources would significantly enhance the actionability and accuracy of the opportunity analysis.

### 1. Google Analytics 4 (GA4) — Post-Click Behavior

**What it provides:** Conversion rates, revenue, bounce rates, engagement time, goal completions per landing page.

**How to connect:**
- Export GA4 data via the [Google Analytics Data API](https://developers.google.com/analytics/devguides/reporting/data/v1) or BigQuery export
- Join on `page_url` (GSC) → `landing_page` (GA4)
- Add a CSV like `data/ga4_pages.csv` with columns: `page_url`, `sessions`, `conversions`, `revenue`, `bounce_rate`, `avg_engagement_time`

**Enhanced scoring formula:**
```python
# Current: opportunity_score = (impressions * position_factor * ctr_gap_factor) / 1000
# Enhanced: multiply by conversion_rate_factor
conversion_factor = page_conversion_rate / site_avg_conversion_rate
opportunity_score *= conversion_factor
```

**Impact:** Prioritizes keywords that drive actual business outcomes, not just traffic. A keyword with 1,000 impressions and 5% conversion rate becomes more valuable than one with 5,000 impressions and 0.1% conversion.

---

### 2. Third-Party Keyword Tools (Ahrefs, SEMrush, Moz) — Competitive Intelligence

**What it provides:** Keyword difficulty scores, competitor rankings, search volume estimates, SERP features, backlink requirements.

**How to connect:**
- Export keyword data from Ahrefs/SEMrush API or CSV exports
- Join on `keyword` (exact match) or use fuzzy matching for variations
- Add a CSV like `data/keyword_difficulty.csv` with columns: `keyword`, `difficulty_score`, `monthly_volume`, `cpc`, `serp_features`, `top_competitor_domain`

**Enhanced scoring formula:**
```python
# Adjust opportunity by difficulty (lower difficulty = easier win)
difficulty_factor = 1 - (difficulty_score / 100)  # 0-1 scale
opportunity_score *= (0.5 + 0.5 * difficulty_factor)  # Never fully zero out
```

**Impact:** Avoids recommending keywords where competitors have insurmountable advantages (10,000+ backlinks, high authority domains). Surfaces "hidden gem" keywords with low competition.

---

### 3. Content Inventory / CMS Data — Content Gap Analysis

**What it provides:** Existing page metadata, word count, publish dates, content types, internal link counts, last updated dates.

**How to connect:**
- Export from CMS (WordPress, Contentful, etc.) or crawl with Screaming Frog
- Join on `page_url`
- Add a CSV like `data/content_inventory.csv` with columns: `page_url`, `title`, `word_count`, `publish_date`, `last_updated`, `internal_links_in`, `content_type`

**New analysis capabilities:**
- **Content freshness:** Flag pages ranking for high-opportunity keywords that haven't been updated in 12+ months
- **Thin content:** Identify pages with <500 words that could be expanded
- **Internal linking:** Find high-opportunity pages with low internal link counts

**Impact:** Turns keyword opportunities into specific content actions ("Update /blog/seo-guide — 800 words, last updated 2022, add 3 internal links").

---

### 4. Backlink Data — Authority Analysis

**What it provides:** Domain rating, page authority, referring domains, anchor text distribution.

**How to connect:**
- Export from Ahrefs, Moz, or Majestic
- Join on `page_url` or `domain`
- Add columns like `page_authority`, `referring_domains`, `domain_rating`

**Enhanced analysis:**
```python
# Pages with low authority but high-opportunity keywords = link building targets
link_gap_score = opportunity_score * (1 - page_authority / 100)
```

**Impact:** Identifies which opportunities require content optimization vs. link building vs. both.

---

### 5. Historical Ranking Data — Trend Analysis

**What it provides:** Position changes over time, volatility, seasonal patterns.

**How to connect:**
- Store weekly GSC snapshots in a time-series format
- Add columns: `position_30d_ago`, `position_90d_ago`, `position_trend` (rising/falling/stable)

**New analysis:**
- **Rising keywords:** Keywords improving without intervention (double down)
- **Declining keywords:** Keywords losing position (urgent action needed)
- **Seasonal patterns:** Identify keywords with predictable traffic spikes

**Impact:** Adds urgency and timing to recommendations. "This keyword dropped from position 8→15 in the last 30 days" is more actionable than a static snapshot.

---

### 6. SERP Feature Data — Opportunity Type Classification

**What it provides:** Which SERP features appear for each keyword (featured snippets, People Also Ask, local packs, images, videos).

**How to connect:**
- Use SEMrush/Ahrefs SERP feature exports or scrape with a tool like SerpApi
- Add columns: `has_featured_snippet`, `has_paa`, `has_local_pack`, `has_video_carousel`

**New analysis:**
- **Featured snippet opportunities:** Keywords where you rank 2-10 and a featured snippet exists
- **Video opportunities:** Keywords with video carousels where you have no video content
- **Local opportunities:** Keywords with local packs relevant to your business locations

**Impact:** Shifts recommendations from generic "improve ranking" to specific tactics like "Create a definition paragraph for featured snippet" or "Add video content."

---

### Implementation Roadmap

| Priority | Data Source | Effort | Impact |
|----------|-------------|--------|--------|
| 1 | GA4 Conversions | Medium | Very High — Ties SEO to business outcomes |
| 2 | Keyword Difficulty | Low | High — Filters out unwinnable keywords |
| 3 | Content Inventory | Low | High — Enables specific content actions |
| 4 | Historical Rankings | Medium | Medium — Adds trend context |
| 5 | Backlink Data | Medium | Medium — Clarifies link building needs |
| 6 | SERP Features | High | Medium — Enables advanced tactics |

### Data Schema for Integration

To add a new data source, create a loader in `src/` following this pattern:

```python
# src/ga4_loader.py
def load_ga4_data(csv_path: str) -> pd.DataFrame:
    """Load GA4 page-level metrics."""
    df = pd.read_csv(csv_path)
    # Normalize page_url to match GSC format
    df['page_url'] = df['landing_page'].str.rstrip('/')
    return df

def merge_with_keywords(keywords_df: pd.DataFrame, ga4_df: pd.DataFrame) -> pd.DataFrame:
    """Merge GA4 data with keyword data on page_url."""
    return keywords_df.merge(ga4_df, on='page_url', how='left')
```

Then update `src/scoring.py` to incorporate the new metrics into the opportunity score calculation.

## Sample Output

The generated report includes:

```markdown
# SEO Keyword Opportunity Report

## Executive Summary
Analysis of 17,845 keywords across 50 clusters...

## Top 30 Keyword Opportunities
| Rank | Keyword | Score | Impressions | Position | Cluster |
|------|---------|-------|-------------|----------|---------|
| 1    | ...     | 15.5  | 5000        | 8.5      | ...     |

## Striking Distance Keywords
Keywords ranking 11-20 with high impression volume...

## Key Insights
### Insight 1: ...
```
