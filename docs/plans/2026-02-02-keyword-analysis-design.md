# Keyword Analysis Pipeline Design

## Overview

A Python pipeline that analyzes Arcadian Digital's Google Search Console keyword data (~431k rows) to generate marketing insights using LLM and vector database technologies.

## Tech Stack

| Component | Technology |
|-----------|------------|
| Language | Python |
| Embeddings | Voyage AI |
| Vector Store | ChromaDB |
| Clustering | HDBSCAN |
| Cluster Naming | Claude API |
| Insight Generation | Claude Agent SDK |
| Report | HTML via Jinja2 |

## Pipeline Flow

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           PREPROCESSING PHASE                            │
├─────────────────────────────────────────────────────────────────────────┤
│  CSV Data → Clean/Dedupe → Voyage AI Embeddings → ChromaDB Storage      │
│                     → HDBSCAN Clustering → Opportunity Scoring          │
│                                                                          │
│  Output: ChromaDB collection with keywords, embeddings, clusters, scores │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                            AGENT PHASE                                   │
├─────────────────────────────────────────────────────────────────────────┤
│  Claude Agent SDK Agent                                                  │
│    ├── Tools that query the preprocessed data store                     │
│    ├── Reasons about patterns, anomalies, opportunities                 │
│    └── Generates structured insights                                     │
│                                                                          │
│  Output: 5+ insights (observation, why it matters, action)              │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                           REPORT PHASE                                   │
├─────────────────────────────────────────────────────────────────────────┤
│  HTML Report Generator                                                   │
│    ├── Dashboard with cluster overview + key metrics                    │
│    ├── Insight cards from agent output                                  │
│    └── Interactive keyword tables                                        │
└─────────────────────────────────────────────────────────────────────────┘
```

## Data Storage (ChromaDB)

Each keyword stored with:
- **id**: unique identifier
- **embedding**: Voyage AI vector
- **metadata**:
  - keyword text
  - cluster_id
  - cluster_name
  - total_clicks
  - total_impressions
  - avg_position
  - avg_ctr
  - opportunity_score
  - pages (list of URLs)

## Clustering Approach

**Algorithm:** HDBSCAN (density-based)

**Why HDBSCAN over K-means:**
- Automatically determines number of clusters
- Identifies outlier keywords as "noise" (useful for long-tail analysis)
- No need to specify K upfront

**Cluster Naming Process:**
1. After clustering, sample 15-20 keywords from each cluster
2. Send to Claude API with prompt requesting theme name (2-4 words) and description
3. Store name + description with cluster metadata

## Opportunity Scoring

**Formula:**
```
opportunity_score = (impressions × position_factor × ctr_gap_factor) / 1000
```

**Position Factor Scale:**
| Position | Factor | Reasoning |
|----------|--------|-----------|
| 1-3 | 0.3 | Already winning |
| 4-10 | 1.0 | Striking distance, high value |
| 11-20 | 0.8 | Page 2, worth pushing |
| 21-50 | 0.4 | Longer-term play |
| 50+ | 0.1 | Unlikely quick win |

**CTR Gap Factor:** Compare actual CTR to expected CTR for that position. Underperforming CTR = opportunity for better titles/descriptions.

## Agent Architecture

**Agent Tools:**

| Tool | Purpose |
|------|---------|
| `get_cluster_summary` | Returns overview of all keyword clusters with sizes, avg metrics |
| `get_cluster_keywords` | Drills into a specific cluster to see its keywords |
| `find_striking_distance` | Returns keywords in positions 11-20 with high impressions |
| `find_ctr_gaps` | Finds keywords where CTR is below expected for their position |
| `get_top_opportunities` | Returns highest-scored opportunity keywords |
| `compare_clusters` | Compares two clusters on key metrics |
| `get_trend_data` | Shows how a keyword/cluster performed over time |
| `search_keywords` | Semantic search across keywords |

**Agent Prompt:**
"Analyze this keyword data and generate 5+ non-obvious marketing insights. Each insight must include: what you observed, why it matters, and a suggested action."

## HTML Report Structure

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        HEADER / SUMMARY DASHBOARD                        │
│  Total keywords | Total clusters | Date range | Top opportunity score   │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│                           KEY INSIGHTS (5+)                              │
│  Insight cards with: Observation, Why it matters, Action                │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│                          CLUSTER OVERVIEW                                │
│  Sortable table: Cluster name | Size | Avg Position | Impressions | Score│
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│                        TOP OPPORTUNITIES                                 │
│  Table: Keyword | Cluster | Impressions | Position | CTR | Score        │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│                      ADDITIONAL DATA SOURCES                             │
│  Recommendations for enhancing analysis with external data               │
└─────────────────────────────────────────────────────────────────────────┘
```

> **Detailed Design:** See [Report Phase Design](./2026-02-02-report-phase-design.md) for complete implementation specifications including data structures, templates, components, and code.

## Additional Data Sources (for report)

| Data Source | How It Connects | Value Added |
|-------------|-----------------|-------------|
| Google Ads keyword data | Match by keyword text | Compare organic vs paid performance |
| Google Trends | API lookup by keyword | Identify seasonal patterns |
| Competitor ranking data | Match by keyword | Difficulty scores, content gaps |
| Conversion data (GA4) | Join on landing page URL | Know which keywords drive revenue |
| Content inventory | Match by page URL | Identify update vs create needs |

## Deliverables

1. **Python scripts** - Full pipeline from CSV to HTML report
2. **HTML report** - Dashboard, insights, tables, recommendations
3. **This design document** - Shows thinking process

## Environment Setup

Required API keys (use environment variables):
- `VOYAGE_API_KEY` - For embeddings
- `ANTHROPIC_API_KEY` - For Claude API and Agent SDK

Dependencies:
- pandas
- chromadb
- voyageai
- anthropic
- claude-agent-sdk
- hdbscan
- jinja2
