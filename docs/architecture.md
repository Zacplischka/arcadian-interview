# Keyword Analysis Pipeline - Architecture

## Overview

A Python-based pipeline that transforms raw Google Search Console (GSC) keyword data into clustered, scored, and queryable insights stored in a vector database.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           KEYWORD ANALYSIS PIPELINE                          │
└─────────────────────────────────────────────────────────────────────────────┘

┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
│   CSV    │───▶│  Voyage  │───▶│ ChromaDB │───▶│  KMeans  │───▶│  Claude  │
│   Data   │    │    AI    │    │  Vector  │    │Clustering│    │    AI    │
│          │    │Embeddings│    │   Store  │    │          │    │  Naming  │
└──────────┘    └──────────┘    └──────────┘    └──────────┘    └──────────┘
     │                                                               │
     │                                                               │
     ▼                                                               ▼
┌──────────┐                                                   ┌──────────┐
│  Metrics │──────────────────────────────────────────────────▶│  Scoring │
│ (clicks, │                                                   │          │
│position) │                                                   └──────────┘
└──────────┘                                                         │
                                                                     ▼
                                                               ┌──────────┐
                                                               │  Query   │
                                                               │   CLI    │
                                                               └──────────┘

Flow: CSV → Embeddings → Store → Cluster → Name → Score → Query
```

## Data Flow

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              PREPROCESSING PIPELINE                          │
│                                (src/preprocess.py)                           │
└─────────────────────────────────────────────────────────────────────────────┘

Step 1: DATA LOADING
┌─────────────────┐
│ data/           │     src/data_loader.py
│ arckeywords.csv │────────────────────────▶ load_and_aggregate_keywords()
│ (80MB, 174K+    │                          • Read CSV
│  rows)          │                          • Remove duplicate headers
└─────────────────┘                          • Aggregate by keyword
                                             • Calculate: total_clicks,
                                               total_impressions, avg_position,
                                               avg_ctr, date_range
                                                        │
                                                        ▼
                                             ┌─────────────────────┐
                                             │ 17,845 unique       │
                                             │ keywords + metrics  │
                                             └─────────────────────┘
                                                        │
Step 2: EMBEDDING GENERATION                            │
                                                        ▼
                                    src/embedding_service.py
┌─────────────────┐                ┌─────────────────────────────┐
│   Voyage AI     │◀───────────────│ EmbeddingService            │
│   API           │                │ • Batch size: 128           │
│   (voyage-3)    │────────────────│ • Retry with backoff        │
└─────────────────┘                │ • Input type: "query"       │
                                   └─────────────────────────────┘
                                                        │
                                                        ▼
                                             ┌─────────────────────┐
                                             │ 17,845 vectors      │
                                             │ (1024 dimensions)   │
                                             └─────────────────────┘
                                                        │
Step 3: VECTOR STORAGE                                  │
                                                        ▼
                                    src/vector_store.py
┌─────────────────┐                ┌─────────────────────────────┐
│   .chromadb/    │◀───────────────│ KeywordVectorStore          │
│   (SQLite +     │                │ • Cosine similarity         │
│    HNSW index)  │                │ • Batch add (5000/batch)    │
└─────────────────┘                │ • SHA256 ID generation      │
                                   └─────────────────────────────┘
                                                        │
Step 4: CLUSTERING                                      │
                                                        ▼
                                    src/clustering.py
                                   ┌─────────────────────────────┐
                                   │ cluster_keywords_kmeans()   │
                                   │ • n_clusters: 50            │
                                   │ • Fast: ~5 seconds          │
                                   └─────────────────────────────┘
                                                        │
                                                        ▼
                                             ┌─────────────────────┐
                                             │ 50 clusters         │
                                             │ (67-936 keywords)   │
                                             └─────────────────────┘
                                                        │
Step 5: CLUSTER NAMING                                  │
                                                        ▼
                                    src/cluster_namer.py
┌─────────────────┐                ┌─────────────────────────────┐
│  Anthropic API  │◀───────────────│ ClusterNamer                │
│  (Claude)       │                │ • Sample 15 keywords/cluster│
│                 │────────────────│ • Generate name + description│
└─────────────────┘                │ • Sanitize inputs           │
                                   └─────────────────────────────┘
                                                        │
                                                        ▼
                                             ┌─────────────────────┐
                                             │ Cluster names:      │
                                             │ "Google Ads Mgmt"   │
                                             │ "SEO Services"      │
                                             │ "AI Implementation" │
                                             └─────────────────────┘
                                                        │
Step 6: OPPORTUNITY SCORING                             │
                                                        ▼
                                    src/scoring.py
                                   ┌─────────────────────────────┐
                                   │ calculate_opportunity_score()│
                                   │                             │
                                   │ Score = (impressions ×      │
                                   │          position_factor ×  │
                                   │          ctr_gap_factor)    │
                                   │          / 1000             │
                                   │                             │
                                   │ Position factors:           │
                                   │ • 1-3: 0.3 (already winning)│
                                   │ • 4-10: 1.0 (striking dist) │
                                   │ • 11-20: 0.8 (page 2)       │
                                   │ • 21-50: 0.4 (long-term)    │
                                   │ • 50+: 0.1 (too far)        │
                                   └─────────────────────────────┘
                                                        │
Step 7: METADATA UPDATE                                 │
                                                        ▼
                                   ┌─────────────────────────────┐
                                   │ ChromaDB updated with:      │
                                   │ • cluster_id                │
                                   │ • cluster_name              │
                                   │ • cluster_description       │
                                   │ • opportunity_score         │
                                   └─────────────────────────────┘
```

## Component Details

### Core Modules (`src/`)

| Module | Purpose | Key Functions |
|--------|---------|---------------|
| `data_loader.py` | Load and aggregate CSV data | `load_and_aggregate_keywords()` |
| `embedding_service.py` | Generate Voyage AI embeddings | `EmbeddingService.get_embeddings()` |
| `vector_store.py` | ChromaDB operations | `add_keywords()`, `search()`, `get_all_keywords()` |
| `clustering.py` | KMeans/HDBSCAN clustering | `cluster_keywords_kmeans()`, `cluster_keywords()` |
| `cluster_namer.py` | Claude-powered naming | `ClusterNamer.name_all_clusters()` |
| `scoring.py` | Opportunity scoring | `calculate_opportunity_score()` |
| `preprocess.py` | Pipeline orchestration | `run_preprocessing()` |

### Scripts (`scripts/`)

| Script | Purpose |
|--------|---------|
| `query.py` | CLI tool for querying ChromaDB |
| `generate_report.py` | Generate HTML reports |
| `analyze_chromadb.py` | Debug/analyze vector store |

### Data Stores

```
.chromadb/
├── chroma.sqlite3          # Metadata + document storage
└── {collection-uuid}/      # HNSW vector index
    └── index/
```

### External APIs

| API | Purpose | Model |
|-----|---------|-------|
| Voyage AI | Embeddings | `voyage-3` (1024 dims) |
| Anthropic | Cluster naming | `claude-sonnet-4-20250514` |

## Query Interface

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              QUERY CLI                                       │
│                           (scripts/query.py)                                 │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────┐
│ python query.py │
│   clusters      │─────▶ List all 50 clusters with keyword counts
│   cluster NAME  │─────▶ Show keywords in cluster, sorted by opportunity
│   top -n 20     │─────▶ Top opportunity keywords across all clusters
│   search QUERY  │─────▶ Semantic search using Voyage embeddings
│   find KEYWORD  │─────▶ Find specific keyword with full metadata
└─────────────────┘
                            │
                            ▼
                    ┌───────────────┐
                    │   ChromaDB    │
                    │               │
                    │ • 17,845 docs │
                    │ • 50 clusters │
                    │ • Cosine sim  │
                    └───────────────┘
```

## Data Schema

### Keyword Document (in ChromaDB)

```json
{
  "keyword": "google ads agency melbourne",
  "cluster_id": 20,
  "cluster_name": "Google Ads Management",
  "cluster_description": "Keywords related to Google Ads services...",
  "opportunity_score": 27.75,
  "total_clicks": 245,
  "total_impressions": 8920,
  "avg_position": 5.2,
  "avg_ctr": 0.027,
  "page_urls": "['https://...']",
  "date_range": "2025-01-01 to 2025-02-01",
  "record_count": 31
}
```

## File Structure

```
Arcadian_tech_interview/
├── src/                    # Core pipeline modules
│   ├── __init__.py
│   ├── data_loader.py      # CSV loading & aggregation
│   ├── embedding_service.py # Voyage AI embeddings
│   ├── vector_store.py     # ChromaDB operations
│   ├── clustering.py       # KMeans/HDBSCAN
│   ├── cluster_namer.py    # Claude naming
│   ├── scoring.py          # Opportunity scoring
│   └── preprocess.py       # Pipeline orchestration
│
├── scripts/                # CLI tools
│   ├── query.py            # Query ChromaDB
│   ├── generate_report.py  # HTML reports
│   └── report/             # Report generation
│       ├── data_collector.py
│       └── generator.py
│
├── tests/                  # Test suite
│   ├── test_*.py           # Unit tests
│   └── agent/              # Agent tests
│
├── data/                   # Input data
│   └── arckeywords.csv     # Raw GSC export
│
├── .chromadb/              # Vector database
├── .env                    # API keys
└── requirements.txt        # Dependencies
```

## Running the Pipeline

```bash
# 1. Setup
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure API keys in .env
VOYAGE_API_KEY=your-key
ANTHROPIC_API_KEY=your-key

# 3. Run preprocessing
python -m src.preprocess

# 4. Query results
python scripts/query.py clusters
python scripts/query.py top -n 10
python scripts/query.py search "SEO services"
```
