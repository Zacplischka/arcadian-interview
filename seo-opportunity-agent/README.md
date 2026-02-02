# SEO Opportunity Agent

An AI-powered agent that analyzes keyword data from ChromaDB and produces actionable SEO opportunity reports.

## Overview

This agent uses the Claude Agent SDK to orchestrate analysis of keyword data stored in ChromaDB. It provides custom MCP tools for querying the database and uses Claude to identify high-value SEO opportunities.

## Features

- **Custom MCP Tools**: 4 specialized tools for querying keyword data
  - `query_all_keywords`: Overview of all keywords with metrics
  - `query_by_cluster`: Deep-dive into specific topic clusters
  - `query_striking_distance`: Find keywords close to page 1 (position 11-20)
  - `query_high_opportunity`: Get top-scored opportunity keywords

- **Intelligent Analysis**: Claude analyzes the data to identify:
  - Top 30 keyword opportunities ranked by composite score
  - Quick-win striking distance keywords
  - Actionable insights with specific recommendations

- **JSON Report Output**: Structured report ready for further processing or visualization

## Prerequisites

1. **Python 3.10+**
2. **ChromaDB database** populated with keyword data (at `../.chromadb/`)
3. **Anthropic API key** set as environment variable

## Installation

This agent uses the same virtual environment as the parent project:

```bash
# From the project root directory
cd /Users/zacharyplischka/Arcadian_tech_interview

# Activate the project virtual environment
source .venv/bin/activate

# Dependencies should already be installed, but if needed:
pip install claude-agent-sdk chromadb
```

## Configuration

Set your Anthropic API key:

```bash
export ANTHROPIC_API_KEY=your_api_key_here
```

Or copy `.env.example` to `.env` and add your key there.

## Usage

Basic usage (from project root):

```bash
source .venv/bin/activate
python seo-opportunity-agent/main.py
```

Specify output file:

```bash
python seo-opportunity-agent/main.py --output my_report.json
```

## Output Format

The agent produces a JSON report with this structure:

```json
{
    "summary": "Brief executive summary of key findings",
    "top_opportunities": [
        {
            "rank": 1,
            "keyword": "example keyword",
            "opportunity_score": 15.5,
            "impressions": 5000,
            "position": 8.5,
            "ctr": 2.5,
            "cluster": "Topic Cluster",
            "recommendation": "Specific action to take"
        }
    ],
    "striking_distance": [
        {
            "keyword": "near-page-1 keyword",
            "position": 12.5,
            "impressions": 3000,
            "potential_clicks": 150,
            "recommendation": "How to move to page 1"
        }
    ],
    "key_insights": [
        {
            "insight": "What was observed",
            "impact": "Why it matters",
            "action": "What to do about it"
        }
    ]
}
```

## How It Works

1. **Tool Definition**: Custom MCP tools are defined using the `@tool` decorator to query ChromaDB
2. **MCP Server**: Tools are packaged into an MCP server using `create_sdk_mcp_server()`
3. **Agent Configuration**: `ClaudeSDKClient` is configured with the tools and a specialized system prompt
4. **Analysis**: Claude uses the tools to query data, analyze patterns, and produce insights
5. **Report Generation**: The final JSON report is extracted and saved

## Opportunity Score

Keywords are scored based on:
- **Impressions**: Higher search demand = higher score
- **Position**: Keywords not yet on page 1 have more upside
- **CTR Gap**: If actual CTR is below expected for position, there's optimization potential
- **Click Potential**: Estimated additional clicks if position improved

Scores above 10 are excellent opportunities; 5-10 are good candidates.

## Cost

Running the agent typically costs $0.05-0.15 per analysis, depending on the number of tool calls and response length.

## Troubleshooting

**ChromaDB not found**: Ensure you've run the data ingestion scripts to populate the database at `../.chromadb/`

**API key error**: Verify `ANTHROPIC_API_KEY` is set correctly

**Import errors**: Make sure you've activated the virtual environment and installed dependencies
