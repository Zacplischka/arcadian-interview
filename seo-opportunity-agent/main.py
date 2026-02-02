#!/usr/bin/env python3
"""
SEO Opportunity Agent - Analyzes ChromaDB keywords and ranks by opportunity.

This agent uses the Claude Agent SDK with custom MCP tools to query the keyword
database and produce actionable SEO insights.

Usage:
    python main.py [--output FILE]

Environment:
    ANTHROPIC_API_KEY: Required - Your Anthropic API key
"""

import asyncio
import argparse
import json
import sys
from pathlib import Path
from typing import Any

import chromadb
from claude_agent_sdk import (
    ClaudeSDKClient,
    ClaudeAgentOptions,
    tool,
    create_sdk_mcp_server,
    AssistantMessage,
    TextBlock,
    ToolUseBlock,
    ResultMessage,
)

# ChromaDB connection (relative to parent directory)
CHROMADB_PATH = Path(__file__).parent.parent / ".chromadb"

# Singleton pattern for ChromaDB connection
_chromadb_client = None
_collection = None


def get_collection():
    """Connect to ChromaDB and return the keywords collection (singleton).

    Uses a singleton pattern to avoid creating multiple connections,
    which is more efficient and prevents potential resource leaks.
    """
    global _chromadb_client, _collection
    if _collection is None:
        _chromadb_client = chromadb.PersistentClient(path=str(CHROMADB_PATH))
        _collection = _chromadb_client.get_collection(name="keywords")
    return _collection


# --- Custom MCP Tools ---

@tool(
    "query_all_keywords",
    "Fetch all keywords with their metrics and metadata. Returns keyword, cluster info, impressions, clicks, position, CTR, and opportunity score.",
    {"limit": int}
)
async def query_all_keywords(args: dict[str, Any]) -> dict[str, Any]:
    """Fetch all keywords up to the specified limit."""
    limit = args.get("limit", 1000)

    try:
        collection = get_collection()
        results = collection.get(limit=limit, include=["metadatas", "documents"])

        keywords = []
        for i, doc in enumerate(results.get("documents", [])):
            meta = results.get("metadatas", [])[i] if results.get("metadatas") else {}
            keywords.append({
                "keyword": doc,
                "cluster_id": meta.get("cluster_id"),
                "cluster_name": meta.get("cluster_name"),
                "impressions": meta.get("total_impressions", 0),
                "clicks": meta.get("total_clicks", 0),
                "position": round(meta.get("avg_position", 0), 1) if meta.get("avg_position") else None,
                "ctr": round(meta.get("avg_ctr", 0) * 100, 2) if meta.get("avg_ctr") else None,
                "opportunity_score": meta.get("opportunity_score", 0)
            })

        # Sort by impressions and return top entries
        keywords.sort(key=lambda x: x.get("impressions", 0), reverse=True)

        return {
            "content": [{
                "type": "text",
                "text": json.dumps({
                    "total_keywords": len(keywords),
                    "keywords": keywords[:100]  # Return first 100 for analysis
                }, indent=2)
            }]
        }
    except Exception as e:
        return {
            "content": [{"type": "text", "text": f"Error querying all keywords (limit={limit}): {type(e).__name__}: {str(e)}"}],
            "is_error": True
        }


@tool(
    "query_by_cluster",
    "Get keywords for a specific cluster by cluster_id. Useful for deep-diving into a topic area.",
    {"cluster_id": int, "limit": int}
)
async def query_by_cluster(args: dict[str, Any]) -> dict[str, Any]:
    """Fetch keywords for a specific cluster."""
    cluster_id = args.get("cluster_id", 0)
    limit = args.get("limit", 100)

    try:
        collection = get_collection()

        results = collection.get(
            where={"cluster_id": cluster_id},
            limit=limit,
            include=["metadatas", "documents"]
        )

        keywords = []
        cluster_name = None
        for i, doc in enumerate(results.get("documents", [])):
            meta = results.get("metadatas", [])[i] if results.get("metadatas") else {}
            if not cluster_name:
                cluster_name = meta.get("cluster_name", f"Cluster {cluster_id}")
            keywords.append({
                "keyword": doc,
                "impressions": meta.get("total_impressions", 0),
                "clicks": meta.get("total_clicks", 0),
                "position": round(meta.get("avg_position", 0), 1) if meta.get("avg_position") else None,
                "ctr": round(meta.get("avg_ctr", 0) * 100, 2) if meta.get("avg_ctr") else None,
                "opportunity_score": meta.get("opportunity_score", 0)
            })

        # Sort by opportunity score
        keywords.sort(key=lambda x: x.get("opportunity_score", 0), reverse=True)

        return {
            "content": [{
                "type": "text",
                "text": json.dumps({
                    "cluster_id": cluster_id,
                    "cluster_name": cluster_name,
                    "keyword_count": len(keywords),
                    "keywords": keywords
                }, indent=2)
            }]
        }
    except Exception as e:
        return {
            "content": [{"type": "text", "text": f"Error querying cluster {cluster_id}: {type(e).__name__}: {str(e)}"}],
            "is_error": True
        }


@tool(
    "query_striking_distance",
    "Find striking distance keywords - those ranking position 11-20 with good impression volume. These are quick-win opportunities to reach page 1.",
    {"min_impressions": int}
)
async def query_striking_distance(args: dict[str, Any]) -> dict[str, Any]:
    """Find striking distance keywords (position 11-20)."""
    min_impressions = args.get("min_impressions", 50)

    try:
        collection = get_collection()

        # ChromaDB doesn't support complex WHERE clauses well, so fetch all and filter
        results = collection.get(
            limit=10000,
            include=["metadatas", "documents"]
        )

        keywords = []
        for i, doc in enumerate(results.get("documents", [])):
            meta = results.get("metadatas", [])[i] if results.get("metadatas") else {}
            pos = meta.get("avg_position")
            impressions = meta.get("total_impressions", 0)

            # Filter for striking distance: position 11-20 with minimum impressions
            if pos and 11 <= pos <= 20 and impressions >= min_impressions:
                keywords.append({
                    "keyword": doc,
                    "impressions": impressions,
                    "clicks": meta.get("total_clicks", 0),
                    "position": round(pos, 1),
                    "ctr": round(meta.get("avg_ctr", 0) * 100, 2) if meta.get("avg_ctr") else None,
                    "cluster_name": meta.get("cluster_name"),
                    "opportunity_score": meta.get("opportunity_score", 0)
                })

        # Sort by impressions (higher impressions = bigger opportunity)
        keywords.sort(key=lambda x: x["impressions"], reverse=True)

        return {
            "content": [{
                "type": "text",
                "text": json.dumps({
                    "description": "Keywords in position 11-20 with potential to reach page 1",
                    "min_impressions_filter": min_impressions,
                    "total_found": len(keywords),
                    "keywords": keywords[:50]
                }, indent=2)
            }]
        }
    except Exception as e:
        return {
            "content": [{"type": "text", "text": f"Error querying striking distance (min_impressions={min_impressions}): {type(e).__name__}: {str(e)}"}],
            "is_error": True
        }


@tool(
    "query_high_opportunity",
    "Get keywords with highest opportunity scores. These are pre-calculated scores that combine position, impressions, CTR gap, and other factors.",
    {"min_score": float, "limit": int}
)
async def query_high_opportunity(args: dict[str, Any]) -> dict[str, Any]:
    """Fetch high-opportunity keywords."""
    min_score = args.get("min_score", 5.0)
    limit = args.get("limit", 50)

    try:
        collection = get_collection()

        # Fetch all and filter since ChromaDB WHERE has limitations
        results = collection.get(
            limit=10000,
            include=["metadatas", "documents"]
        )

        keywords = []
        for i, doc in enumerate(results.get("documents", [])):
            meta = results.get("metadatas", [])[i] if results.get("metadatas") else {}
            score = meta.get("opportunity_score", 0)

            if score >= min_score:
                keywords.append({
                    "keyword": doc,
                    "opportunity_score": round(score, 2),
                    "impressions": meta.get("total_impressions", 0),
                    "clicks": meta.get("total_clicks", 0),
                    "position": round(meta.get("avg_position", 0), 1) if meta.get("avg_position") else None,
                    "ctr": round(meta.get("avg_ctr", 0) * 100, 2) if meta.get("avg_ctr") else None,
                    "cluster_name": meta.get("cluster_name")
                })

        # Sort by opportunity score
        keywords.sort(key=lambda x: x["opportunity_score"], reverse=True)

        return {
            "content": [{
                "type": "text",
                "text": json.dumps({
                    "description": "Keywords ranked by opportunity score",
                    "min_score_filter": min_score,
                    "total_found": len(keywords),
                    "keywords": keywords[:limit]
                }, indent=2)
            }]
        }
    except Exception as e:
        return {
            "content": [{"type": "text", "text": f"Error querying high opportunity (min_score={min_score}, limit={limit}): {type(e).__name__}: {str(e)}"}],
            "is_error": True
        }


# --- Agent System Prompt ---

SYSTEM_PROMPT = """You are an expert SEO keyword opportunity analyst. Your task is to analyze keyword data from a ChromaDB database and produce a comprehensive opportunity report with actionable insights.

## Available Tools

Use the provided MCP tools to query the database:
- **query_all_keywords**: Get an overview of all keywords with metrics (impressions, clicks, position, CTR, opportunity score)
- **query_by_cluster**: Explore specific keyword clusters/themes
- **query_striking_distance**: Find "striking distance" keywords (position 11-20) that could reach page 1 with targeted optimization
- **query_high_opportunity**: Get the highest-scored opportunity keywords (pre-calculated composite score)

## Analysis Process

1. **Start by querying high-opportunity keywords** to understand the top prospects
2. **Query striking distance keywords** to find quick wins - these are keywords just off page 1
3. **Identify patterns** across clusters and topic areas
4. **Rank the top 30 keywords** by opportunity

## Opportunity Score Interpretation

The opportunity score is calculated based on:
- Impressions (search demand)
- Current position (room for improvement)
- CTR vs expected CTR for position (title/meta optimization potential)
- Click potential if position improved

Higher scores = bigger opportunity. Scores above 10 are excellent, 5-10 are good opportunities.

## Output Format

Your final analysis MUST be a well-formatted Markdown report with the following structure:

# SEO Keyword Opportunity Report

## Executive Summary
[2-3 sentence summary of key findings]

## Top 30 Keyword Opportunities

| Rank | Keyword | Score | Impressions | Position | CTR | Cluster | Recommendation |
|------|---------|-------|-------------|----------|-----|---------|----------------|
| 1 | keyword | 15.5 | 5000 | 8.5 | 2.5% | cluster | action |

(Include all 30 rows)

## Striking Distance Keywords (Position 11-20)

| Keyword | Position | Impressions | Potential Clicks | Recommendation |
|---------|----------|-------------|------------------|----------------|
| keyword | 12.5 | 3000 | 150 | action |

(Include top 10-15 striking distance keywords)

## Key Insights

### Insight 1: [Title]
**What:** [observation]
**Impact:** [why it matters]
**Action:** [what to do]

### Insight 2: [Title]
**What:** [observation]
**Impact:** [why it matters]
**Action:** [what to do]

(Include 3-5 insights)

Focus on actionable insights that would help a marketer prioritize their SEO efforts.
"""


async def run_agent(output_path: str = "outputs/results/opportunity_report.md"):
    """Run the SEO opportunity analysis agent."""

    # Verify ChromaDB exists
    if not CHROMADB_PATH.exists():
        print(f"Error: ChromaDB not found at {CHROMADB_PATH}")
        print("Please run the data ingestion scripts first.")
        sys.exit(1)

    # Create output directory if it doesn't exist
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    # Create MCP server with our custom tools
    chromadb_server = create_sdk_mcp_server(
        name="chromadb",
        version="1.0.0",
        tools=[
            query_all_keywords,
            query_by_cluster,
            query_striking_distance,
            query_high_opportunity
        ]
    )

    options = ClaudeAgentOptions(
        system_prompt=SYSTEM_PROMPT,
        mcp_servers={"db": chromadb_server},
        allowed_tools=[
            "mcp__db__query_all_keywords",
            "mcp__db__query_by_cluster",
            "mcp__db__query_striking_distance",
            "mcp__db__query_high_opportunity"
        ],
        permission_mode="bypassPermissions",
        max_turns=15
    )

    prompt = """Analyze the keyword database and produce an opportunity report.

Follow these steps:
1. First, query the high-opportunity keywords (min_score=5) to see the top prospects
2. Then query striking distance keywords (min_impressions=50) to find quick wins
3. Optionally query all keywords to understand the overall distribution
4. Produce your final Markdown report with:
   - Executive summary
   - Top 30 opportunities table
   - Striking distance keywords table
   - 3-5 actionable insights

Output ONLY the final Markdown report at the end - no other text after the report."""

    print("=" * 60)
    print("SEO Opportunity Analysis Agent")
    print("=" * 60)
    print(f"\nDatabase: {CHROMADB_PATH}")
    print(f"Output: {output_path}")
    print("-" * 60)

    final_text = ""

    async with ClaudeSDKClient(options=options) as client:
        await client.query(prompt)

        async for message in client.receive_response():
            if isinstance(message, AssistantMessage):
                for block in message.content:
                    if isinstance(block, TextBlock):
                        print(f"\n{block.text[:500]}..." if len(block.text) > 500 else f"\n{block.text}")
                        final_text = block.text
                    elif isinstance(block, ToolUseBlock):
                        print(f"\n[Tool] {block.name}({json.dumps(block.input)})")

            elif isinstance(message, ResultMessage):
                print("\n" + "-" * 60)
                print(f"Analysis complete!")
                if message.total_cost_usd:
                    print(f"Cost: ${message.total_cost_usd:.4f}")
                print(f"Duration: {message.duration_ms / 1000:.1f}s")

    # Save the markdown report
    if final_text:
        output.write_text(final_text)
        print(f"\nReport saved to: {output_path}")

        # Print a brief summary from the report
        print("\n" + "=" * 60)
        print("REPORT SAVED")
        print("=" * 60)

        # Extract executive summary if present
        lines = final_text.split('\n')
        in_summary = False
        summary_lines = []
        for line in lines:
            if '## Executive Summary' in line:
                in_summary = True
                continue
            if in_summary:
                if line.startswith('##'):
                    break
                if line.strip():
                    summary_lines.append(line.strip())

        if summary_lines:
            print(f"\nExecutive Summary:")
            print('\n'.join(summary_lines[:3]))

        return final_text

    return None


def main():
    parser = argparse.ArgumentParser(
        description="SEO Opportunity Agent - Analyze ChromaDB keywords and rank by opportunity"
    )
    parser.add_argument(
        "--output", "-o",
        default="outputs/results/opportunity_report.md",
        help="Output file path for the Markdown report (default: outputs/results/opportunity_report.md)"
    )
    args = parser.parse_args()

    asyncio.run(run_agent(args.output))


if __name__ == "__main__":
    main()
