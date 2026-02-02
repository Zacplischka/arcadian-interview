#!/usr/bin/env python3
"""Entry point for generating keyword analysis reports.

Usage:
    python scripts/generate_report.py --db ./data/chromadb --insights insights.json --output ./outputs
"""

import argparse
import json
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.report.generator import ReportGenerator, Insight


def main():
    """Main entry point for report generation."""
    parser = argparse.ArgumentParser(
        description="Generate HTML report from keyword analysis data"
    )
    parser.add_argument(
        "--db",
        default="./data/chromadb",
        help="Path to ChromaDB persistent storage (default: ./data/chromadb)"
    )
    parser.add_argument(
        "--insights",
        required=True,
        help="Path to JSON file containing agent-generated insights"
    )
    parser.add_argument(
        "--output",
        default="./outputs",
        help="Output directory for generated reports (default: ./outputs)"
    )
    args = parser.parse_args()

    # Validate inputs
    insights_path = Path(args.insights)
    if not insights_path.exists():
        print(f"Error: Insights file not found: {insights_path}", file=sys.stderr)
        sys.exit(1)

    db_path = Path(args.db)
    if not db_path.exists():
        print(f"Warning: ChromaDB path does not exist, will be created: {db_path}")

    # Load insights from agent output
    print(f"Loading insights from: {insights_path}")
    with open(insights_path) as f:
        insights_data = json.load(f)

    # Handle both list and dict formats
    if isinstance(insights_data, dict):
        insights_data = insights_data.get("insights", [])

    insights = []
    for i, item in enumerate(insights_data):
        # Ensure required fields have defaults
        insight = Insight(
            id=item.get("id", f"insight_{i}"),
            title=item.get("title", "Untitled Insight"),
            observation=item.get("observation", ""),
            why_it_matters=item.get("why_it_matters", ""),
            suggested_action=item.get("suggested_action", ""),
            supporting_data=item.get("supporting_data", {}),
            priority=item.get("priority", "medium"),
            category=item.get("category", "optimization")
        )
        insights.append(insight)

    print(f"Loaded {len(insights)} insights")

    # Generate report
    print(f"Generating report from ChromaDB: {db_path}")
    generator = ReportGenerator(str(db_path), args.output)
    report_path = generator.generate(insights)

    print(f"Report generated: {report_path}")
    print(f"Latest report symlink: {Path(args.output) / 'report_latest.html'}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
