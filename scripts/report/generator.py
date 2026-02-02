"""Report generator for keyword analysis pipeline."""

from dataclasses import dataclass, asdict
from datetime import datetime, date
from pathlib import Path
from typing import Optional
import json

import chromadb
from jinja2 import Environment, FileSystemLoader

from .data_collector import DataCollector, ClusterSummary, KeywordData


@dataclass
class Insight:
    """Agent-generated insight."""
    id: str
    title: str  # 5-10 word summary
    observation: str  # What the agent observed
    why_it_matters: str  # Business impact
    suggested_action: str  # Concrete next step
    supporting_data: dict  # Keywords, clusters, metrics referenced
    priority: str  # "high", "medium", "low"
    category: str  # "quick-win", "content-gap", "optimization", "trend", "anomaly"


@dataclass
class ReportContext:
    """Full context object passed to templates."""
    # Metadata
    generated_at: datetime
    date_range: tuple[date, date]

    # Summary stats
    total_keywords: int
    unique_keywords: int
    total_clusters: int
    total_impressions: int
    total_clicks: int

    # Core data
    clusters: list[ClusterSummary]
    top_opportunities: list[KeywordData]
    striking_distance: list[KeywordData]
    ctr_gaps: list[KeywordData]
    insights: list[Insight]

    # Recommendations
    additional_data_recommendations: list[dict]


class ReportGenerator:
    """Generates HTML report from processed data and agent insights."""

    DEFAULT_RECOMMENDATIONS = [
        {
            "source": "Google Analytics",
            "description": "Connect conversion and engagement data to understand which keywords drive business value.",
            "how_it_connects": "Match keywords to landing page conversions",
            "value_added": "ROI-based prioritization"
        },
        {
            "source": "Competitor Data",
            "description": "Overlay competitor keyword rankings to identify gaps and opportunities.",
            "how_it_connects": "Compare position and share of voice",
            "value_added": "Competitive intelligence"
        },
        {
            "source": "Content Inventory",
            "description": "Map keywords to existing content to find optimization opportunities.",
            "how_it_connects": "URL to keyword mapping",
            "value_added": "Content gap identification"
        },
        {
            "source": "Backlink Data",
            "description": "Correlate keyword rankings with link metrics to understand ranking factors.",
            "how_it_connects": "Domain authority and link velocity",
            "value_added": "Link building priorities"
        },
        {
            "source": "Google Trends",
            "description": "Add seasonality and trend data to predict future search demand.",
            "how_it_connects": "Keyword to trend topic mapping",
            "value_added": "Seasonal content planning"
        }
    ]

    def __init__(self, chromadb_path: str, output_dir: str):
        """Initialize report generator.

        Args:
            chromadb_path: Path to ChromaDB persistent storage
            output_dir: Directory to write reports to
        """
        self.db = chromadb.PersistentClient(path=chromadb_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Setup Jinja2 environment
        template_dir = Path(__file__).parent / "templates"
        self.env = Environment(
            loader=FileSystemLoader(str(template_dir)),
            autoescape=True
        )

        # Register custom filters
        self._register_filters()

    def _register_filters(self):
        """Register custom Jinja2 filters."""
        self.env.filters['format_number'] = self._format_number
        self.env.filters['format_percent'] = self._format_percent
        self.env.filters['position_tier'] = self._position_tier
        self.env.filters['round'] = round

    @staticmethod
    def _format_number(value: int | float) -> str:
        """Format large numbers with K/M suffix."""
        if value >= 1_000_000:
            return f"{value/1_000_000:.1f}M"
        if value >= 1_000:
            return f"{value/1_000:.1f}K"
        return str(int(value))

    @staticmethod
    def _format_percent(value: float) -> str:
        """Format as percentage."""
        return f"{value * 100:.1f}%"

    @staticmethod
    def _position_tier(value: float) -> str:
        """Return position tier name for CSS class."""
        if value <= 3:
            return "top3"
        if value <= 10:
            return "page1"
        if value <= 20:
            return "page2"
        return "deep"

    def generate(self, insights: list[Insight]) -> Path:
        """Generate full HTML report.

        Args:
            insights: List of Insight objects from agent phase

        Returns:
            Path to generated report file
        """
        context = self._build_context(insights)
        html = self._render(context)
        return self._write_report(html)

    def _build_context(self, insights: list[Insight]) -> ReportContext:
        """Collect all data needed for report.

        Args:
            insights: List of agent-generated insights

        Returns:
            Complete ReportContext object
        """
        collector = DataCollector(self.db)

        return ReportContext(
            generated_at=datetime.now(),
            date_range=collector.get_date_range(),
            total_keywords=collector.count_keywords(),
            unique_keywords=collector.count_unique_keywords(),
            total_clusters=collector.count_clusters(),
            total_impressions=collector.sum_impressions(),
            total_clicks=collector.sum_clicks(),
            clusters=collector.get_cluster_summaries(),
            top_opportunities=collector.get_top_opportunities(limit=50),
            striking_distance=collector.get_striking_distance(limit=30),
            ctr_gaps=collector.get_ctr_gaps(limit=30),
            insights=insights,
            additional_data_recommendations=self._get_recommendations()
        )

    def _get_recommendations(self) -> list[dict]:
        """Get data source recommendations."""
        return self.DEFAULT_RECOMMENDATIONS.copy()

    def _render(self, context: ReportContext) -> str:
        """Render Jinja2 template with context.

        Args:
            context: ReportContext object with all data

        Returns:
            Rendered HTML string
        """
        template = self.env.get_template("report.html")
        return template.render(ctx=context)

    def _write_report(self, html: str) -> Path:
        """Write report to file and update latest symlink.

        Args:
            html: Rendered HTML content

        Returns:
            Path to written report file
        """
        timestamp = datetime.now().strftime("%Y-%m-%d_%H%M")
        filename = f"report_{timestamp}.html"
        filepath = self.output_dir / filename
        filepath.write_text(html)

        # Update latest symlink
        latest = self.output_dir / "report_latest.html"
        if latest.exists() or latest.is_symlink():
            latest.unlink()
        latest.symlink_to(filename)

        return filepath

    @classmethod
    def from_json_insights(cls, chromadb_path: str, output_dir: str,
                           insights_path: str) -> Path:
        """Generate report from JSON insights file.

        Convenience method for CLI usage.

        Args:
            chromadb_path: Path to ChromaDB storage
            output_dir: Output directory for report
            insights_path: Path to JSON file with insights

        Returns:
            Path to generated report
        """
        with open(insights_path) as f:
            insights_data = json.load(f)

        insights = [Insight(**i) for i in insights_data]

        generator = cls(chromadb_path, output_dir)
        return generator.generate(insights)
