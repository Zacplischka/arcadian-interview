"""Data collector for gathering report data from ChromaDB."""

from dataclasses import dataclass
from datetime import date
from typing import Optional
import chromadb


@dataclass
class ClusterSummary:
    """Summary statistics for a keyword cluster."""
    cluster_id: int
    cluster_name: str
    description: str
    keyword_count: int
    total_impressions: int
    total_clicks: int
    avg_position: float
    avg_ctr: float
    avg_opportunity_score: float
    top_keywords: list[str]  # top 5 by opportunity score


@dataclass
class KeywordData:
    """Individual keyword data with metrics."""
    keyword: str
    cluster_id: int
    cluster_name: str
    impressions: int
    clicks: int
    avg_position: float
    ctr: float
    opportunity_score: float
    pages: list[str]
    trend: list[dict]  # [{date, impressions, clicks, position}]


class DataCollector:
    """Collects and aggregates data from ChromaDB for report generation."""

    def __init__(self, db: chromadb.ClientAPI):
        """Initialize with ChromaDB client.

        Args:
            db: ChromaDB client instance
        """
        self.db = db
        self._keywords_collection = None
        self._clusters_collection = None

    @property
    def keywords_collection(self):
        """Lazy load keywords collection."""
        if self._keywords_collection is None:
            self._keywords_collection = self.db.get_or_create_collection("keywords")
        return self._keywords_collection

    @property
    def clusters_collection(self):
        """Lazy load clusters collection."""
        if self._clusters_collection is None:
            self._clusters_collection = self.db.get_or_create_collection("clusters")
        return self._clusters_collection

    def get_date_range(self) -> tuple[date, date]:
        """Get the date range of the data."""
        # Try to get from metadata or return defaults
        try:
            results = self.keywords_collection.get(limit=1, include=["metadatas"])
            if results and results.get("metadatas"):
                metadata = results["metadatas"][0]
                start = metadata.get("start_date", "2025-01-01")
                end = metadata.get("end_date", "2025-12-31")
                return (date.fromisoformat(start), date.fromisoformat(end))
        except Exception:
            pass
        return (date(2025, 1, 1), date(2025, 12, 31))

    def count_keywords(self) -> int:
        """Count total keyword entries."""
        return self.keywords_collection.count()

    def count_unique_keywords(self) -> int:
        """Count unique keywords."""
        results = self.keywords_collection.get(include=["metadatas"])
        if results and results.get("metadatas"):
            keywords = set()
            for meta in results["metadatas"]:
                if "keyword" in meta:
                    keywords.add(meta["keyword"])
            return len(keywords)
        return self.count_keywords()

    def count_clusters(self) -> int:
        """Count number of clusters."""
        return self.clusters_collection.count()

    def sum_impressions(self) -> int:
        """Sum total impressions across all keywords."""
        results = self.keywords_collection.get(include=["metadatas"])
        total = 0
        if results and results.get("metadatas"):
            for meta in results["metadatas"]:
                total += meta.get("impressions", 0)
        return total

    def sum_clicks(self) -> int:
        """Sum total clicks across all keywords."""
        results = self.keywords_collection.get(include=["metadatas"])
        total = 0
        if results and results.get("metadatas"):
            for meta in results["metadatas"]:
                total += meta.get("clicks", 0)
        return total

    def get_cluster_summaries(self) -> list[ClusterSummary]:
        """Get summary statistics for all clusters."""
        results = self.clusters_collection.get(include=["metadatas", "documents"])
        summaries = []

        if results and results.get("metadatas"):
            for i, meta in enumerate(results["metadatas"]):
                doc = results["documents"][i] if results.get("documents") else ""
                summaries.append(ClusterSummary(
                    cluster_id=meta.get("cluster_id", i),
                    cluster_name=meta.get("cluster_name", f"Cluster {i}"),
                    description=doc or meta.get("description", ""),
                    keyword_count=meta.get("keyword_count", 0),
                    total_impressions=meta.get("total_impressions", 0),
                    total_clicks=meta.get("total_clicks", 0),
                    avg_position=meta.get("avg_position", 0.0),
                    avg_ctr=meta.get("avg_ctr", 0.0),
                    avg_opportunity_score=meta.get("avg_opportunity_score", 0.0),
                    top_keywords=meta.get("top_keywords", [])
                ))

        # Sort by opportunity score descending
        summaries.sort(key=lambda x: x.avg_opportunity_score, reverse=True)
        return summaries

    def get_top_opportunities(self, limit: int = 50) -> list[KeywordData]:
        """Get top keywords by opportunity score."""
        return self._get_keywords_sorted_by("opportunity_score", limit)

    def get_striking_distance(self, limit: int = 30) -> list[KeywordData]:
        """Get keywords in striking distance (positions 4-20 with high impressions)."""
        results = self.keywords_collection.get(include=["metadatas"])
        keywords = []

        if results and results.get("metadatas"):
            for meta in results["metadatas"]:
                pos = meta.get("avg_position", 100)
                impressions = meta.get("impressions", 0)
                # Striking distance: position 4-20 with decent impressions
                if 4 <= pos <= 20 and impressions > 100:
                    keywords.append(self._meta_to_keyword(meta))

        # Sort by impressions descending
        keywords.sort(key=lambda x: x.impressions, reverse=True)
        return keywords[:limit]

    def get_ctr_gaps(self, limit: int = 30) -> list[KeywordData]:
        """Get keywords with underperforming CTR relative to position."""
        results = self.keywords_collection.get(include=["metadatas"])
        keywords = []

        if results and results.get("metadatas"):
            for meta in results["metadatas"]:
                pos = meta.get("avg_position", 100)
                ctr = meta.get("ctr", 0)
                impressions = meta.get("impressions", 0)

                # Calculate expected CTR based on position
                expected_ctr = self._expected_ctr_for_position(pos)

                # Only include if CTR is significantly below expected
                if ctr < expected_ctr * 0.7 and impressions > 100:
                    kw = self._meta_to_keyword(meta)
                    keywords.append(kw)

        # Sort by CTR gap (expected - actual)
        keywords.sort(
            key=lambda x: self._expected_ctr_for_position(x.avg_position) - x.ctr,
            reverse=True
        )
        return keywords[:limit]

    def _get_keywords_sorted_by(self, field: str, limit: int) -> list[KeywordData]:
        """Get keywords sorted by a specific field."""
        results = self.keywords_collection.get(include=["metadatas"])
        keywords = []

        if results and results.get("metadatas"):
            for meta in results["metadatas"]:
                keywords.append(self._meta_to_keyword(meta))

        keywords.sort(key=lambda x: getattr(x, field, 0), reverse=True)
        return keywords[:limit]

    def _meta_to_keyword(self, meta: dict) -> KeywordData:
        """Convert metadata dict to KeywordData object."""
        return KeywordData(
            keyword=meta.get("keyword", ""),
            cluster_id=meta.get("cluster_id", 0),
            cluster_name=meta.get("cluster_name", "Uncategorized"),
            impressions=meta.get("impressions", 0),
            clicks=meta.get("clicks", 0),
            avg_position=meta.get("avg_position", 0.0),
            ctr=meta.get("ctr", 0.0),
            opportunity_score=meta.get("opportunity_score", 0.0),
            pages=meta.get("pages", []),
            trend=meta.get("trend", [])
        )

    @staticmethod
    def _expected_ctr_for_position(position: float) -> float:
        """Calculate expected CTR based on position (industry benchmarks)."""
        if position <= 1:
            return 0.30
        elif position <= 3:
            return 0.15
        elif position <= 5:
            return 0.08
        elif position <= 10:
            return 0.03
        elif position <= 20:
            return 0.01
        else:
            return 0.005
