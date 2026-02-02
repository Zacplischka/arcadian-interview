"""Tests for insight schemas."""
import pytest
from pydantic import ValidationError


def test_insight_has_required_fields():
    """An insight must have observation, why_it_matters, and suggested_action."""
    from src.agent.schemas import Insight

    insight = Insight(
        observation="Keywords in positions 11-20 have high impressions but low CTR",
        why_it_matters="These are striking distance opportunities that could rank page 1 with optimization",
        suggested_action="Prioritize content updates for top 50 striking distance keywords",
        supporting_data={"keyword_count": 50, "avg_impressions": 1500}
    )

    assert insight.observation == "Keywords in positions 11-20 have high impressions but low CTR"
    assert insight.why_it_matters is not None
    assert insight.suggested_action is not None


def test_insight_rejects_empty_observation():
    """Observation cannot be empty."""
    from src.agent.schemas import Insight

    with pytest.raises(ValidationError):
        Insight(
            observation="",
            why_it_matters="Matters because reasons",
            suggested_action="Do something"
        )


def test_insight_report_contains_multiple_insights():
    """InsightReport must contain a list of insights."""
    from src.agent.schemas import Insight, InsightReport

    insights = [
        Insight(
            observation=f"Observation {i}",
            why_it_matters=f"Matters {i}",
            suggested_action=f"Action {i}"
        )
        for i in range(5)
    ]

    report = InsightReport(insights=insights, metadata={"total_keywords": 431000})
    assert len(report.insights) == 5


def test_insight_report_requires_minimum_insights():
    """InsightReport should have at least 5 insights for production use."""
    from src.agent.schemas import InsightReport, Insight

    # This should raise because we need minimum 5 insights
    with pytest.raises(ValidationError):
        InsightReport(insights=[], metadata={})
