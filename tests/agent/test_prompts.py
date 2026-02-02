"""Tests for agent prompts."""
import pytest


def test_system_prompt_exists():
    """System prompt should be defined."""
    from src.agent.prompts import SYSTEM_PROMPT
    assert SYSTEM_PROMPT is not None and len(SYSTEM_PROMPT) > 100


def test_system_prompt_mentions_insight_structure():
    """System prompt should describe required insight structure."""
    from src.agent.prompts import SYSTEM_PROMPT
    assert "observation" in SYSTEM_PROMPT.lower()
    assert "why it matters" in SYSTEM_PROMPT.lower() or "why_it_matters" in SYSTEM_PROMPT.lower()
    assert "action" in SYSTEM_PROMPT.lower()


def test_system_prompt_mentions_minimum_insights():
    """System prompt should require minimum 5 insights."""
    from src.agent.prompts import SYSTEM_PROMPT
    assert "5" in SYSTEM_PROMPT or "five" in SYSTEM_PROMPT.lower()
