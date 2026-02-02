"""Tests for agent runner."""
import pytest


def test_parse_agent_output_extracts_json():
    """parse_agent_output should extract JSON from agent response."""
    from src.agent.runner import parse_agent_output
    raw_output = '''Let me analyze this data...

```json
{
  "insights": [
    {
      "observation": "Test observation",
      "why_it_matters": "Test importance",
      "suggested_action": "Test action"
    }
  ],
  "metadata": {}
}
```

I hope this helps!'''
    result = parse_agent_output(raw_output)
    assert "insights" in result and len(result["insights"]) == 1


def test_parse_agent_output_handles_raw_json():
    """parse_agent_output should handle raw JSON without code blocks."""
    from src.agent.runner import parse_agent_output
    import json
    raw_json = json.dumps({
        "insights": [{"observation": "Test", "why_it_matters": "Test", "suggested_action": "Test"}],
        "metadata": {}
    })
    result = parse_agent_output(raw_json)
    assert "insights" in result
