"""Tests for MCP tool wrappers."""
import pytest
import json
import tempfile
import chromadb


def test_tool_wrappers_have_correct_structure():
    """MCP tool wrappers should be importable and have names/descriptions."""
    from src.agent.mcp_tools import AGENT_TOOLS
    assert len(AGENT_TOOLS) >= 6
    for tool in AGENT_TOOLS:
        assert hasattr(tool, 'name') and hasattr(tool, 'description') and hasattr(tool, 'func')


def test_tool_wrapper_returns_json_serializable():
    """Tool wrappers should return JSON-serializable results."""
    from src.agent.mcp_tools import create_tool_executor
    with tempfile.TemporaryDirectory() as tmpdir:
        client = chromadb.PersistentClient(path=tmpdir)
        collection = client.create_collection(name="keywords")
        collection.add(ids=["kw_1"], documents=["test keyword"], metadatas=[{"cluster_id": 1, "impressions": 100}])
        executor = create_tool_executor(db_path=tmpdir)
        result = executor("get_cluster_summary", {})
        json_str = json.dumps(result)
        assert json_str is not None
