"""Tests for tools/mock_loader.py - MockDataLoader."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pytest

from research_agents.core.exceptions import MockDataError
from research_agents.tools.mock_loader import MockDataLoader


@pytest.fixture
def temp_scenarios_dir(tmp_path: Path) -> Path:
    """Create a temporary scenarios directory with test data."""
    scenarios_dir = tmp_path / "golden_scenarios"
    scenarios_dir.mkdir()

    # Create a test scenario
    scenario_dir = scenarios_dir / "test_scenario"
    scenario_dir.mkdir()

    # Create manifest
    manifest = {
        "name": "Test Scenario",
        "description": "A test scenario for unit tests",
        "input_query": "test query",
        "expected_tools": ["tool_a", "tool_b"],
    }
    (scenario_dir / "manifest.json").write_text(json.dumps(manifest))

    # Create tools directory with mock responses
    tools_dir = scenario_dir / "tools"
    tools_dir.mkdir()

    # Simple tool response
    tool_a_data = {"results": [{"title": "Result A", "score": 0.9}]}
    (tools_dir / "tool_a.json").write_text(json.dumps(tool_a_data))

    # Query-specific tool response
    tool_b_data = {
        "responses": {
            "query1": {"content": "Response to query1"},
            "query2": {"content": "Response to query2"},
        },
        "default": {"content": "Default response"},
    }
    (tools_dir / "tool_b.json").write_text(json.dumps(tool_b_data))

    return scenarios_dir


class TestMockDataLoader:
    """Tests for MockDataLoader."""

    def test_load_scenario_from_filesystem(self, temp_scenarios_dir: Path) -> None:
        """load_scenario() loads from filesystem."""
        loader = MockDataLoader(scenarios_dir=temp_scenarios_dir)
        scenario = loader.load_scenario("test_scenario")

        assert scenario["manifest"]["name"] == "Test Scenario"
        assert "tool_a" in scenario["tool_outputs"]
        assert "tool_b" in scenario["tool_outputs"]

    def test_load_scenario_caches_result(self, temp_scenarios_dir: Path) -> None:
        """load_scenario() caches loaded scenarios."""
        loader = MockDataLoader(scenarios_dir=temp_scenarios_dir)

        scenario1 = loader.load_scenario("test_scenario")
        scenario2 = loader.load_scenario("test_scenario")

        assert scenario1 is scenario2

    def test_load_scenario_not_found(self, temp_scenarios_dir: Path) -> None:
        """load_scenario() raises MockDataError for unknown scenario."""
        loader = MockDataLoader(scenarios_dir=temp_scenarios_dir)

        with pytest.raises(MockDataError, match="not found"):
            loader.load_scenario("nonexistent_scenario")

    def test_load_scenario_no_manifest(self, temp_scenarios_dir: Path) -> None:
        """load_scenario() raises MockDataError if no manifest.json."""
        # Create directory without manifest
        empty_scenario = temp_scenarios_dir / "empty_scenario"
        empty_scenario.mkdir()

        loader = MockDataLoader(scenarios_dir=temp_scenarios_dir)

        with pytest.raises(MockDataError, match="not found"):
            loader.load_scenario("empty_scenario")

    def test_load_scenario_invalid_json(self, temp_scenarios_dir: Path) -> None:
        """load_scenario() raises MockDataError for invalid JSON."""
        # Create scenario with invalid JSON
        bad_scenario = temp_scenarios_dir / "bad_json"
        bad_scenario.mkdir()
        (bad_scenario / "manifest.json").write_text("not valid json")

        loader = MockDataLoader(scenarios_dir=temp_scenarios_dir)

        with pytest.raises(MockDataError, match="Invalid JSON"):
            loader.load_scenario("bad_json")

    def test_get_tool_response_simple(self, temp_scenarios_dir: Path) -> None:
        """get_tool_response() returns simple tool response."""
        loader = MockDataLoader(scenarios_dir=temp_scenarios_dir)
        response = loader.get_tool_response("test_scenario", "tool_a")

        assert response["results"][0]["title"] == "Result A"

    def test_get_tool_response_query_specific(self, temp_scenarios_dir: Path) -> None:
        """get_tool_response() returns query-specific response."""
        loader = MockDataLoader(scenarios_dir=temp_scenarios_dir)

        response1 = loader.get_tool_response("test_scenario", "tool_b", query="query1")
        assert response1["content"] == "Response to query1"

        response2 = loader.get_tool_response("test_scenario", "tool_b", query="query2")
        assert response2["content"] == "Response to query2"

    def test_get_tool_response_query_fallback(self, temp_scenarios_dir: Path) -> None:
        """get_tool_response() falls back to first response for unknown query."""
        loader = MockDataLoader(scenarios_dir=temp_scenarios_dir)

        # Unknown query should return first available response
        response = loader.get_tool_response("test_scenario", "tool_b", query="unknown_query")
        # Returns first response in dict (order may vary)
        assert "content" in response

    def test_get_tool_response_not_found(self, temp_scenarios_dir: Path) -> None:
        """get_tool_response() raises MockDataError for unknown tool."""
        loader = MockDataLoader(scenarios_dir=temp_scenarios_dir)

        with pytest.raises(MockDataError, match="No mock data for tool"):
            loader.get_tool_response("test_scenario", "nonexistent_tool")

    def test_clear_cache(self, temp_scenarios_dir: Path) -> None:
        """clear_cache() removes cached scenarios."""
        loader = MockDataLoader(scenarios_dir=temp_scenarios_dir)

        scenario1 = loader.load_scenario("test_scenario")
        loader.clear_cache()
        scenario2 = loader.load_scenario("test_scenario")

        # After clear, new dict is returned
        assert scenario1 is not scenario2

    def test_list_filesystem_scenarios(self, temp_scenarios_dir: Path) -> None:
        """list_filesystem_scenarios() returns available scenarios."""
        loader = MockDataLoader(scenarios_dir=temp_scenarios_dir)
        scenarios = loader.list_filesystem_scenarios()

        assert "test_scenario" in scenarios

    def test_list_filesystem_scenarios_empty_dir(self, tmp_path: Path) -> None:
        """list_filesystem_scenarios() returns empty list for empty dir."""
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()

        loader = MockDataLoader(scenarios_dir=empty_dir)
        scenarios = loader.list_filesystem_scenarios()

        assert scenarios == []

    def test_list_filesystem_scenarios_nonexistent_dir(self, tmp_path: Path) -> None:
        """list_filesystem_scenarios() returns empty list for nonexistent dir."""
        loader = MockDataLoader(scenarios_dir=tmp_path / "does_not_exist")
        scenarios = loader.list_filesystem_scenarios()

        assert scenarios == []

    def test_scenario_exists(self, temp_scenarios_dir: Path) -> None:
        """scenario_exists() checks if scenario can be loaded."""
        loader = MockDataLoader(scenarios_dir=temp_scenarios_dir)

        assert loader.scenario_exists("test_scenario") is True
        assert loader.scenario_exists("nonexistent") is False

    def test_uuid_scenario_id(self, temp_scenarios_dir: Path) -> None:
        """load_scenario() accepts UUID as scenario_id."""
        loader = MockDataLoader(scenarios_dir=temp_scenarios_dir)

        # UUID that doesn't match filesystem should fail
        with pytest.raises(MockDataError):
            loader.load_scenario(uuid4())


class TestMockDataLoaderRealScenario:
    """Tests using the actual golden_scenarios directory."""

    @pytest.fixture
    def real_loader(self) -> MockDataLoader:
        """Loader using real golden_scenarios directory."""
        from research_agents.tools.mock_loader import GOLDEN_SCENARIOS_DIR

        return MockDataLoader(scenarios_dir=GOLDEN_SCENARIOS_DIR)

    def test_load_competitor_research_scenario(self, real_loader: MockDataLoader) -> None:
        """Can load the example competitor research scenario."""
        scenario = real_loader.load_scenario("scenario_001_competitor_research")

        assert scenario["manifest"]["name"] == "Competitor Research Scenario"
        assert "tavily_search" in scenario["tool_outputs"]
        assert "firecrawl_scrape" in scenario["tool_outputs"]

    def test_tavily_mock_response(self, real_loader: MockDataLoader) -> None:
        """Can get tavily_search mock response."""
        response = real_loader.get_tool_response(
            "scenario_001_competitor_research",
            "tavily_search",
        )

        assert "answer" in response
        assert "results" in response
        assert len(response["results"]) > 0

    def test_firecrawl_mock_response_url_specific(self, real_loader: MockDataLoader) -> None:
        """Can get URL-specific firecrawl_scrape response."""
        response = real_loader.get_tool_response(
            "scenario_001_competitor_research",
            "firecrawl_scrape",
            query="https://competitor-x.com/pricing",
        )

        assert response["url"] == "https://competitor-x.com/pricing"
        assert "content" in response
        assert "Pricing" in response["content"]
