"""Loader for golden scenario mock data."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID

from research_agents.core.exceptions import MockDataError

if TYPE_CHECKING:
    from research_agents.db.client import SupabaseClient

logger = logging.getLogger(__name__)

# Default filesystem location for golden scenarios (project root)
GOLDEN_SCENARIOS_DIR = Path(__file__).parent.parent.parent.parent / "golden_scenarios"


class MockDataLoader:
    """
    Loader for golden scenario mock data.

    Supports two data sources:
    1. Filesystem (golden_scenarios/ directory) - for development
    2. Database (golden_scenarios table) - for production

    Filesystem takes precedence for local development, allowing
    version-controlled test fixtures.

    Usage:
        loader = MockDataLoader()

        # Load entire scenario
        scenario = loader.load_scenario("scenario_001_competitor_research")

        # Get specific tool response
        response = loader.get_tool_response(
            scenario_id="scenario_001_competitor_research",
            tool_name="tavily_search",
            query="competitor analysis"
        )

    Directory structure expected:
        golden_scenarios/
        ├── scenario_001_competitor_research/
        │   ├── manifest.json          # Scenario metadata
        │   └── tools/
        │       ├── tavily_search.json # Mock responses
        │       └── firecrawl_scrape.json
        └── scenario_002_market_analysis/
            └── ...
    """

    def __init__(
        self,
        scenarios_dir: Path | None = None,
        db_client: SupabaseClient | None = None,
    ):
        """
        Initialize the mock data loader.

        Args:
            scenarios_dir: Path to golden scenarios directory.
                          Defaults to project root golden_scenarios/
            db_client: Optional Supabase client for database lookups
        """
        self._scenarios_dir = scenarios_dir or GOLDEN_SCENARIOS_DIR
        self._db_client = db_client
        self._cache: dict[str, dict[str, Any]] = {}

    def load_scenario(self, scenario_id: str | UUID) -> dict[str, Any]:
        """
        Load a complete golden scenario.

        Tries filesystem first, then falls back to database.
        Results are cached for efficiency.

        Args:
            scenario_id: Scenario identifier (directory name or UUID)

        Returns:
            Dict with:
                - manifest: Scenario metadata
                - tool_outputs: Dict mapping tool names to mock responses
                - expected_insights: (optional) Expected synthesis results
                - expected_findings: (optional) Expected extracted claims

        Raises:
            MockDataError: If scenario not found in filesystem or database
        """
        scenario_key = str(scenario_id)

        if scenario_key in self._cache:
            logger.debug(f"Loading scenario from cache: {scenario_key}")
            return self._cache[scenario_key]

        # Try filesystem first
        scenario = self._load_from_filesystem(scenario_key)
        if scenario:
            self._cache[scenario_key] = scenario
            logger.debug(f"Loaded scenario from filesystem: {scenario_key}")
            return scenario

        # Fall back to database
        if self._db_client:
            scenario = self._load_from_db(scenario_key)
            if scenario:
                self._cache[scenario_key] = scenario
                logger.debug(f"Loaded scenario from database: {scenario_key}")
                return scenario

        raise MockDataError(
            f"Golden scenario not found: {scenario_id}",
            scenario_id=scenario_key,
        )

    def get_tool_response(
        self,
        scenario_id: str | UUID,
        tool_name: str,
        query: str | None = None,
    ) -> dict[str, Any]:
        """
        Get mock response for a specific tool.

        Supports two response formats in the JSON file:
        1. Direct response: The entire JSON file is the response
        2. Query-specific: {"responses": {"query1": {...}, "query2": {...}}}

        Args:
            scenario_id: Scenario identifier
            tool_name: Tool to get response for (e.g., "tavily_search")
            query: Optional query for query-specific responses

        Returns:
            Mock tool output data dict

        Raises:
            MockDataError: If tool data not found in scenario
        """
        scenario = self.load_scenario(scenario_id)
        tool_outputs = scenario.get("tool_outputs", {})

        if tool_name not in tool_outputs:
            raise MockDataError(
                f"No mock data for tool '{tool_name}' in scenario '{scenario_id}'",
                scenario_id=str(scenario_id),
            )

        tool_data = tool_outputs[tool_name]

        # Support query-specific responses if available
        if isinstance(tool_data, dict) and "responses" in tool_data:
            responses = tool_data["responses"]
            if isinstance(responses, dict):
                if query and query in responses:
                    response = responses[query]
                    return dict(response) if isinstance(response, dict) else {"data": response}
                # Return first response as default if query not found
                if responses:
                    first_response = next(iter(responses.values()))
                    return (
                        dict(first_response)
                        if isinstance(first_response, dict)
                        else {"data": first_response}
                    )
            # Fall back to default if no responses
            default = tool_data.get("default", {})
            return dict(default) if isinstance(default, dict) else {}

        # Direct response format
        return dict(tool_data) if isinstance(tool_data, dict) else {"data": tool_data}

    def _load_from_filesystem(self, scenario_id: str) -> dict[str, Any] | None:
        """
        Load scenario from filesystem golden_scenarios/ directory.

        Args:
            scenario_id: Directory name under golden_scenarios/

        Returns:
            Scenario dict or None if not found
        """
        scenario_dir = self._scenarios_dir / scenario_id

        if not scenario_dir.is_dir():
            return None

        manifest_path = scenario_dir / "manifest.json"
        if not manifest_path.exists():
            logger.warning(f"Scenario directory exists but no manifest: {scenario_dir}")
            return None

        try:
            with open(manifest_path, encoding="utf-8") as f:
                manifest = json.load(f)

            # Load tool outputs from tools/ subdirectory
            tool_outputs: dict[str, Any] = {}
            tools_dir = scenario_dir / "tools"
            if tools_dir.is_dir():
                for tool_file in tools_dir.glob("*.json"):
                    tool_name = tool_file.stem
                    with open(tool_file, encoding="utf-8") as f:
                        tool_outputs[tool_name] = json.load(f)

            return {
                "manifest": manifest,
                "tool_outputs": tool_outputs,
                "expected_insights": manifest.get("expected_insights", []),
                "expected_findings": manifest.get("expected_findings", []),
            }

        except json.JSONDecodeError as e:
            raise MockDataError(
                f"Invalid JSON in scenario {scenario_id}: {e}",
                scenario_id=scenario_id,
            ) from e

    def _load_from_db(self, scenario_id: str) -> dict[str, Any] | None:
        """
        Load scenario from database (golden_scenarios table).

        Args:
            scenario_id: UUID string for database lookup

        Returns:
            Scenario dict or None if not found
        """
        if not self._db_client:
            return None

        try:
            # Assumes scenario_id is a valid UUID string
            result = (
                self._db_client.client.table("golden_scenarios")
                .select("*")
                .eq("id", scenario_id)
                .single()
                .execute()
            )

            if result.data and isinstance(result.data, dict):
                data: dict[str, Any] = result.data
                return {
                    "manifest": {
                        "name": data["name"],
                        "description": data.get("description"),
                        "input_query": data["input_query"],
                        "template_id": data.get("template_id"),
                    },
                    "tool_outputs": data.get("mock_tool_outputs", {}),
                    "expected_insights": data.get("expected_insights", []),
                    "expected_findings": data.get("expected_findings", []),
                }
        except Exception as e:
            logger.warning(f"Failed to load scenario from DB: {e}")

        return None

    def clear_cache(self) -> None:
        """Clear the scenario cache."""
        self._cache.clear()
        logger.debug("Cleared mock data cache")

    def list_filesystem_scenarios(self) -> list[str]:
        """
        List available scenarios in filesystem.

        Returns:
            List of scenario directory names that have valid manifests
        """
        if not self._scenarios_dir.is_dir():
            return []
        return [
            d.name
            for d in self._scenarios_dir.iterdir()
            if d.is_dir() and (d / "manifest.json").exists()
        ]

    def scenario_exists(self, scenario_id: str | UUID) -> bool:
        """
        Check if a scenario exists (filesystem or database).

        Args:
            scenario_id: Scenario identifier

        Returns:
            True if scenario can be loaded
        """
        try:
            self.load_scenario(scenario_id)
            return True
        except MockDataError:
            return False
