"""Shared test fixtures for research agents."""

from __future__ import annotations

from uuid import uuid4

import pytest


@pytest.fixture(autouse=True)
def mock_env_vars(monkeypatch):
    """Set required environment variables for tests."""
    monkeypatch.setenv("SUPABASE_URL", "https://test-project.supabase.co")
    monkeypatch.setenv("SUPABASE_KEY", "test-key-for-testing-only")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")


@pytest.fixture
def sample_run_id():
    """Generate a sample run UUID."""
    return uuid4()


@pytest.fixture
def sample_template_id():
    """Generate a sample template UUID."""
    return uuid4()


@pytest.fixture
def sample_enabled_tools():
    """Sample list of enabled tools."""
    return ["tavily_search", "firecrawl_scrape"]


@pytest.fixture
def sample_instruction_prompt():
    """Sample instruction prompt."""
    return "Research the competitive landscape for AI-powered customer service solutions."
