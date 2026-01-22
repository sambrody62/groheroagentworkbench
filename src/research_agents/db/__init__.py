"""Database layer for the research pipeline."""

from .client import SupabaseClient, get_db, get_db_session
from .models import (
    AgentRun,
    AgentRunCreate,
    AgentRunUpdate,
    AgentTemplate,
    AgentTemplateCreate,
    AgentTemplateUpdate,
    AtomicFinding,
    AtomicFindingBase,
    GoldenScenario,
    GoldenScenarioBase,
    SynthesizedInsight,
    SynthesizedInsightBase,
    ToolExecution,
    ToolExecutionBase,
    ToolExecutionUpdate,
)

__all__ = [
    # Client
    "SupabaseClient",
    "get_db",
    "get_db_session",
    # Models
    "AgentTemplate",
    "AgentTemplateCreate",
    "AgentTemplateUpdate",
    "AgentRun",
    "AgentRunCreate",
    "AgentRunUpdate",
    "GoldenScenario",
    "GoldenScenarioBase",
    "AtomicFinding",
    "AtomicFindingBase",
    "SynthesizedInsight",
    "SynthesizedInsightBase",
    "ToolExecution",
    "ToolExecutionBase",
    "ToolExecutionUpdate",
]
