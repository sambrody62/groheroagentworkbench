"""Base protocol for NLP analysis providers."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, runtime_checkable


class AnalysisType(str, Enum):
    """Types of NLP analysis."""

    SENTIMENT = "sentiment"
    NER = "ner"  # Named Entity Recognition
    EMOTION = "emotion"
    TOPIC = "topic"
    KEYWORD = "keyword"


@dataclass
class AnalysisResult:
    """Result from an NLP analysis.

    The structure of `data` varies by analysis type:

    SENTIMENT:
        data = {
            "label": "positive" | "negative" | "neutral",
            "score": 0.95,
            "scores": {"positive": 0.95, "negative": 0.03, "neutral": 0.02}
        }

    NER:
        data = {
            "entities": [
                {"text": "Apple", "label": "ORG", "start": 0, "end": 5, "score": 0.98},
                {"text": "Cupertino", "label": "GPE", "start": 10, "end": 19, "score": 0.95}
            ]
        }

    EMOTION:
        data = {
            "primary": "joy",
            "scores": {"joy": 0.8, "sadness": 0.05, "anger": 0.02, ...}
        }
    """

    analysis_type: AnalysisType
    model: str
    text: str
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@runtime_checkable
class AnalysisProvider(Protocol):
    """Protocol for NLP analysis providers.

    Analysis providers take text and return structured analysis results.
    """

    @property
    def model_name(self) -> str:
        """Return the model identifier for this analyzer."""
        ...

    @property
    def analysis_type(self) -> AnalysisType:
        """Return the type of analysis this provider performs."""
        ...

    @abstractmethod
    async def analyze(self, text: str) -> AnalysisResult:
        """
        Analyze the text.

        Args:
            text: Text to analyze

        Returns:
            AnalysisResult with structured output
        """
        ...

    @abstractmethod
    async def analyze_batch(self, texts: list[str]) -> list[AnalysisResult]:
        """
        Analyze multiple texts (more efficient than individual calls).

        Args:
            texts: List of texts to analyze

        Returns:
            List of AnalysisResult objects
        """
        ...

    async def is_available(self) -> bool:
        """Check if the provider is available (model loaded, etc)."""
        ...
