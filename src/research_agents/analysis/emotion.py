"""Emotion detection analysis providers."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from research_agents.analysis.base import (
    AnalysisProvider,
    AnalysisResult,
    AnalysisType,
)

logger = logging.getLogger(__name__)


class GoEmotions(AnalysisProvider):
    """Emotion detection using GoEmotions model.

    Detects 27 emotion categories + neutral:
    admiration, amusement, anger, annoyance, approval, caring, confusion,
    curiosity, desire, disappointment, disapproval, disgust, embarrassment,
    excitement, fear, gratitude, grief, joy, love, nervousness, optimism,
    pride, realization, relief, remorse, sadness, surprise, neutral
    """

    MODEL_NAME = "SamLowe/roberta-base-go_emotions"

    def __init__(self) -> None:
        """Initialize GoEmotions analyzer."""
        self._pipeline: Any = None

    @property
    def model_name(self) -> str:
        """Return the model identifier."""
        return "go-emotions"

    @property
    def analysis_type(self) -> AnalysisType:
        """Return emotion analysis type."""
        return AnalysisType.EMOTION

    def _get_pipeline(self) -> Any:
        """Lazy-load the transformers pipeline."""
        if self._pipeline is None:
            try:
                from transformers import pipeline

                logger.info(f"Loading emotion pipeline: {self.MODEL_NAME}")
                self._pipeline = pipeline(
                    "text-classification",
                    model=self.MODEL_NAME,
                    top_k=None,  # Return all emotion scores
                    truncation=True,
                    max_length=512,
                )
            except ImportError:
                raise ImportError(
                    "transformers package required for GoEmotions. "
                    "Install with: pip install transformers torch"
                )
        return self._pipeline

    async def is_available(self) -> bool:
        """Check if transformers is available."""
        try:
            from transformers import pipeline  # noqa: F401

            return True
        except ImportError:
            return False

    async def analyze(self, text: str) -> AnalysisResult:
        """Detect emotions in a single text."""
        results = await self.analyze_batch([text])
        return results[0]

    async def analyze_batch(self, texts: list[str]) -> list[AnalysisResult]:
        """Detect emotions in multiple texts."""
        if not texts:
            return []

        def _analyze() -> list[list[dict[str, Any]]]:
            pipe = self._get_pipeline()
            return pipe(texts)  # type: ignore[no-any-return]

        outputs = await asyncio.get_event_loop().run_in_executor(None, _analyze)

        results = []
        for text, output in zip(texts, outputs):
            # GoEmotions returns list of all emotion scores
            scores = {item["label"]: item["score"] for item in output}
            primary = max(output, key=lambda x: x["score"])

            results.append(
                AnalysisResult(
                    analysis_type=AnalysisType.EMOTION,
                    model=self.model_name,
                    text=text,
                    data={
                        "primary": primary["label"],
                        "score": primary["score"],
                        "scores": scores,
                    },
                )
            )

        return results
