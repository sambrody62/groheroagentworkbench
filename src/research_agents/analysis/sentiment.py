"""Sentiment analysis providers."""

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


class FinBERTSentiment(AnalysisProvider):
    """Sentiment analysis using FinBERT for financial text.

    Specialized for financial sentiment analysis with labels:
    positive, negative, neutral
    """

    MODEL_NAME = "ProsusAI/finbert"

    def __init__(self) -> None:
        """Initialize FinBERT sentiment analyzer."""
        self._pipeline: Any = None

    @property
    def model_name(self) -> str:
        """Return the model identifier."""
        return "finbert"

    @property
    def analysis_type(self) -> AnalysisType:
        """Return sentiment analysis type."""
        return AnalysisType.SENTIMENT

    def _get_pipeline(self) -> Any:
        """Lazy-load the transformers pipeline."""
        if self._pipeline is None:
            try:
                from transformers import pipeline

                logger.info(f"Loading sentiment pipeline: {self.MODEL_NAME}")
                self._pipeline = pipeline(  # type: ignore[call-overload]
                    "sentiment-analysis",
                    model=self.MODEL_NAME,
                    truncation=True,
                    max_length=512,
                )
            except ImportError:
                raise ImportError(
                    "transformers package required for FinBERT. "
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
        """Analyze sentiment of a single text."""
        results = await self.analyze_batch([text])
        return results[0]

    async def analyze_batch(self, texts: list[str]) -> list[AnalysisResult]:
        """Analyze sentiment of multiple texts."""
        if not texts:
            return []

        def _analyze() -> list[dict[str, Any]]:
            pipe = self._get_pipeline()
            return pipe(texts)  # type: ignore[no-any-return]

        outputs = await asyncio.get_event_loop().run_in_executor(None, _analyze)

        results = []
        for text, output in zip(texts, outputs):
            # FinBERT returns {"label": "positive", "score": 0.95}
            results.append(
                AnalysisResult(
                    analysis_type=AnalysisType.SENTIMENT,
                    model=self.model_name,
                    text=text,
                    data={
                        "label": output["label"].lower(),
                        "score": output["score"],
                    },
                )
            )

        return results


class TwitterRoBERTaSentiment(AnalysisProvider):
    """Sentiment analysis using twitter-roberta-base-sentiment.

    Specialized for social media sentiment with labels:
    positive, negative, neutral
    """

    MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"

    def __init__(self) -> None:
        """Initialize Twitter-RoBERTa sentiment analyzer."""
        self._pipeline: Any = None

    @property
    def model_name(self) -> str:
        """Return the model identifier."""
        return "twitter-roberta-sentiment"

    @property
    def analysis_type(self) -> AnalysisType:
        """Return sentiment analysis type."""
        return AnalysisType.SENTIMENT

    def _get_pipeline(self) -> Any:
        """Lazy-load the transformers pipeline."""
        if self._pipeline is None:
            try:
                from transformers import pipeline

                logger.info(f"Loading sentiment pipeline: {self.MODEL_NAME}")
                self._pipeline = pipeline(  # type: ignore[call-overload]
                    "sentiment-analysis",
                    model=self.MODEL_NAME,
                    truncation=True,
                    max_length=512,
                    top_k=None,  # Return all scores
                )
            except ImportError:
                raise ImportError(
                    "transformers package required for Twitter-RoBERTa. "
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
        """Analyze sentiment of a single text."""
        results = await self.analyze_batch([text])
        return results[0]

    async def analyze_batch(self, texts: list[str]) -> list[AnalysisResult]:
        """Analyze sentiment of multiple texts."""
        if not texts:
            return []

        def _analyze() -> list[list[dict[str, Any]]]:
            pipe = self._get_pipeline()
            return pipe(texts)  # type: ignore[no-any-return]

        outputs = await asyncio.get_event_loop().run_in_executor(None, _analyze)

        results = []
        for text, output in zip(texts, outputs):
            # Twitter-RoBERTa returns list of all label scores
            scores = {item["label"].lower(): item["score"] for item in output}
            best = max(output, key=lambda x: x["score"])

            results.append(
                AnalysisResult(
                    analysis_type=AnalysisType.SENTIMENT,
                    model=self.model_name,
                    text=text,
                    data={
                        "label": best["label"].lower(),
                        "score": best["score"],
                        "scores": scores,
                    },
                )
            )

        return results
