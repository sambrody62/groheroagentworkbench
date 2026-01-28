"""Named Entity Recognition (NER) analysis providers."""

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


class BertBaseNER(AnalysisProvider):
    """NER using bert-base-NER model.

    Recognizes 4 entity types:
    - PER: Person names
    - ORG: Organizations
    - LOC: Locations
    - MISC: Miscellaneous
    """

    MODEL_NAME = "dslim/bert-base-NER"

    def __init__(self) -> None:
        """Initialize BERT-base NER."""
        self._pipeline: Any = None

    @property
    def model_name(self) -> str:
        """Return the model identifier."""
        return "bert-base-ner"

    @property
    def analysis_type(self) -> AnalysisType:
        """Return NER analysis type."""
        return AnalysisType.NER

    def _get_pipeline(self) -> Any:
        """Lazy-load the transformers pipeline."""
        if self._pipeline is None:
            try:
                from transformers import pipeline

                logger.info(f"Loading NER pipeline: {self.MODEL_NAME}")
                self._pipeline = pipeline(  # type: ignore[call-overload]
                    "ner",
                    model=self.MODEL_NAME,
                    aggregation_strategy="simple",  # Merge subword tokens
                )
            except ImportError:
                raise ImportError(
                    "transformers package required for BERT-NER. "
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
        """Extract entities from a single text."""
        results = await self.analyze_batch([text])
        return results[0]

    async def analyze_batch(self, texts: list[str]) -> list[AnalysisResult]:
        """Extract entities from multiple texts."""
        if not texts:
            return []

        def _analyze() -> list[list[dict[str, Any]]]:
            pipe = self._get_pipeline()
            return pipe(texts)  # type: ignore[no-any-return]

        outputs = await asyncio.get_event_loop().run_in_executor(None, _analyze)

        results = []
        for text, output in zip(texts, outputs):
            # NER returns list of entities
            entities = [
                {
                    "text": ent["word"],
                    "label": ent["entity_group"],
                    "start": ent["start"],
                    "end": ent["end"],
                    "score": ent["score"],
                }
                for ent in output
            ]

            results.append(
                AnalysisResult(
                    analysis_type=AnalysisType.NER,
                    model=self.model_name,
                    text=text,
                    data={"entities": entities},
                )
            )

        return results


class OntoNotesNER(AnalysisProvider):
    """NER using flair/ner-english-ontonotes-large model.

    Recognizes 18 entity types from OntoNotes including:
    PERSON, NORP (nationalities), FAC (facilities), ORG, GPE, LOC, PRODUCT,
    EVENT, WORK_OF_ART, LAW, LANGUAGE, DATE, TIME, PERCENT, MONEY,
    QUANTITY, ORDINAL, CARDINAL
    """

    MODEL_NAME = "flair/ner-english-ontonotes-large"

    def __init__(self) -> None:
        """Initialize OntoNotes NER."""
        self._tagger: Any = None

    @property
    def model_name(self) -> str:
        """Return the model identifier."""
        return "ontonotes-ner"

    @property
    def analysis_type(self) -> AnalysisType:
        """Return NER analysis type."""
        return AnalysisType.NER

    def _get_tagger(self) -> Any:
        """Lazy-load the flair tagger."""
        if self._tagger is None:
            try:
                from flair.models import SequenceTagger  # type: ignore[import-not-found]

                logger.info(f"Loading NER tagger: {self.MODEL_NAME}")
                self._tagger = SequenceTagger.load(self.MODEL_NAME)
            except ImportError:
                raise ImportError(
                    "flair package required for OntoNotes NER. Install with: pip install flair"
                )
        return self._tagger

    async def is_available(self) -> bool:
        """Check if flair is available."""
        try:
            from flair.models import SequenceTagger  # noqa: F401

            return True
        except ImportError:
            return False

    async def analyze(self, text: str) -> AnalysisResult:
        """Extract entities from a single text."""
        results = await self.analyze_batch([text])
        return results[0]

    async def analyze_batch(self, texts: list[str]) -> list[AnalysisResult]:
        """Extract entities from multiple texts."""
        if not texts:
            return []

        def _analyze() -> list[list[dict[str, Any]]]:
            from flair.data import Sentence  # type: ignore[import-not-found]

            tagger = self._get_tagger()
            sentences = [Sentence(t) for t in texts]
            tagger.predict(sentences)

            results = []
            for sent in sentences:
                entities = [
                    {
                        "text": ent.text,
                        "label": ent.get_label("ner").value,
                        "start": ent.start_position,
                        "end": ent.end_position,
                        "score": ent.get_label("ner").score,
                    }
                    for ent in sent.get_spans("ner")
                ]
                results.append(entities)

            return results

        outputs = await asyncio.get_event_loop().run_in_executor(None, _analyze)

        results = []
        for text, entities in zip(texts, outputs):
            results.append(
                AnalysisResult(
                    analysis_type=AnalysisType.NER,
                    model=self.model_name,
                    text=text,
                    data={"entities": entities},
                )
            )

        return results
