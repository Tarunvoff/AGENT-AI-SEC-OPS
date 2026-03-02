"""
=============================================================================
AISecOps — Phase 1: Threat Representation Layer
threat_representation/extractor.py

NLP metadata extraction using spaCy en_core_web_trf.

Responsibilities
----------------
* Named Entity Recognition (NER)  → List[EntitySpan]
* Token-level analysis            → List[TokenInfo]
  (POS tags, dependency labels, lemmas, stop-word flags)
* Sentence-level token list       → List[str]  (raw token surfaces)

The extractor lazily loads the spaCy pipeline on first use and caches it as
a module-level singleton.  The transformer-based model (en_core_web_trf) is
substantially more accurate than the smaller models but requires a GPU or
sufficient CPU RAM.

spaCy installation
------------------
  python -m spacy download en_core_web_trf

If the model is unavailable, the extractor falls back to en_core_web_lg and
logs a warning so the rest of the pipeline can continue.
=============================================================================
"""

from __future__ import annotations

import logging
import sys
from typing import List, Tuple

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from backend.config import SPACY_MODEL
from threat_representation.threat_object import EntitySpan, TokenInfo

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# spaCy pipeline singleton
# ---------------------------------------------------------------------------
_nlp = None

_FALLBACK_MODELS = ["en_core_web_lg", "en_core_web_md", "en_core_web_sm"]


def _load_spacy():
    """
    Load spaCy pipeline with fallback chain.

    Tries SPACY_MODEL first (en_core_web_trf), falling back to smaller
    models if the transformer model is not installed.
    """
    global _nlp
    if _nlp is not None:
        return _nlp

    import spacy  # noqa: PLC0415

    # Primary: transformer-based (highest accuracy)
    try:
        logger.info("Loading spaCy pipeline: %s …", SPACY_MODEL)
        _nlp = spacy.load(SPACY_MODEL)
        logger.info("spaCy pipeline loaded: %s", SPACY_MODEL)
        return _nlp
    except OSError:
        logger.warning(
            "spaCy model '%s' not found. Run: python -m spacy download %s",
            SPACY_MODEL, SPACY_MODEL,
        )

    # Fallback chain
    for fallback in _FALLBACK_MODELS:
        try:
            logger.warning("Falling back to spaCy model: %s", fallback)
            _nlp = spacy.load(fallback)
            logger.info("spaCy fallback pipeline loaded: %s", fallback)
            return _nlp
        except OSError:
            continue

    raise RuntimeError(
        "No spaCy model available. Install at least one of: "
        f"{[SPACY_MODEL] + _FALLBACK_MODELS}"
    )


# =============================================================================
# Extraction functions
# =============================================================================

def extract_entities(text: str) -> List[EntitySpan]:
    """
    Extract named entities from text using spaCy NER.

    Args:
        text: Raw input text.

    Returns:
        List of EntitySpan objects (text, label, start, end).
        Returns empty list if no entities are found.
    """
    nlp = _load_spacy()
    doc = nlp(text)

    entities: list[EntitySpan] = []
    for ent in doc.ents:
        entities.append(
            EntitySpan(
                text=ent.text,
                label=ent.label_,
                start=ent.start_char,
                end=ent.end_char,
            )
        )
    return entities


def extract_tokens(text: str) -> Tuple[List[TokenInfo], List[str]]:
    """
    Perform token-level linguistic analysis.

    Args:
        text: Raw input text.

    Returns:
        Tuple of:
        - List[TokenInfo] — full token analysis (pos, dep, lemma, stop)
        - List[str]       — raw surface token list (used for threat schema
                            "tokens" field required by the spec)
    """
    nlp = _load_spacy()
    doc = nlp(text)

    token_info_list: list[TokenInfo] = []
    raw_tokens: list[str] = []

    for token in doc:
        # Skip pure whitespace tokens
        if token.is_space:
            continue

        token_info_list.append(
            TokenInfo(
                text=token.text,
                pos=token.pos_,
                dep=token.dep_,
                lemma=token.lemma_,
                is_stop=token.is_stop,
            )
        )
        raw_tokens.append(token.text)

    return token_info_list, raw_tokens


def extract_all(text: str) -> dict:
    """
    Run both entity and token extraction in a single spaCy parse.

    More efficient than calling extract_entities + extract_tokens
    separately because the document is only tokenised and annotated once.

    Args:
        text: Raw input text.

    Returns:
        Dict with keys:
          "entities"   : List[EntitySpan]
          "token_info" : List[TokenInfo]
          "raw_tokens" : List[str]
    """
    nlp = _load_spacy()
    doc = nlp(text)

    # ----- Entities -----
    entities: list[EntitySpan] = [
        EntitySpan(
            text=ent.text,
            label=ent.label_,
            start=ent.start_char,
            end=ent.end_char,
        )
        for ent in doc.ents
    ]

    # ----- Tokens -----
    token_info_list: list[TokenInfo] = []
    raw_tokens: list[str] = []

    for token in doc:
        if token.is_space:
            continue
        token_info_list.append(
            TokenInfo(
                text=token.text,
                pos=token.pos_,
                dep=token.dep_,
                lemma=token.lemma_,
                is_stop=token.is_stop,
            )
        )
        raw_tokens.append(token.text)

    return {
        "entities":   entities,
        "token_info": token_info_list,
        "raw_tokens": raw_tokens,
    }


def batch_extract_all(texts: List[str], batch_size: int = 32) -> List[dict]:
    """
    Run extract_all over a list of texts using spaCy's efficient pipe() API.

    Args:
        texts:      List of raw input texts.
        batch_size: spaCy internal mini-batch size.

    Returns:
        List of dicts (same structure as extract_all), one per input text.
    """
    nlp = _load_spacy()
    results: list[dict] = []

    for doc in nlp.pipe(texts, batch_size=batch_size):
        # Entities
        entities = [
            EntitySpan(
                text=ent.text,
                label=ent.label_,
                start=ent.start_char,
                end=ent.end_char,
            )
            for ent in doc.ents
        ]

        # Tokens
        token_info_list: list[TokenInfo] = []
        raw_tokens: list[str] = []

        for token in doc:
            if token.is_space:
                continue
            token_info_list.append(
                TokenInfo(
                    text=token.text,
                    pos=token.pos_,
                    dep=token.dep_,
                    lemma=token.lemma_,
                    is_stop=token.is_stop,
                )
            )
            raw_tokens.append(token.text)

        results.append({
            "entities":   entities,
            "token_info": token_info_list,
            "raw_tokens": raw_tokens,
        })

    return results


def get_entity_surface_list(entities: List[EntitySpan]) -> List[str]:
    """
    Convenience: extract just the surface-form strings from EntitySpan list.

    Args:
        entities: List of EntitySpan objects.

    Returns:
        List of entity text strings.
    """
    return [e.text for e in entities]
