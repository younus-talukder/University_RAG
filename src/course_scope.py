"""Optional course-scoped ordering of a bounded retrieval pool."""

from __future__ import annotations

import os
import re
from typing import Any, Sequence

from .doc_entity import document_identities
from .query_normalization import extract_course_entities

DEFAULT_COURSE_SCOPE = "off"  # Step 8d DEV gate: 0/3 newly SUPPORTED answers correct.


def enabled() -> bool:
    value = os.environ.get("RAG_COURSE_SCOPE", DEFAULT_COURSE_SCOPE).strip().casefold()
    if value not in {"on", "off"}:
        raise ValueError("RAG_COURSE_SCOPE must be on or off")
    return value == "on"


def query_codes(original_query: str, valid_rewrite: str = "") -> set[str]:
    return {entity.compact for text in (original_query, valid_rewrite) if text
            for entity in extract_course_entities(text, transliterate_bangla=True)}


def _title_tokens(value: str) -> set[str]:
    return {word.casefold()[:7] for word in re.findall(r"[A-Za-z]{6,}", value)}


def _names_no_identity_document(query: str, metadata: Sequence[dict[str, Any]],
                                identities: dict[str, str | None]) -> bool:
    titles: dict[str, set[str]] = {}
    for item in metadata:
        document = str(item.get("document_id") or "")
        if document and document not in titles:
            title = str(item.get("source") or item.get("relative_path") or "")
            titles[document] = _title_tokens(title.rsplit("/", 1)[-1].rsplit(".", 1)[0])
    counts = {token: sum(token in words for words in titles.values())
              for words in titles.values() for token in words}
    query_words = _title_tokens(query)
    return any(identities.get(document) is None and
               any(token in query_words and counts[token] == 1 for token in words)
               for document, words in titles.items())


def order_candidates(original_query: str, valid_rewrite: str,
                     candidates: Sequence[dict[str, Any]],
                     metadata: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep matching chunks and move the queried course's own document first.

    Relative order within the own-document and other matching groups is stable.
    No metadata is copied onto chunks, so evidence validation is unaffected.
    """
    if not enabled():
        return list(candidates)
    codes = query_codes(original_query, valid_rewrite)
    if not codes or not candidates:
        return list(candidates)
    identities = document_identities(metadata)
    if _names_no_identity_document(original_query, metadata, identities):
        return list(candidates)
    own, other, unmatched = [], [], []
    for item in candidates:
        identity = identities.get(str(item.get("document_id") or ""))
        mentioned = {entity.compact for entity in extract_course_entities(str(item.get("text") or ""))}
        if identity in codes:
            own.append(item)
        elif mentioned & codes:
            other.append(item)
        else:
            unmatched.append(item)
    # Preserve the retrieval depth, including when fewer than top_k chunks
    # match. Downstream evidence gates still receive the configured count.
    return own + other + unmatched if own or other else list(candidates)
