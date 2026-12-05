"""Document course identity derived from labeled page-one metadata."""

from __future__ import annotations

import logging
import os
import re
from collections import defaultdict
from typing import Any, Sequence

from .query_normalization import extract_course_entities

LOGGER = logging.getLogger(__name__)
_HEADER_CODE = re.compile(
    r"course\s+(?:no\.?\s*/\s*)?(?:course\s+)?code\s*:\s*"
    r"([A-Za-z]{2,12}\s*\d{2,4}(?:\s*\([A-Za-z0-9]+\))?)",
    re.I,
)


def enabled() -> bool:
    value = os.environ.get("RAG_DOC_ENTITY", "off").strip().casefold()
    if value not in {"on", "off"}:
        raise ValueError("RAG_DOC_ENTITY must be on or off")
    return value == "on"


def document_identities(metadata: Sequence[dict[str, Any]]) -> dict[str, str | None]:
    """Use only labeled course-code fields in each document's page-one chunks."""
    codes: dict[str, set[str]] = defaultdict(set)
    documents: set[str] = set()
    for item in metadata:
        document = str(item.get("document_id") or "")
        if not document:
            continue
        documents.add(document)
        if str(item.get("page")) != "1":
            continue
        for match in _HEADER_CODE.finditer(str(item.get("text") or "")):
            codes[document].update(entity.compact for entity in extract_course_entities(match.group(1)))
    result = {document: next(iter(codes[document])) if len(codes[document]) == 1 else None
              for document in documents}
    for document in sorted(documents):
        if result[document] is None:
            LOGGER.info("No unique document course identity for %s (%d header codes)", document, len(codes[document]))
    return result
