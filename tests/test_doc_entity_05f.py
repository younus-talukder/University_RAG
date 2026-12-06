from src.doc_entity import document_identities
from src.evidence import assess_evidence


def chunk(document, page, text, **extra):
    return {"document_id": document, "source": document + ".pdf", "page": page,
            "text": text, "chunk_id": document + str(page), **extra}


def test_header_identity_one_zero_multiple():
    rows = [chunk("one", 1, "Course Code: CSE 305"),
            chunk("one", 2, "Course Code: CSE 999"),
            chunk("zero", 1, "Semester: Spring 2025"),
            chunk("multiple", 1, "Course Code: CSE 305"),
            chunk("multiple", 1, "Course No. / Course Code: PHY 101")]
    assert document_identities(rows) == {"one": "CSE305", "zero": None, "multiple": None}


def test_identity_supplies_entity_but_not_field(monkeypatch):
    monkeypatch.setenv("RAG_DOC_ENTITY", "on")
    question = "What is the course title of CSE 305?"
    good = chunk("one", 2, "Course Title: Systems Analysis", document_course_identity="CSE305")
    assert assess_evidence(question, [good]).status.value == "supported"
    assert assess_evidence(question, [chunk("one", 2, "Weekly plan", document_course_identity="CSE305")]).status.value != "supported"
    assert assess_evidence(question, [chunk("other", 2, "Course Title: Systems Analysis", document_course_identity="PHY101")]).status.value != "supported"


def test_off_is_previous_entity_behavior(monkeypatch):
    question = "What is the course title of CSE 305?"
    item = chunk("one", 2, "Course Title: Systems Analysis", document_course_identity="CSE305")
    monkeypatch.setenv("RAG_DOC_ENTITY", "off")
    assert assess_evidence(question, [item]) == assess_evidence(question, [{k: v for k, v in item.items() if k != "document_course_identity"}])
    monkeypatch.delenv("RAG_DOC_ENTITY", raising=False)
    assert assess_evidence(question, [item]).status.value == "supported"
    monkeypatch.setenv("RAG_DOC_ENTITY", "on")
    assert assess_evidence(question, [item]).status.value == "supported"


def test_identity_fallback_preserves_original_selection(monkeypatch):
    monkeypatch.setenv("RAG_DOC_ENTITY", "on")
    question = "What is the course title of CSE 305?"
    original_entity_only = chunk("one", 1, "Course Code: CSE 305")
    identity_field = chunk("one", 2, "Course Title: Systems Analysis",
                           document_course_identity="CSE305")
    on = assess_evidence(question, [original_entity_only, identity_field])
    monkeypatch.setenv("RAG_DOC_ENTITY", "off")
    off = assess_evidence(question, [original_entity_only, identity_field])
    assert on == off


def test_identity_fallback_when_no_original_entity(monkeypatch):
    question = "What is the course title of CSE 305?"
    item = chunk("one", 2, "Course Title: Systems Analysis", document_course_identity="CSE305")
    monkeypatch.setenv("RAG_DOC_ENTITY", "off")
    assert assess_evidence(question, [item]).status.value != "supported"
    monkeypatch.setenv("RAG_DOC_ENTITY", "on")
    assert assess_evidence(question, [item]).status.value == "supported"
