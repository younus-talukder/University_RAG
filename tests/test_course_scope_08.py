from src.course_scope import order_candidates, query_codes


def test_bangla_script_and_digits():
    assert query_codes("সিএসই ২১২ এর ক্রেডিট কত?") == {"CSE212"}


def test_order_and_depth(monkeypatch):
    monkeypatch.setenv("RAG_COURSE_SCOPE", "on")
    metadata = [
        {"document_id": "own", "source": "outline.pdf", "page": 1,
         "text": "Course Code: CSE 212\nCourse Title: Example"},
        {"document_id": "other", "source": "other.pdf", "page": 1, "text": "Course Code: PHY 101"},
        {"document_id": "none", "source": "General Handbook.pdf", "page": 1, "text": "General rules"},
    ]
    pool = [
        {"document_id": "none", "text": "general"},
        {"document_id": "other", "text": "CSE 212 mentioned"},
        {"document_id": "own", "text": "credits"},
        {"document_id": "none", "text": "other general"},
    ]
    assert order_candidates("CSE 212 credits?", "", pool, metadata) == [pool[2], pool[1], pool[0], pool[3]]
    assert order_candidates("general rules?", "", pool, metadata) == pool
    assert order_candidates("CSE 999 credits?", "", pool, metadata) == pool
    assert order_candidates("CSE 212 General Handbook credits?", "", pool, metadata) == pool
    monkeypatch.setenv("RAG_COURSE_SCOPE", "off")
    assert order_candidates("CSE 212 credits?", "", pool, metadata) == pool
