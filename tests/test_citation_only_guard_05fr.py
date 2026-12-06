from src.answer_policy import (CITATION_ONLY_BANGLA, CITATION_ONLY_BANGLISH,
                               citation_only_guard_enabled, is_citation_only_answer)


def test_citation_only_templates_all_languages():
    assert is_citation_only_answer(CITATION_ONLY_BANGLA)
    assert is_citation_only_answer(CITATION_ONLY_BANGLISH)
    assert is_citation_only_answer("Relevant information is in the supporting evidence; see citation.")


def test_fact_content_is_not_citation_only():
    assert not is_citation_only_answer("The course title is Database Systems Lab; see citation.")
    assert not is_citation_only_answer("Relevant information: Week 7 covers SQL operations; see citation.")
    assert not is_citation_only_answer("The total marks are 100.")


def test_guard_flag_default_on_and_off(monkeypatch):
    monkeypatch.delenv("RAG_CITATION_ONLY_GUARD", raising=False)
    assert citation_only_guard_enabled()
    monkeypatch.setenv("RAG_CITATION_ONLY_GUARD", "off")
    assert not citation_only_guard_enabled()
