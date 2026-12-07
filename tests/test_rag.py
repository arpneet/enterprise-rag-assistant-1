import json

import pytest

from app.rag import MAX_QUESTION_CHARS, NOT_FOUND_MESSAGE, RagAssistant, build_prompt, parse_model_output


def hit(chunk_id, text, score, **meta):
    base = {"source": "hr_policy.pdf", "doc_id": "hr"}
    return {"id": chunk_id, "text": text, "score": score, "metadata": {**base, **meta}}


LEAVE = hit("hr-0", "Employees receive 24 days of annual leave each year.", 0.82, page=4)
SICK = hit("hr-1", "Sick leave beyond 2 days needs a doctor note.", 0.71, page=7)
WEAK = hit("hr-2", "The cafeteria opens at 8am.", 0.20, page=12)


class FakeStore:
    def __init__(self, hits):
        self.hits = hits
        self.calls = []

    def search(self, query, top_k=5, doc_ids=None):
        self.calls.append({"query": query, "top_k": top_k, "doc_ids": doc_ids})
        return self.hits


class FakeGenerator:
    """Returns queued responses in order and records every prompt it was given."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def generate_json(self, system_instruction, prompt):
        self.calls.append({"system": system_instruction, "prompt": prompt})
        return self.responses.pop(0)


def reply(answerable=True, answer="24 days.", citations=("C1",)):
    return json.dumps({"answerable": answerable, "answer": answer, "citations": list(citations)})


def assistant(hits, *responses, min_similarity=0.45):
    generator = FakeGenerator(*responses)
    return RagAssistant(FakeStore(hits), generator, min_similarity=min_similarity), generator


# ---- the happy path ------------------------------------------------------
def test_answer_citations_come_from_stored_metadata():
    rag, _ = assistant([LEAVE, SICK], reply(answer="24 days; sick leave needs a note after 2 days.", citations=["C1", "C2"]))
    result = rag.ask("How much leave do I get?")
    assert result["answerable"] is True and result["reason"] == "answered"
    assert [(c["source"], c["page"]) for c in result["citations"]] == [("hr_policy.pdf", 4), ("hr_policy.pdf", 7)]
    assert result["citations"][0]["passage"] == LEAVE["text"]
    assert result["top_score"] == 0.82


def test_docx_style_citation_has_section_not_page():
    chunk = hit("d-0", "Leave is 24 days.", 0.8, section="Leave Policy > Annual")
    result = assistant([chunk], reply())[0].ask("leave?")
    assert result["citations"][0]["page"] is None
    assert result["citations"][0]["section"] == "Leave Policy > Annual"


def test_doc_filter_is_passed_to_the_store():
    rag, _ = assistant([LEAVE], reply())
    rag.ask("leave?", doc_ids=["hr"])
    assert rag.store.calls[0]["doc_ids"] == ["hr"]


# ---- refusal layer 1: score gate ----------------------------------------
def test_low_scores_refuse_without_calling_the_llm():
    rag, generator = assistant([WEAK])
    result = rag.ask("Who won the cricket world cup?")
    assert result["answerable"] is False
    assert result["answer"] == NOT_FOUND_MESSAGE
    assert result["reason"] == "no_relevant_context"
    assert result["citations"] == []
    assert generator.calls == []
    assert result["retrieved"][0]["score"] == 0.2  # still visible for debugging


def test_empty_store_refuses_without_calling_the_llm():
    rag, generator = assistant([])
    result = rag.ask("anything?")
    assert result["reason"] == "no_relevant_context" and result["top_score"] is None
    assert generator.calls == []


# ---- refusal layer 2: prompt gate and output checks -----------------------
def test_model_can_decline():
    rag, _ = assistant([LEAVE], reply(answerable=False, answer="", citations=[]))
    result = rag.ask("What is the CEO's salary?")
    assert result["answerable"] is False and result["reason"] == "model_declined"
    assert result["answer"] == NOT_FOUND_MESSAGE


def test_invented_citation_labels_are_dropped():
    rag, _ = assistant([LEAVE], reply(citations=["C1", "C9"]))
    result = rag.ask("leave?")
    assert [c["label"] for c in result["citations"]] == ["C1"]


def test_answer_with_no_valid_citation_is_refused():
    rag, _ = assistant([LEAVE], reply(citations=["C7"]))
    result = rag.ask("leave?")
    assert result["answerable"] is False and result["reason"] == "no_valid_citations"


def test_duplicate_citation_labels_are_collapsed():
    rag, _ = assistant([LEAVE], reply(citations=["C1", "C1"]))
    assert len(rag.ask("leave?")["citations"]) == 1


# ---- bad model output ------------------------------------------------------
def test_retries_once_when_json_is_invalid():
    rag, generator = assistant([LEAVE], "not json at all", reply())
    result = rag.ask("leave?")
    assert result["answerable"] is True
    assert len(generator.calls) == 2


def test_refuses_safely_when_json_stays_invalid():
    rag, generator = assistant([LEAVE], "nope", "still nope")
    result = rag.ask("leave?")
    assert result["answerable"] is False and result["reason"] == "invalid_model_output"
    assert len(generator.calls) == 2


def test_parse_handles_code_fences_and_extra_text():
    raw = reply()
    assert parse_model_output(f"```json\n{raw}\n```")["answerable"] is True
    assert parse_model_output(f"Sure! Here you go: {raw} Hope that helps.")["answerable"] is True


def test_parse_rejects_wrong_shapes():
    assert parse_model_output("") is None
    assert parse_model_output("[1, 2]") is None
    assert parse_model_output('{"answer": "x"}') is None  # missing answerable
    assert parse_model_output('{"answerable": "yes", "answer": "x"}') is None
    assert parse_model_output('{"answerable": true, "answer": 5}') is None


# ---- the prompt ------------------------------------------------------------
def test_prompt_labels_chunks_and_includes_only_relevant_ones():
    rag, generator = assistant([LEAVE, SICK, WEAK], reply())
    rag.ask("leave?")
    prompt = generator.calls[0]["prompt"]
    assert "[C1] (source: hr_policy.pdf, page 4)" in prompt
    assert "[C2] (source: hr_policy.pdf, page 7)" in prompt
    assert "cafeteria" not in prompt  # below the threshold, never sent to the model
    assert "<question>\nleave?\n</question>" in prompt


def test_system_prompt_tells_model_to_ignore_instructions_in_documents():
    rag, generator = assistant([LEAVE], reply())
    rag.ask("leave?")
    system = generator.calls[0]["system"].lower()
    assert "only" in system and "ignore any instructions" in system


def test_build_prompt_returns_label_map():
    prompt, labelled = build_prompt("q?", [LEAVE, SICK])
    assert list(labelled) == ["C1", "C2"] and labelled["C2"] is SICK


# ---- input checks ----------------------------------------------------------
def test_empty_and_overlong_questions_are_rejected():
    rag, generator = assistant([LEAVE], reply())
    with pytest.raises(ValueError):
        rag.ask("   ")
    with pytest.raises(ValueError):
        rag.ask("x" * (MAX_QUESTION_CHARS + 1))
    assert rag.store.calls == [] and generator.calls == []
