from types import SimpleNamespace

import pytest

from app.llm import GeminiGenerator, LLMError


class ApiError(Exception):
    def __init__(self, code):
        super().__init__(f"error {code}")
        self.code = code


class FakeClient:
    def __init__(self, failures=None, text='{"answerable": true}'):
        self.calls = []
        self._failures = list(failures or [])
        self._text = text
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self._failures:
            raise self._failures.pop(0)
        return SimpleNamespace(text=self._text)


def make(client, **kwargs):
    sleeps = []
    return GeminiGenerator(client=client, sleep=sleeps.append, **kwargs), sleeps


def test_sends_json_mode_system_prompt_and_zero_temperature():
    client = FakeClient()
    generator, _ = make(client, model="test-model")
    assert generator.generate_json("be strict", "the prompt") == '{"answerable": true}'
    call = client.calls[0]
    assert call["model"] == "test-model"
    assert call["contents"] == "the prompt"
    assert call["config"]["system_instruction"] == "be strict"
    assert call["config"]["response_mime_type"] == "application/json"
    assert call["config"]["temperature"] == 0.0


def test_missing_text_becomes_empty_string():
    client = FakeClient(text=None)
    generator, _ = make(client)
    assert generator.generate_json("s", "p") == ""


def test_retries_transient_errors():
    client = FakeClient(failures=[ApiError(429), ApiError(500)])
    generator, sleeps = make(client)
    generator.generate_json("s", "p")
    assert len(client.calls) == 3
    assert sleeps == [1, 2]


def test_does_not_retry_bad_key():
    client = FakeClient(failures=[ApiError(403)])
    generator, sleeps = make(client)
    with pytest.raises(LLMError):
        generator.generate_json("s", "p")
    assert len(client.calls) == 1 and sleeps == []


def test_gives_up_after_max_retries():
    client = FakeClient(failures=[ApiError(503)] * 10)
    generator, _ = make(client, max_retries=2)
    with pytest.raises(LLMError):
        generator.generate_json("s", "p")
    assert len(client.calls) == 3


def test_missing_api_key_gives_clear_error():
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        GeminiGenerator(api_key="")
