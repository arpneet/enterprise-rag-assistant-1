import pytest
import requests

from ui.api_client import ApiClient, ApiError


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    @property
    def ok(self):
        return self.status_code < 400

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class FakeSession:
    def __init__(self, response=None, error=None):
        self.response, self.error, self.calls = response, error, []

    def request(self, method, url, **kwargs):
        self.calls.append({"method": method, "url": url, **kwargs})
        if self.error:
            raise self.error
        return self.response


def client_with(response=None, error=None):
    session = FakeSession(response, error)
    return ApiClient("http://api:8000/", timeout=5, session=session), session


def test_ask_sends_expected_body():
    client, session = client_with(FakeResponse(payload={"answerable": True}))
    assert client.ask("leave?", doc_ids=["hr"], include_debug=True) == {"answerable": True}
    call = session.calls[0]
    assert call["method"] == "POST" and call["url"] == "http://api:8000/ask"
    assert call["json"] == {"question": "leave?", "doc_ids": ["hr"], "include_debug": True}
    assert call["timeout"] == 5


def test_empty_doc_filter_is_sent_as_none():
    client, session = client_with(FakeResponse(payload={}))
    client.ask("q")
    assert session.calls[0]["json"]["doc_ids"] is None


def test_upload_sends_a_multipart_file():
    client, session = client_with(FakeResponse(payload={"status": "ingested"}))
    client.upload("a.pdf", b"bytes", "application/pdf")
    assert session.calls[0]["files"] == {"file": ("a.pdf", b"bytes", "application/pdf")}


def test_list_and_delete_use_the_right_routes():
    client, session = client_with(FakeResponse(payload=[]))
    client.list_documents()
    client.delete_document("abc123")
    assert [(c["method"], c["url"]) for c in session.calls] == [
        ("GET", "http://api:8000/documents"),
        ("DELETE", "http://api:8000/documents/abc123"),
    ]


def test_api_errors_carry_the_server_message():
    client, _ = client_with(FakeResponse(415, {"detail": "Unsupported file type '.exe'."}))
    with pytest.raises(ApiError) as info:
        client.upload("x.exe", b"1")
    assert info.value.status == 415 and "Unsupported" in info.value.detail


def test_validation_errors_are_flattened_to_text():
    detail = [{"msg": "String should have at most 1000 characters"}, {"msg": "second problem"}]
    client, _ = client_with(FakeResponse(422, {"detail": detail}))
    with pytest.raises(ApiError) as info:
        client.ask("q")
    assert info.value.detail == "String should have at most 1000 characters; second problem"


def test_non_json_error_falls_back_to_text():
    client, _ = client_with(FakeResponse(500, None, text="Internal Server Error"))
    with pytest.raises(ApiError) as info:
        client.health()
    assert info.value.detail == "Internal Server Error"


def test_unreachable_api_gives_a_friendly_message():
    client, _ = client_with(error=requests.ConnectionError("refused"))
    with pytest.raises(ApiError) as info:
        client.health()
    assert info.value.status is None and "Is it running" in info.value.detail
