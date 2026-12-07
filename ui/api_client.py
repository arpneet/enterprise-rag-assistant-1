"""Small client for the FastAPI backend, used by the Streamlit UI.
Kept separate from the Streamlit script so it can be tested without a browser."""

import requests


class ApiError(Exception):
    def __init__(self, status: int | None, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


def _detail_from(response) -> str:
    try:
        detail = response.json().get("detail", response.text)
    except Exception:
        return response.text or f"HTTP {response.status_code}"
    if isinstance(detail, list):  # FastAPI validation errors are a list of dicts
        return "; ".join(str(item.get("msg", item)) for item in detail)
    return str(detail)


class ApiClient:
    def __init__(self, base_url: str = "http://localhost:8000", timeout: int = 90, session=None):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = session or requests.Session()

    def _request(self, method: str, path: str, **kwargs):
        try:
            response = self.session.request(
                method, f"{self.base_url}{path}", timeout=self.timeout, **kwargs
            )
        except requests.RequestException as exc:
            raise ApiError(None, f"Cannot reach the API at {self.base_url}. Is it running?") from exc
        if not response.ok:
            raise ApiError(response.status_code, _detail_from(response))
        return response.json()

    def health(self) -> dict:
        return self._request("GET", "/health")

    def list_documents(self) -> list[dict]:
        return self._request("GET", "/documents")

    def upload(self, filename: str, data: bytes, mime_type: str | None = None) -> dict:
        files = {"file": (filename, data, mime_type or "application/octet-stream")}
        return self._request("POST", "/documents", files=files)

    def delete_document(self, doc_id: str) -> dict:
        return self._request("DELETE", f"/documents/{doc_id}")

    def ask(self, question: str, doc_ids: list[str] | None = None, include_debug: bool = False) -> dict:
        body = {"question": question, "doc_ids": doc_ids or None, "include_debug": include_debug}
        return self._request("POST", "/ask", json=body)
