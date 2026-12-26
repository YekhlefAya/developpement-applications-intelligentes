"""Client Python pour l'API Olist Delay (utilisé par Streamlit, simulate.py et les tests)."""
from __future__ import annotations

import httpx


class APIError(Exception):
    """Erreur HTTP retournée par l'API (code != 200)."""

    def __init__(self, status_code: int, detail):
        super().__init__(f"Erreur {status_code} : {detail}")
        self.status_code = status_code
        self.detail = detail


class OlistClient:
    def __init__(
        self,
        url: str = "http://localhost:8000",
        api_key: str | None = None,
        http: httpx.Client | None = None,
    ):
        self.http = http or httpx.Client(base_url=url, timeout=120.0)
        self.api_key = api_key

    def _headers(self) -> dict[str, str]:
        return {"X-API-Key": self.api_key} if self.api_key else {}

    def _post(self, path: str, body: dict | None = None) -> dict:
        r = self.http.post(path, json=body, headers=self._headers())
        if r.status_code != 200:
            is_json = r.headers.get("content-type", "").startswith("application/json")
            detail = r.json().get("detail") if is_json else r.text
            raise APIError(r.status_code, detail)
        return r.json()

    def _get(self, path: str, params: dict | None = None) -> dict | list:
        r = self.http.get(path, params=params, headers=self._headers())
        if r.status_code != 200:
            is_json = r.headers.get("content-type", "").startswith("application/json")
            detail = r.json().get("detail") if is_json else r.text
            raise APIError(r.status_code, detail)
        return r.json()

    def health(self) -> dict:
        return self._get("/health")  # type: ignore[return-value]

    def stats(self) -> dict:
        return self._get("/stats")  # type: ignore[return-value]

    def whoami(self) -> dict:
        return self._get("/v1/whoami")  # type: ignore[return-value]

    def predict(self, order: dict) -> dict:
        return self._post("/v1/predict", order)

    def explain(self, order: dict) -> dict:
        return self._post("/v1/explain", order)

    def alerts(self, limit: int = 50, only_alerts: bool = True) -> list[dict]:
        return self._get("/v1/alerts", params={"limit": limit, "only_alerts": only_alerts})  # type: ignore[return-value]

    def question(self, question: str) -> dict:
        return self._post("/v1/question", {"question": question})

    def claim(self, message: str) -> dict:
        return self._post("/v1/claim", {"message": message})

    def reindex(self) -> dict:
        return self._post("/v1/reindex")
