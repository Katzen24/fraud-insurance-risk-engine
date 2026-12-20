from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import requests


class ApiError(RuntimeError):
    pass


@dataclass
class RiskApiClient:
    base_url: str = os.environ.get("API_URL", "http://127.0.0.1:8000")
    timeout: float = 30.0

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        url = f"{self.base_url.rstrip('/')}{path}"
        try:
            response = requests.request(method, url, timeout=self.timeout, **kwargs)
        except requests.RequestException as exc:
            raise ApiError(f"Cannot reach the API at {self.base_url}: {exc}") from exc
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise ApiError(f"{method} {path} failed ({response.status_code}): {detail}")
        return response.json()

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def kpis(self) -> dict[str, Any]:
        return self._request("GET", "/kpis")

    def high_risk(self, **params: Any) -> list[dict[str, Any]]:
        clean = {k: v for k, v in params.items() if v not in (None, "", "all")}
        return self._request("GET", "/cases/high-risk", params=clean)

    def metrics(self) -> dict[str, Any]:
        return self._request("GET", "/models/metrics")

    def importance(self, model: str) -> list[dict[str, Any]]:
        return self._request("GET", "/models/importance", params={"model": model})

    def pr_curve(self, model: str) -> list[dict[str, Any]]:
        return self._request("GET", "/models/pr-curve", params={"model": model})

    def claim_schema(self) -> dict[str, Any]:
        return self._request("GET", "/models/claim-schema")

    def segments(self) -> list[dict[str, Any]]:
        return self._request("GET", "/segments")

    def data_quality(self) -> list[dict[str, Any]]:
        return self._request("GET", "/data-quality")

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/predict", json=payload)
