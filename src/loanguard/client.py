"""Server-side HTTP client; the UI never loads model artifacts."""
import os

import requests


class ApiClient:
    def __init__(self, base_url=None, key=None):
        self.base_url = (base_url or os.getenv("API_URL", "http://127.0.0.1:8000")).rstrip("/")
        self.key = key if key is not None else os.getenv("API_KEY", "")

    def request(self, method, path, *, monitor_key=None, **kwargs):
        headers = {"X-API-Key": self.key}
        if monitor_key:
            headers["X-Monitoring-Key"] = monitor_key
        response = requests.request(
            method, self.base_url + path, headers=headers, timeout=(5, 120), **kwargs
        )
        if not response.ok:
            try:
                detail = response.json().get("detail", response.reason)
            except ValueError:
                detail = response.reason
            raise RuntimeError(f"API {response.status_code}: {detail}")
        return response

    def get(self, path, **kwargs):
        return self.request("GET", path, **kwargs).json()

    def post(self, path, payload):
        return self.request("POST", path, json=payload).json()
