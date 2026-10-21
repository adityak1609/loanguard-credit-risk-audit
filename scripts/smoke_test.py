"""Check a running API, including a real prediction and optional release revision."""
import argparse
import os
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from loanguard.schemas import EXAMPLE


def smoke(url, key="", revision=None, attempts=12):
    headers = {"X-API-Key": key} if key else {}
    for attempt in range(attempts):
        try:
            response = requests.get(url.rstrip("/") + "/health", timeout=10)
            response.raise_for_status()
            health = response.json()
            if revision and health["revision"] != revision:
                raise RuntimeError("Serving revision does not match tested commit")
            response = requests.post(url.rstrip("/") + "/predict", json=EXAMPLE,
                                     headers=headers, timeout=60)
            response.raise_for_status()
            result = response.json()
            assert 0 <= result["probability"] <= 1
            assert result["model_version"] == health["model_version"]
            assert result["decision"] in ("approve", "manual_review", "decline")
            assert result["drivers"]
            print(f"Smoke passed: {health['model_version']} / {health['revision']}")
            return
        except (requests.RequestException, ValueError, KeyError, RuntimeError, AssertionError):
            if attempt == attempts - 1:
                raise
            time.sleep(5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=os.getenv("API_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--revision")
    args = parser.parse_args()
    smoke(args.url, os.getenv("API_KEY", ""), args.revision)
