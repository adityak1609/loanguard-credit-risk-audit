"""Deploy the tested commit to existing Render services, then smoke-test it."""
import os
import sys
import time

import requests

from smoke_test import smoke


def deploy(service, revision):
    base = f"https://api.render.com/v1/services/{service}/deploys"
    headers = {"Authorization": f"Bearer {os.environ['RENDER_API_TOKEN']}"}
    response = requests.post(base, headers=headers, json={"commitId": revision}, timeout=30)
    response.raise_for_status()
    deploy_id = response.json()["id"]
    for _ in range(120):
        response = requests.get(f"{base}/{deploy_id}", headers=headers, timeout=30)
        response.raise_for_status()
        status = response.json()["status"]
        print(f"{service}: {status}", flush=True)
        if status == "live":
            return
        if status in ("build_failed", "update_failed", "pre_deploy_failed", "canceled", "deactivated"):
            raise RuntimeError(f"Render deploy failed: {status}")
        time.sleep(10)
    raise TimeoutError("Render deployment did not become live within 20 minutes")


if __name__ == "__main__":
    revision = os.environ["GITHUB_SHA"]
    deploy(os.environ["RENDER_API_SERVICE_ID"], revision)
    smoke(os.environ["API_URL"], os.environ["API_KEY"], revision)
    deploy(os.environ["RENDER_APP_SERVICE_ID"], revision)
    response = requests.get(os.environ["APP_URL"].rstrip("/") + "/_stcore/health", timeout=30)
    response.raise_for_status()
    print("API and Streamlit deployments passed smoke checks.")
    sys.exit(0)
