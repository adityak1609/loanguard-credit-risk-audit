import io
import json
import shutil
import zipfile

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from loanguard.api import MAX_BODY, create_app
from loanguard.config import ROOT
from loanguard.portfolio import simulate
from loanguard.registry import Registry, load_manifest
from loanguard.schemas import EXAMPLE, LoanApplication, application_frame
from loanguard.service import Bundle
from loanguard.storage import Store


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    path = tmp_path_factory.mktemp("telemetry") / "predictions.db"
    with TestClient(create_app(database_url=f"sqlite:///{path}", api_key="",
                               monitoring_key="", rate_limit=0)) as test_client:
        yield test_client


def test_native_booster_and_json_calibration_match_original(client):
    bundle = client.app.state.service.bundle()
    apps = [LoanApplication.model_validate({**EXAMPLE, "loan_amnt": value}) for value in (5000, 10000, 35000)]
    frame = bundle.spec.transform(application_frame(apps))
    legacy_model = joblib.load(ROOT / "processed/lgbm_model.pkl")
    legacy_calibrator = joblib.load(ROOT / "processed/calibrator.pkl")
    expected = legacy_calibrator.predict(legacy_model.predict_proba(frame)[:, 1])
    actual = [p["probability"] for p in bundle.score(apps)]
    np.testing.assert_allclose(actual, expected, rtol=1e-12)


def test_predict_contract_and_explainer_reuse(client):
    explainer = client.app.state.service.bundle().explainer
    info = client.get("/model-info").json()
    response = client.post("/predict", json=EXAMPLE)
    assert response.status_code == 200
    result = response.json()
    assert result["model_version"] == info["model_version"]
    assert result["thresholds"] == info["thresholds"]
    assert result["drivers"][0]["reason_code"]
    assert client.app.state.service.bundle().explainer is explainer
    assert "/predict" in client.get("/openapi.json").json()["paths"]


@pytest.mark.parametrize("update", [
    {"open_acc": 26}, {"mort_acc": 26}, {"int_rate": -1}, {"term_months": 48},
    {"annual_inc": "NaN"}, {"grade": "Z"}, {"unknown_feature": 1},
])
def test_invalid_application_rejected(client, update):
    assert client.post("/predict", json={**EXAMPLE, **update}).status_code == 422


def test_soft_training_range_and_zero_interest(client):
    application = LoanApplication.model_validate({**EXAMPLE, "annual_inc": 1000, "int_rate": 0})
    frame = application_frame([application])
    assert frame.installment.iloc[0] == pytest.approx(10000 / 36)
    result = client.post("/predict", json=application.model_dump()).json()
    assert any("Annual income" in warning for warning in result["warnings"])


def test_decision_boundaries(client, monkeypatch):
    bundle = client.app.state.service.bundle()
    lower = bundle.manifest["thresholds"]["approve_below"]
    upper = bundle.manifest["thresholds"]["decline_at"]
    monkeypatch.setattr(bundle, "x", np.array([0., 1.]))
    monkeypatch.setattr(bundle, "y", np.array([0., 1.]))
    monkeypatch.setattr(bundle.model, "predict", lambda *a, **k: np.array([lower - .001, lower, upper]))
    app = LoanApplication.model_validate(EXAMPLE)
    outputs = bundle.score([app] * 3, explain=False)
    assert [r["decision"] for r in outputs] == ["approve", "manual_review", "decline"]


def test_batch_isolates_errors_and_csv_template_roundtrips(client):
    result = client.post("/predict/batch", json={"rows": [EXAMPLE, {**EXAMPLE, "open_acc": 99}]}).json()
    assert result["scored"] == 1
    assert result["results"][0]["row"] == 1
    assert result["errors"][0]["row"] == 2
    csv_data = client.get("/predict/template").content
    response = client.post("/predict/batch/csv", files={"file": ("loans.csv", csv_data, "text/csv")})
    assert response.status_code == 200
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert json.loads(archive.read("summary.json"))["scored"] == 1
        assert pd.read_csv(archive.open("scored.csv")).decision.iloc[0] == "approve"


def test_oversized_request_rejected(client):
    response = client.post("/predict", content=b"x" * (MAX_BODY + 1))
    assert response.status_code == 413


def test_sensitivity_keeps_grade_rate_and_excludes_monitoring(client):
    before = client.get("/monitoring").json()["predictions"]
    result = client.post("/sensitivity", json={"application": EXAMPLE}).json()
    assert len(result["scenarios"]) == 3
    rows, _, _ = client.app.state.store.recent()
    sensitivity = [row["inputs"] for row in rows if row["source"] == "sensitivity"]
    assert all(row["grade"] == EXAMPLE["grade"] and row["int_rate"] == EXAMPLE["int_rate"] for row in sensitivity)
    assert client.get("/monitoring").json()["predictions"] == before


def test_audit_and_portfolio(client):
    report = client.get("/audit")
    assert report.status_code == 200
    assert report.json()["leakage_demo"]["leaky_auc"] > .99
    result = client.post("/portfolio/simulate", json={}).json()
    assert result["n"] == 3000
    assert result["mode"] == "observed_outcomes"
    assert len(result["curve"]) == 101
    assert result["savings_vs_approve_all"] >= 0


def test_portfolio_expected_cost_and_endpoints():
    frame = pd.DataFrame({"probability": [.1, .9], "loan_amnt": [100, 100],
                          "forgone_interest": [20, 20]})
    result = simulate(frame, .5, 1)
    assert result["policy_cost"] == pytest.approx(7)
    assert result["approve_all_cost"] == pytest.approx(50)
    assert result["approval_rate"] == .5
    frame["probability"] = [0, 1]
    assert simulate(frame, 0, 1)["curve"][-1]["approval_rate"] == 1


def test_telemetry_persists_on_reconnect(client):
    url = str(client.app.state.store.engine.url)
    store = Store(url)
    rows, _, _ = store.recent()
    assert rows and rows[0]["inputs"]["loan_amnt"] > 0
    store.engine.dispose()


def test_authentication_rate_limits_and_monitor_key(tmp_path):
    with TestClient(create_app(database_url=f"sqlite:///{tmp_path / 'auth.db'}",
                               api_key="test-key", monitoring_key="operator", rate_limit=2)) as client:
        assert client.get("/health").status_code == 200
        assert client.post("/predict", json=EXAMPLE).status_code == 401
        headers = {"X-API-Key": "test-key"}
        assert client.get("/monitoring", headers=headers).status_code == 403
        assert client.get("/monitoring", headers={**headers, "X-Monitoring-Key": "operator"}).status_code == 200
        assert client.get("/model-info", headers=headers).status_code == 429


def test_manifest_tampering_and_registry_rollback(tmp_path):
    directory = tmp_path / "bundle"
    directory.mkdir()
    original = ROOT / "processed/manifest.json"
    manifest = load_manifest(original)
    for name in manifest["artifacts"]:
        shutil.copyfile(original.parent / name, directory / name)
    manifest["model_version"] = "candidate"
    path = directory / "manifest.json"
    path.write_text(json.dumps(manifest))
    registry_path = tmp_path / "registry.json"
    registry_path.write_text(json.dumps({"champion": "loanguard-v1", "previous": None,
                                        "challenger": None, "versions": {"loanguard-v1": str(original)}}))
    registry = Registry(registry_path)
    registry.change("register", manifest_path=path)
    registry.change("shadow", "candidate")
    assert registry.read()["champion"] == "loanguard-v1"
    registry.change("promote", "candidate")
    assert registry.change("rollback")["champion"] == "loanguard-v1"
    with pytest.raises(ValueError, match="already registered"):
        registry.change("register", manifest_path=path)
    with (directory / "calibration.json").open("a") as output:
        output.write(" ")
    with pytest.raises(ValueError, match="checksum"):
        Bundle(path)


def test_input_schema_rejects_nonfinite_values():
    with pytest.raises(ValidationError):
        LoanApplication.model_validate({**EXAMPLE, "annual_inc": float("inf")})


def test_streamlit_pages_and_assessment_use_api(client, monkeypatch):
    from loanguard.client import ApiClient
    from streamlit.testing.v1 import AppTest

    def request(self, method, path, monitor_key=None, **kwargs):
        response = client.request(method, path, **kwargs)
        response.raise_for_status()
        return response

    monkeypatch.setattr(ApiClient, "request", request)
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert "assessment" in app.session_state
    for page in ["Batch scoring", "Portfolio simulator", "Model audit", "Monitoring"]:
        app.radio[0].set_value(page).run()
        assert not app.exception, page
