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

# Regression profile that previously received an unsupported approval.
UNSUPPORTED = {
    **EXAMPLE, "annual_inc": 1000, "fico_range_low": 300, "emp_length": 0,
    "open_acc": 1, "int_rate": 2, "revol_bal": 500, "grade": "G",
    "purpose": "house", "term_months": 60,
}
SCORE_BAND_APPLICATION = {
    **EXAMPLE, "loan_amnt": 17500., "annual_inc": 40000., "int_rate": 13., "dti": 30.,
    "fico_range_low": 660, "inq_last_6mths": 4, "term_months": 60,
}


def test_reported_profile_requires_review_without_altering_model_probability(client):
    result = client.post("/predict", json=UNSUPPORTED).json()
    assert result["probability"] == pytest.approx(0.21451787648970747)
    assert result["model_decision"] == "approve"
    assert result["decision"] == "manual_review"
    assert result["risk_band"] == "unassessed"
    assert result["assessment_status"] == "review_required"
    assert result["policy"]["monthly_income"] == pytest.approx(1000 / 12)
    assert result["policy"]["monthly_payment"] == pytest.approx(175.27760053244)
    codes = {r["code"] for r in result["policy"]["reasons"]}
    fields = {r["field"] for r in result["policy"]["reasons"]}
    assert {"PAYMENT_EXCEEDS_INCOME", "GRADE_RATE_MISMATCH", "OUTSIDE_TRAINING_RANGE"} <= codes
    assert {"annual_inc", "fico_range_low", "loan_to_income", "installment_to_monthly_income"} <= fields


@pytest.mark.parametrize("update", [
    {"annual_inc": 1}, {"annual_inc": 1000}, {"fico_range_low": 300},
    {"fico_range_low": 850}, {"grade": "G", "int_rate": 2},
    {"loan_amnt": 40000, "annual_inc": 18000},
])
def test_extreme_applications_never_auto_approve_or_decline(client, update):
    result = client.post("/predict", json={**EXAMPLE, **update}).json()
    assert result["decision"] == "manual_review"
    assert result["policy"]["requires_review"]
    assert result["risk_band"] == "unassessed"


def test_zero_income_is_validation_error(client):
    response = client.post("/predict", json={**EXAMPLE, "annual_inc": 0})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"][-1] == "annual_inc"


def test_normal_application_remains_supported(client):
    result = client.post("/predict", json=EXAMPLE).json()
    assert result["decision"] == result["model_decision"] == "approve"
    assert result["risk_band"] == "low"
    assert result["assessment_status"] == "within_reference"
    assert result["policy"]["reasons"] == []


def test_unsupported_high_score_abstains_instead_of_declining(client, monkeypatch):
    bundle = client.app.state.service.bundle()
    monkeypatch.setattr(bundle, "x", np.array([0., 1.]))
    monkeypatch.setattr(bundle, "y", np.array([0., 1.]))
    monkeypatch.setattr(bundle.model, "predict", lambda *a, **k: np.array([.95]))
    result = bundle.score([LoanApplication.model_validate(UNSUPPORTED)], explain=False)[0]
    assert result["probability"] == .95
    assert result["model_decision"] == "decline"
    assert result["decision"] == "manual_review"


@pytest.mark.parametrize("interest", [0., 1e-14, 1e-10])
def test_installment_stable_at_near_zero_rates(interest):
    app = LoanApplication.model_validate({**EXAMPLE, "int_rate": interest})
    frame = application_frame([app])
    assert np.isfinite(frame.installment.iloc[0])
    assert frame.installment.iloc[0] == pytest.approx(10000 / 36)


def test_payment_equal_to_income_requires_review(client):
    result = client.post("/predict", json={**EXAMPLE, "loan_amnt": 3600, "annual_inc": 1200,
                                          "int_rate": 0, "term_months": 36}).json()
    assert result["policy"]["payment_to_income"] == 1
    assert "PAYMENT_EXCEEDS_INCOME" in [r["code"] for r in result["policy"]["reasons"]]


def test_numeric_reference_boundaries_are_inclusive(client):
    from loanguard.features import engineer
    from loanguard.policy import assess
    bundle = client.app.state.service.bundle()
    app = LoanApplication.model_validate(EXAMPLE)
    row = engineer(application_frame([app])).iloc[0].copy()
    bounds = bundle.manifest["input_ranges"]["fico_range_low"]
    for value, expected in [(bounds["low"], False), (bounds["high"], False),
                            (bounds["low"] - 1, True), (bounds["high"] + 1, True)]:
        row["fico_range_low"] = value
        policy = assess(app, row, bundle.manifest, bundle.profile)
        assert any(r["field"] == "fico_range_low" for r in policy["reasons"]) == expected


def test_unseen_training_category_requires_review(client, monkeypatch):
    from copy import deepcopy
    bundle = client.app.state.service.bundle()
    profile = deepcopy(bundle.profile)
    profile["categorical"]["purpose"].pop("house", None)
    monkeypatch.setattr(bundle, "profile", profile)
    result = client.post("/predict", json={**EXAMPLE, "purpose": "house"}).json()
    assert result["decision"] == "manual_review"
    assert any(r["code"] == "UNSEEN_CATEGORY" for r in result["policy"]["reasons"])


def test_batch_csv_preserves_review_reasons_and_probability_separation(client):
    data = pd.DataFrame([EXAMPLE, UNSUPPORTED, {**EXAMPLE, "annual_inc": 0}]).to_csv(index=False)
    response = client.post("/predict/batch/csv", files={"file": ("book.csv", data, "text/csv")})
    assert response.status_code == 200
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        scored = pd.read_csv(archive.open("scored.csv"))
        summary = json.loads(archive.read("summary.json"))
        assert summary["flagged_for_review"] == 1
        assert summary["invalid"] == 1
        row = scored.iloc[1]
        assert row.decision == "manual_review"
        assert row.model_decision == "approve"
        assert row.risk_band == "unassessed"
        assert "monthly" in row.top_reason.lower()
        assert "grade G" in row.review_reasons


def test_sensitivity_rechecks_every_unsupported_scenario(client):
    result = client.post("/sensitivity", json={"application": UNSUPPORTED}).json()
    assert all(r["decision"] == "manual_review" for r in result["scenarios"])
    assert all(r["policy"]["requires_review"] for r in result["scenarios"])


def test_portfolio_excludes_unsupported_estimates(client):
    result = client.post("/portfolio/simulate", json={"rows": [EXAMPLE, UNSUPPORTED]}).json()
    assert result["n"] == 1
    assert result["submitted"] == 2
    assert result["excluded_for_review"][0]["row"] == 2
    empty = client.post("/portfolio/simulate", json={"rows": [UNSUPPORTED]}).json()
    assert empty["n"] == 0
    assert "savings_vs_approve_all" not in empty


def test_legacy_decisions_excluded_from_current_monitoring(client):
    from loanguard.monitoring import summarize
    bundle = client.app.state.service.bundle()
    fresh = client.post("/predict", json=UNSUPPORTED).json()
    legacy = {**fresh}
    legacy.pop("policy")
    rows = [{"model_version": fresh["model_version"], "source": "single",
             "inputs": UNSUPPORTED, "output": output} for output in (fresh, legacy)]
    report = summarize(rows, [], bundle, 30, 30, False)
    assert report["predictions"] == 1
    assert report["flagged_for_review"] == 1
    assert report["excluded_older_policy_predictions"] == 1


def test_manual_review_breakdown_in_batch_export_and_monitoring(client):
    applications = [SCORE_BAND_APPLICATION, UNSUPPORTED]
    before = client.get("/monitoring").json()
    response = client.post("/predict/batch", json={"rows": applications})
    assert response.status_code == 200
    batch = response.json()
    counts = {"reference_checks": 1, "score_band": 1}
    assert batch["flagged_for_review"] == 2
    assert batch["review_breakdown"] == counts

    csv = pd.DataFrame(applications).to_csv(index=False)
    response = client.post("/predict/batch/csv", files={"file": ("book.csv", csv, "text/csv")})
    assert response.status_code == 200
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        summary = json.loads(archive.read("summary.json"))
        assert summary["flagged_for_review"] == 2
        assert summary["review_breakdown"] == counts
        scored = pd.read_csv(archive.open("scored.csv"))
    assert scored.decision.tolist() == ["manual_review", "manual_review"]
    assert scored.review_cause.tolist() == ["score_band", "reference_checks"]
    assert scored.review_required.tolist() == [False, True]
    assert "score band" in scored.iloc[0].top_reason

    report = client.get("/monitoring").json()
    assert report["flagged_for_review"] - before["flagged_for_review"] == 4
    for cause in counts:
        assert report["review_breakdown"][cause] - before["review_breakdown"][cause] == 2


def test_prepricing_comparison_really_excludes_pricing_inputs(client):
    from loanguard.features import FEATURE_SETS, FeatureSpec
    numeric, categorical = FEATURE_SETS["applicant_prepricing"]
    spec = FeatureSpec("applicant_prepricing", numeric, categorical)
    assert not {"grade", "sub_grade", "int_rate", "installment",
                "installment_to_monthly_income"}.intersection(spec.numeric)
    assert "int_rate" not in spec.request_fields()
    comparison = client.get("/audit").json()["model_comparison"]
    assert {r["model"] for r in comparison["models"]} == {"full", "applicant_only", "applicant_prepricing"}
    assert comparison["test_rows"] == 201803


def test_ui_reproduces_unsupported_profile_without_low_risk_badge(client, monkeypatch):
    from loanguard.client import ApiClient
    from streamlit.testing.v1 import AppTest

    def request(self, method, path, monitor_key=None, **kwargs):
        response = client.request(method, path, **kwargs)
        response.raise_for_status()
        return response

    monkeypatch.setattr(ApiClient, "request", request)
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
    values = {"Annual Income ($)": 1000., "FICO Credit Score": 300,
              "Open Accounts": 1, "Interest Rate (%)": 2., "Revolving Balance ($)": 500.}
    for widget in app.number_input:
        if widget.label in values:
            widget.set_value(values[widget.label])
    for widget in app.selectbox:
        if widget.label == "Loan Grade":
            widget.set_value("G")
        elif widget.label == "Loan Purpose":
            widget.set_value("house")
        elif widget.label == "Term (months)":
            widget.set_value(60)
    app.button[0].click().run()
    assert not app.exception
    result = app.session_state["assessment"]
    assert result["decision"] == "manual_review"
    markup = "\n".join(item.value for item in app.markdown)
    assert "Automatic decision withheld" in markup
    assert 'risk-chip low' not in markup
    assert "grade G" in markup
    assert any("outside supported conditions" in expander.label for expander in app.expander)
    app.button[1].click().run()
    assert not app.exception
    assert all(r["decision"] == "manual_review" for r in app.session_state["sensitivity"]["scenarios"])


def test_ui_clears_results_from_previous_policy(client, monkeypatch):
    from loanguard.client import ApiClient
    from streamlit.testing.v1 import AppTest

    def request(self, method, path, monitor_key=None, **kwargs):
        response = client.request(method, path, **kwargs)
        response.raise_for_status()
        return response

    monkeypatch.setattr(ApiClient, "request", request)
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30)
    app.session_state["workspace_version"] = ("loanguard-v1", "old-policy")
    app.session_state["assessment"] = {"decision": "approve"}
    app.session_state["batch_result"] = {"archive": b"old-export"}
    app.run()
    assert not app.exception
    assert "assessment" not in app.session_state
    assert "batch_result" not in app.session_state


def test_ui_restores_scored_profile_after_navigation(client, monkeypatch):
    from loanguard.client import ApiClient
    from streamlit.testing.v1 import AppTest

    def request(self, method, path, monitor_key=None, **kwargs):
        response = client.request(method, path, **kwargs)
        response.raise_for_status()
        return response

    monkeypatch.setattr(ApiClient, "request", request)
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
    for field in ("loan_amnt", "annual_inc", "int_rate", "dti", "fico_range_low", "inq_last_6mths"):
        app.number_input(key=f"assessment_{field}").set_value(SCORE_BAND_APPLICATION[field])
    for field in ("term_months", "emp_length"):
        app.selectbox(key=f"assessment_{field}").set_value(SCORE_BAND_APPLICATION[field])
    app.text_input(key="assessment_addr_state").set_value("CA")
    app.button[0].click().run()
    assert not app.exception
    assert app.session_state["assessment"]["decision"] == "manual_review"
    assert not app.session_state["assessment"]["policy"]["requires_review"]
    app.radio[0].set_value("Model audit").run()
    app.radio[0].set_value("Assessment").run()
    assert not app.exception
    assert app.number_input(key="assessment_loan_amnt").value == 17500.
    assert app.selectbox(key="assessment_term_months").value == 60
    assert app.text_input(key="assessment_addr_state").value == "CA"
    markup = "\n".join(item.value for item in app.markdown)
    assert "$17,500.00" in markup
    assert "60 months" in markup
    assert "UTC" in markup
    assert "falls within the manual-review score band" in markup
    for driver in app.session_state["assessment"]["drivers"][:3]:
        assert "- " + driver["reason"] in markup.splitlines()


def test_ui_batch_exports_follow_current_upload(client, monkeypatch):
    from loanguard.client import ApiClient
    from streamlit.testing.v1 import AppTest

    fail_scoring = False

    def request(self, method, path, monitor_key=None, **kwargs):
        if path == "/predict/batch/csv" and fail_scoring:
            raise RuntimeError("Batch scoring failed")
        response = client.request(method, path, **kwargs)
        response.raise_for_status()
        return response

    def download_labels():
        return {button.label for button in app.get("download_button")}

    monkeypatch.setattr(ApiClient, "request", request)
    data = client.get("/predict/template").content
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
    app.radio[0].set_value("Batch scoring").run()
    app.file_uploader[0].set_value(("book.csv", data, "text/csv")).run()
    app.button[0].click().run()
    assert not app.exception
    assert "Download complete results" in download_labels()
    assert any(item.value == "book.csv" for item in app.text)

    # A new file with the same name must invalidate results from the old content.
    app.file_uploader[0].set_value(("book.csv", data + b"\n", "text/csv")).run()
    assert download_labels() == {"Download CSV template"}
    assert not app.info
    app.button[0].click().run()
    assert "Download complete results" in download_labels()

    fail_scoring = True
    app.button[0].click().run()
    assert any("Batch scoring failed" in item.value for item in app.error)
    assert download_labels() == {"Download CSV template"}

    fail_scoring = False
    app.button[0].click().run()
    assert "Download complete results" in download_labels()
    app.file_uploader[0].clear().run()
    assert not app.exception
    assert download_labels() == {"Download CSV template"}
    assert "batch_result" not in app.session_state
