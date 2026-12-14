import json
import math

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from loanguard.schemas import LoanApplication
from ui.data import field, load_model, report, serving_config
from ui.labels import FEATURE_LABELS
from ui.sections.score import PRESETS, REVIEW_FRACTION, verdict
from ui.theme import ROOT


@pytest.mark.parametrize("path", sorted((ROOT / "reports").glob("*.json")), ids=lambda p: p.name)
def test_json_report_loader_parity(path):
    assert report(path.name) == json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", sorted((ROOT / "reports").glob("*.csv")), ids=lambda p: p.name)
def test_csv_report_loader_parity(path):
    pd.testing.assert_frame_equal(report(path.name), pd.read_csv(path))


def test_serving_artifacts_and_report_schemas():
    config = serving_config()
    assert config == json.loads((ROOT / "processed/serving_config.json").read_text(encoding="utf-8"))
    assert config["threshold"] == report("decision.json")["threshold_selected_on_val"]
    assert set(load_model().spec.columns).issubset(FEATURE_LABELS)
    assert report("missing.json") is None
    assert report("baselines.csv", "missing") is None
    assert field(None, "metrics", "auc") is None


def test_presets_and_historical_cutoff():
    threshold = serving_config()["threshold"]
    applications = [LoanApplication.model_validate(row) for row in PRESETS.values()]
    results = load_model().score(applications)
    assert [verdict(result["probability"], threshold)[0] for result in results] == [
        "Approve", "Manual review", "Decline",
    ]
    assert not any(result["policy"]["requires_review"] for result in results)
    assert verdict(threshold * REVIEW_FRACTION, threshold)[0] == "Manual review"
    assert verdict(math.nextafter(threshold, 0), threshold)[0] == "Manual review"
    assert verdict(threshold, threshold)[0] == "Decline"


def test_streamlit_loads_scores_and_renders_each_section():
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=45)
    app.query_params["loan_amnt"] = "17500"
    app.run()
    assert not app.exception
    assert app.slider(key="score_loan_amnt").value == 17500
    assert app.session_state["score_previous"][0]["loan_amnt"] == 17500
    assert any("Approve" in node.value for node in app.markdown)
    assert any("0.724" in node.value for node in app.markdown)

    next(node for node in app.button if node.label == "Borderline").click().run()
    assert not app.exception
    assert app.session_state["score_delta"] > 0
    assert "17500" in app.query_params["loan_amnt"]
    assert any("Manual review" in node.value for node in app.markdown)

    next(node for node in app.button if node.label == "Read the seven audit findings").click().run()
    assert not app.exception
    assert len(app.header) == 7
    for label, value in [
        ("Probability variant", "Class-weighted"), ("Feature availability", "Post-loan leakage"),
        ("Geographic proxy", "Masked ZIP"),
    ]:
        next(node for node in app.radio if node.label == label).set_value(value).run()
        assert not app.exception
    assert any("Total payments received" in node.value for node in app.markdown)

    app.radio(key="section").set_value("Limits & method").run()
    assert not app.exception
    assert any("Where the evidence stops" in node.value for node in app.header)
    app.radio(key="section").set_value("Score").run()
    assert not app.exception
    assert app.slider(key="score_loan_amnt").value == 17500


def test_policy_lab_cutoffs_and_loss_assumption_update_the_metrics():
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=45).run()
    app.radio(key="section").set_value("Policy lab").run()
    assert not app.exception
    assert app.slider(key="policy_cutoff_a").value == 40
    assert app.slider(key="policy_cutoff_b").value == 50
    before = {metric.label: metric.value for metric in app.metric}

    app.slider(key="policy_lgd").set_value(100.0).run()
    assert not app.exception
    after = {metric.label: metric.value for metric in app.metric}
    assert after["Approval change"] == before["Approval change"]
    assert after["Observed defaults in switched loans"] == before["Observed defaults in switched loans"]
    assert after["Estimated cost change"] != before["Estimated cost change"]

    app.slider(key="policy_cutoff_b").set_value(40).run()
    assert not app.exception
    same = {metric.label: metric.value for metric in app.metric}
    assert same["Approval change"] == "0 loans"
    assert same["Observed defaults in switched loans"] == "—"
    assert same["Estimated cost change"] == "$0"


def test_missing_bundle_and_reports_show_recovery_commands(monkeypatch):
    from ui.sections import audit, score

    monkeypatch.setattr(score, "serving_config", dict)
    monkeypatch.setattr(audit, "report", lambda *args: None)
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=45).run()
    assert not app.exception
    assert any("build_serving_bundle.py" in node.value for node in app.info)
    app.radio(key="section").set_value("Audit").run()
    assert not app.exception
    assert len(app.header) == 7
    assert any("run_baselines.py" in node.value for node in app.info)
