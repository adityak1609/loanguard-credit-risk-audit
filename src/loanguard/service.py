"""The only model-scoring path, shared by HTTP and operator tools."""
from __future__ import annotations

import json
import logging
import threading
import uuid
from datetime import datetime, timezone

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from pydantic import ValidationError

from .config import GRADE_MAP
from .features import FeatureSpec
from .registry import Registry, load_manifest
from .schemas import LoanApplication, Prediction, application_frame

logger = logging.getLogger("loanguard")
LABELS = {
    "loan_amnt": "Loan amount", "annual_inc": "Annual income", "dti": "Debt-to-income ratio",
    "emp_length": "Employment history", "fico_range_low": "FICO credit score",
    "open_acc": "Open credit accounts", "revol_util": "Revolving credit utilization",
    "revol_bal": "Revolving credit balance", "mort_acc": "Mortgage accounts",
    "pub_rec": "Public records", "total_acc": "Total credit accounts",
    "delinq_2yrs": "Delinquencies in the past two years",
    "inq_last_6mths": "Recent credit inquiries", "installment": "Monthly loan payment",
    "loan_to_income": "Loan amount relative to income",
    "installment_to_monthly_income": "Monthly payment relative to income",
    "revol_bal_to_income": "Revolving balance relative to income",
    "log_annual_inc": "Annual income (log scale)", "credit_history_years": "Credit history length",
    "term_months": "Loan term", "grade": "LendingClub grade", "sub_grade": "LendingClub sub-grade",
    "int_rate": "Interest rate",
}


def feature_label(name, value):
    if name in LABELS:
        return LABELS[name]
    for prefix, label in (("purpose_", "Loan purpose"), ("home_ownership_", "Home ownership"),
                          ("verification_status_", "Income verification")):
        if name.startswith(prefix):
            category = name.removeprefix(prefix).replace("_", " ").lower()
            return f"{label} {'is' if value else 'is not'} {category}"
    return name.replace("_", " ").capitalize()


class Bundle:
    def __init__(self, manifest_path):
        self.manifest = load_manifest(manifest_path)
        self.directory = manifest_path.parent
        self.spec = FeatureSpec.load(self.directory / "feature_spec.json")
        fields = set(LoanApplication.model_fields) - {"application_id", "addr_state", "zip_code"}
        if self.spec.request_fields() != fields:
            raise ValueError("Model input contract differs from API contract")
        self.model = lgb.Booster(model_file=str(self.directory / "booster.txt"))
        # LightGBM replaces whitespace with underscores in its native feature names.
        if self.model.feature_name() != [name.replace(" ", "_") for name in self.spec.columns]:
            raise ValueError("Booster feature order does not match FeatureSpec")
        calibration = json.loads((self.directory / "calibration.json").read_text())
        self.x = np.array(calibration["x"], dtype=float)
        self.y = np.array(calibration["y"], dtype=float)
        if (len(self.x) < 2 or len(self.x) != len(self.y) or
                not np.isfinite(self.x).all() or not np.isfinite(self.y).all() or
                not np.all(np.diff(self.x) > 0) or not np.all(np.diff(self.y) >= 0) or
                np.any((self.y < 0) | (self.y > 1))):
            raise ValueError("Invalid isotonic calibration table")
        self.profile = json.loads((self.directory / "training_profile.json").read_text())
        self.explainer = shap.TreeExplainer(self.model)  # Once per loaded version.
        self.lock = threading.Lock()

    def warnings(self, application):
        data = application.model_dump()
        warnings = []
        for name, interval in self.manifest["input_ranges"].items():
            value = data.get(name)
            if isinstance(value, (float, int)) and not interval["low"] <= value <= interval["high"]:
                warnings.append(
                    f"{feature_label(name, value)} is outside the training 1st–99th percentile "
                    f"range ({interval['low']:.2f}–{interval['high']:.2f})."
                )
        grade = str(GRADE_MAP[data["grade"]])
        lo, hi = self.manifest["interest_ranges_by_grade"][grade]
        if not lo <= data["int_rate"] <= hi:
            warnings.append(f"Interest rate is unusual for grade {data['grade']} "
                            f"(training range {lo:.2f}–{hi:.2f}%).")
        return warnings

    def score(self, applications, explain=True):
        frame = self.spec.transform(application_frame(applications))
        with self.lock:
            raw = self.model.predict(frame, num_threads=1)
            probabilities = np.interp(raw, self.x, self.y)
            values = self.explainer.shap_values(frame) if explain else None
        if isinstance(values, list):
            values = values[1]
        thresholds = self.manifest["thresholds"]
        outputs = []
        for index, (application, probability) in enumerate(zip(applications, probabilities)):
            if probability < thresholds["approve_below"]:
                decision, band = "approve", "low"
            elif probability < thresholds["decline_at"]:
                decision, band = "manual_review", "medium"
            else:
                decision, band = "decline", "high"
            drivers = []
            if explain:
                for column in np.argsort(np.abs(values[index]))[::-1][:12]:
                    name = frame.columns[column]
                    value = float(frame.iloc[index, column])
                    contribution = float(values[index][column])
                    label = feature_label(name, value)
                    direction = "increases" if contribution > 0 else "decreases"
                    drivers.append({
                        "feature": name, "label": label, "value": value,
                        "contribution": contribution, "direction": direction,
                        "reason_code": f"{name.upper()}_{direction.upper()}_RISK",
                        "reason": f"{label} {direction} the model's risk score.",
                    })
            outputs.append(Prediction(
                prediction_id=str(uuid.uuid4()), timestamp=datetime.now(timezone.utc).isoformat(),
                model_version=self.manifest["model_version"], application_id=application.application_id,
                probability=float(probability), risk_band=band, decision=decision,
                thresholds=thresholds, drivers=drivers, warnings=self.warnings(application),
            ).model_dump())
        return outputs


class ScoringService:
    def __init__(self, registry_path, store):
        self.registry = Registry(registry_path)
        self.store = store
        self.cache = {}
        self.lock = threading.RLock()
        self.bundle()

    def bundle(self, version=None, state=None):
        state = state or self.registry.read()
        version = version or state["champion"]
        with self.lock:
            if version not in self.cache:
                bundle = Bundle(self.registry.manifest_path(version, state))
                if bundle.manifest["model_version"] != version:
                    raise ValueError("Registry version does not match manifest")
                # Keep only the current active pair and the version being requested.
                keep = {state["champion"], state.get("challenger"), version}
                self.cache = {k: v for k, v in self.cache.items() if k in keep}
                self.cache[version] = bundle
            return self.cache[version]

    def score(self, applications, request_id, source="single"):
        state = self.registry.read()
        champion = self.bundle(state=state)
        outputs = champion.score(applications)
        shadow_version = state.get("challenger")
        if shadow_version and shadow_version != state["champion"]:
            try:
                shadow = self.bundle(shadow_version, state).score(applications, explain=False)
                for output, candidate in zip(outputs, shadow):
                    output["shadow"] = {
                        "model_version": shadow_version, "status": "scored",
                        "probability": candidate["probability"], "decision": candidate["decision"],
                        "delta": candidate["probability"] - output["probability"],
                    }
            except Exception:
                logger.exception("shadow_scoring_failed", extra={"model_version": shadow_version})
                for output in outputs:
                    output["shadow"] = {"model_version": shadow_version, "status": "unavailable"}
        # Failed telemetry persistence fails the request: never claim an unlogged successful score.
        self.store.record(applications, outputs, request_id, source)
        return outputs

    def batch(self, rows, request_id, source="batch"):
        valid, indices, errors = [], [], []
        for index, row in enumerate(rows):
            try:
                valid.append(LoanApplication.model_validate(row))
                indices.append(index)
            except ValidationError as exc:
                errors.append({"row": index + 1, "errors": [
                    {"field": ".".join(map(str, e["loc"])), "message": e["msg"]}
                    for e in exc.errors(include_input=False, include_context=False)
                ]})
        predictions = self.score(valid, request_id, source) if valid else []
        return {"results": [{"row": index + 1, **prediction}
                            for index, prediction in zip(indices, predictions)],
                "errors": errors, "total": len(rows), "scored": len(valid)}

    def monitoring(self, days=30, min_group_size=30):
        from .monitoring import summarize
        bundle = self.bundle()
        rows, calls, truncated = self.store.recent(days)
        return summarize(rows, calls, bundle, days, min_group_size, truncated)

    def portfolio(self, rows, lgd, rejection_multiplier, request_id):
        from .portfolio import simulate
        if rows is None:
            bundle = self.bundle()
            frame = pd.read_csv(bundle.directory / "portfolio_sample.csv")
            result = simulate(frame, lgd, rejection_multiplier)
            result["model_version"] = bundle.manifest["model_version"]
            result["source"] = "deterministic held-out test sample"
            return result
        batch = self.batch(rows, request_id, source="simulation")
        valid = [LoanApplication.model_validate(rows[r["row"] - 1]) for r in batch["results"]]
        if not valid:
            return {"errors": batch["errors"], "n": 0}
        frame = application_frame(valid)
        frame["probability"] = [r["probability"] for r in batch["results"]]
        frame["forgone_interest"] = (frame.installment * frame.term_months - frame.loan_amnt).clip(lower=0)
        return {**simulate(frame, lgd, rejection_multiplier), "errors": batch["errors"],
                "model_version": batch["results"][0]["model_version"], "source": "uploaded applications"}
