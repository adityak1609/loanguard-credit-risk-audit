"""One validated application contract for HTTP, CSV and the UI."""
from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

from .config import GRADE_MAP
from .features import FEATURE_SETS, FeatureSpec

PURPOSES = (
    "debt_consolidation", "credit_card", "home_improvement", "other",
    "major_purchase", "small_business", "car", "medical", "moving", "vacation",
    "house", "wedding", "renewable_energy", "educational",
)
EXAMPLE = {
    "loan_amnt": 10000, "annual_inc": 60000, "int_rate": 12, "dti": 15,
    "grade": "C", "sub_grade_n": 1, "emp_length": 5, "fico_range_low": 700,
    "open_acc": 10, "total_acc": 25, "mort_acc": 1, "pub_rec": 0,
    "revol_bal": 15000, "revol_util": 50, "delinq_2yrs": 0,
    "inq_last_6mths": 1, "term_months": 36, "credit_history_years": 15,
    "home_ownership": "RENT", "purpose": "debt_consolidation",
    "verification_status": "Verified",
}


def number(low, high, *, integer=False):
    return (int if integer else float, Field(..., ge=low, le=high))


CATALOG = {
    "loan_amnt": number(1, 1_000_000), "annual_inc": number(1, 100_000_000),
    "int_rate": number(0, 100), "dti": number(0, 1000),
    "grade": (Literal["A", "B", "C", "D", "E", "F", "G"], ...),
    "sub_grade_n": number(1, 5, integer=True), "emp_length": number(0, 10, integer=True),
    "fico_range_low": number(300, 850, integer=True),
    "open_acc": number(0, 1000, integer=True), "total_acc": number(0, 2000, integer=True),
    "mort_acc": number(0, 1000, integer=True), "pub_rec": number(0, 100, integer=True),
    "revol_bal": number(0, 100_000_000), "revol_util": number(0, 1000),
    "delinq_2yrs": number(0, 100, integer=True),
    "inq_last_6mths": number(0, 100, integer=True),
    "term_months": (Literal[36, 60], ...), "credit_history_years": number(0, 100),
    "home_ownership": (Literal["RENT", "OWN", "MORTGAGE", "OTHER", "ANY", "NONE"], ...),
    "purpose": (Literal[tuple(PURPOSES)], ...),
    "verification_status": (Literal["Verified", "Source Verified", "Not Verified"], ...),
}


class ApplicationBase(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    application_id: str | None = Field(None, max_length=100)
    addr_state: str | None = Field(None, pattern=r"^[A-Z]{2}$")
    zip_code: str | None = Field(None, pattern=r"^\d{3}xx$")

    @model_validator(mode="after")
    def consistent_accounts(self):
        data = self.model_dump()
        total = data.get("total_acc")
        if total is not None:
            for name in ("open_acc", "mort_acc"):
                if data.get(name, 0) > total:
                    raise ValueError(f"{name} cannot exceed total_acc")
        return self


def request_model(spec: FeatureSpec):
    fields = spec.request_fields()
    unknown = fields - CATALOG.keys()
    if unknown:
        raise ValueError(f"Unsupported feature contract: {sorted(unknown)}")
    return create_model(
        "LoanApplication", __base__=ApplicationBase,
        **{name: CATALOG[name] for name in sorted(fields)},
    )


_numeric, _categorical = FEATURE_SETS["full"]
LoanApplication = request_model(FeatureSpec("full", _numeric, _categorical))


def application_frame(applications: list[BaseModel]) -> pd.DataFrame:
    frame = pd.DataFrame([a.model_dump() for a in applications])
    frame["grade"] = frame["grade"].map(GRADE_MAP)
    frame["sub_grade"] = frame["grade"] * 5 + frame["sub_grade_n"]
    rate = frame["int_rate"].to_numpy(dtype=float) / 1200
    principal = frame["loan_amnt"].to_numpy(dtype=float)
    term = frame["term_months"].to_numpy(dtype=float)
    # expm1/log1p avoid cancellation for very small positive interest rates.
    denominator = -np.expm1(-term * np.log1p(rate))
    frame["installment"] = np.divide(
        principal * rate, denominator, out=principal / term, where=rate > 0,
    )
    frame["issue_d"] = pd.Timestamp("2020-01-01")
    frame["earliest_cr_line"] = frame["issue_d"] - pd.to_timedelta(
        frame["credit_history_years"] * 365.25, unit="D"
    )
    return frame


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rows: list[dict] = Field(min_length=1, max_length=1000)


class SimulationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    lgd: float = Field(0.622, ge=0, le=1)
    rejection_cost_multiplier: float = Field(1, ge=0, le=5)
    rows: list[dict] | None = Field(None, min_length=1, max_length=1000)


class SensitivityRequest(BaseModel):
    application: LoanApplication
    amount_multiplier: float = Field(0.8, gt=0, le=1)


class Driver(BaseModel):
    feature: str
    label: str
    value: float
    contribution: float
    direction: Literal["increases", "decreases"]
    reason_code: str
    reason: str


class PolicyReason(BaseModel):
    code: str
    field: str
    message: str


class PolicyAssessment(BaseModel):
    version: str
    requires_review: bool
    reasons: list[PolicyReason]
    monthly_income: float
    monthly_payment: float
    payment_to_income: float


class Prediction(BaseModel):
    prediction_id: str
    model_version: str
    timestamp: str
    application_id: str | None
    probability: float
    risk_band: Literal["low", "medium", "high", "unassessed"]
    decision: Literal["approve", "manual_review", "decline"]
    model_decision: Literal["approve", "manual_review", "decline"]
    model_risk_band: Literal["low", "medium", "high"]
    assessment_status: Literal["review_required", "within_reference"]
    policy: PolicyAssessment
    thresholds: dict[str, float]
    drivers: list[Driver]
    warnings: list[str]
    shadow: dict | None = None
