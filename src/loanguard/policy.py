"""Transparent abstention checks, separate from statistical model predictions.

Reference quantiles are conservative review triggers, not proof that an applicant
is unsafe or a calibrated measure of uncertainty. Never decline solely on them.
"""
from __future__ import annotations

import math

from .config import GRADE_MAP

POLICY_VERSION = "review-guards-v1"
SCORE_BAND_REASON = "The model estimate falls within the manual-review score band."
POLICY_INFO = {
    "version": POLICY_VERSION,
    "outcome_for_flags": "manual_review",
    "reference": "Training 1st–99th percentiles, including engineered numeric features",
    "checks": ["training_reference_range", "grade_rate_consistency",
               "payment_to_income", "unseen_category"],
    "note": "Any flagged check withholds an automatic decision. Passing these checks "
            "does not establish affordability or guarantee that the prediction is reliable.",
}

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


def review_cause(prediction):
    if prediction["decision"] != "manual_review":
        return None
    if prediction["policy"]["requires_review"]:
        return "reference_checks"
    return "score_band"


def review_summary(predictions):
    counts = {"reference_checks": 0, "score_band": 0}
    for prediction in predictions:
        cause = review_cause(prediction)
        if cause:
            counts[cause] += 1
    return {"flagged_for_review": sum(counts.values()), "review_breakdown": counts}


def validate_reference(manifest, spec, profile):
    """Fail on missing/corrupt policy reference rather than silently skip checks."""
    for name in spec.numeric:
        interval = manifest["input_ranges"][name]
        lo, hi = interval["low"], interval["high"]
        if not all(math.isfinite(v) for v in (lo, hi)) or lo > hi:
            raise ValueError(f"Invalid training range: {name}")
    for grade in GRADE_MAP.values():
        lo, hi = manifest["interest_ranges_by_grade"][str(grade)]
        if not all(math.isfinite(v) for v in (lo, hi)) or lo > hi:
            raise ValueError(f"Invalid grade-rate reference: {grade}")
    for name in spec.categorical:
        if not profile["categorical"].get(name):
            raise ValueError(f"Missing categorical reference: {name}")


def assess(application, engineered, manifest, profile):
    reasons = []

    def flag(code, field, message):
        reasons.append({"code": code, "field": field, "message": message})

    monthly_income = application.annual_inc / 12
    installment = float(engineered["installment"])
    payment_ratio = installment / monthly_income
    if installment >= monthly_income:
        flag("PAYMENT_EXCEEDS_INCOME", "installment_to_monthly_income",
             f"Monthly payment (${installment:,.2f}) meets or exceeds reported monthly "
             f"income (${monthly_income:,.2f}). Verify income and loan terms.")
    lo, hi = manifest["interest_ranges_by_grade"][str(GRADE_MAP[application.grade])]
    if not lo <= application.int_rate <= hi:
        flag("GRADE_RATE_MISMATCH", "int_rate",
             f"Interest rate ({application.int_rate:.2f}%) is outside the training reference "
             f"for grade {application.grade} ({lo:.2f}–{hi:.2f}%). Verify grade and rate together.")
    for name, interval in manifest["input_ranges"].items():
        value = float(engineered[name])
        if not math.isfinite(value):
            flag("NONFINITE_FEATURE", name, f"{LABELS.get(name, name)} could not be computed.")
        elif not interval["low"] <= value <= interval["high"]:
            flag("OUTSIDE_TRAINING_RANGE", name,
                 f"{LABELS.get(name, name)} ({value:,.2f}) is outside the training 1st–99th "
                 f"percentile range ({interval['low']:,.2f}–{interval['high']:,.2f}).")
    for name, categories in profile["categorical"].items():
        if categories.get(str(engineered[name]), 0) <= 0:
            flag("UNSEEN_CATEGORY", name,
                 f"{name.replace('_', ' ').capitalize()} has no examples in the training reference.")
    return {
        "version": POLICY_VERSION, "requires_review": bool(reasons), "reasons": reasons,
        "monthly_income": monthly_income, "monthly_payment": installment,
        "payment_to_income": payment_ratio,
    }
