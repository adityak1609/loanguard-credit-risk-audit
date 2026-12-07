"""Plain-English labels for form fields, model features and reports."""
from loanguard.policy import LABELS
from loanguard.schemas import CATALOG, PURPOSES

CATEGORIES = {
    "home_ownership": ("ANY", "MORTGAGE", "NONE", "OTHER", "OWN", "RENT"),
    "purpose": PURPOSES,
    "verification_status": ("Not Verified", "Source Verified", "Verified"),
}
CATEGORY_LABELS = {
    "home_ownership": "Home ownership", "purpose": "Loan purpose",
    "verification_status": "Income verification",
}
FEATURE_LABELS = {
    **LABELS, **CATEGORY_LABELS, "sub_grade_n": "Grade step",
    "last_fico_range_low": "Later FICO (lower bound)",
    "last_fico_range_high": "Later FICO (upper bound)",
    "last_pymnt_amnt": "Last payment amount",
    "out_prncp": "Remaining principal",
    "total_pymnt": "Total payments received",
    "total_rec_int": "Total interest received",
    **{
        f"{field}_{value}": f"{label} · {value.replace('_', ' ').title()}"
        for field, label in CATEGORY_LABELS.items() for value in CATEGORIES[field]
    },
}
MODEL_LABELS = {
    "grade_only": "Lender grade", "incumbent_only": "Lender scorecard",
    "applicant_only": "Borrower data", "full": "Full LightGBM",
    "full_logreg": "Logistic regression", "applicant_prepricing": "Before pricing",
}


def category_label(value):
    return str(value).replace("_", " ").title()


def driver_label(driver, inputs):
    name, value = driver["feature"], driver["value"]
    for field, label in CATEGORY_LABELS.items():
        if name.startswith(field + "_"):
            category = category_label(name.removeprefix(field + "_"))
            entered = category_label(inputs[field])
            return f"{label} · {category}" if value else f"{label} · {entered} (vs {category})"
    if name == "sub_grade":
        return f"Sub-grade {inputs['grade']}{inputs['sub_grade_n']}"
    if name == "grade":
        return f"LendingClub grade {inputs['grade']}"
    label = FEATURE_LABELS.get(name, "Model input")
    if name in ("loan_amnt", "annual_inc", "revol_bal", "installment"):
        return f"{label} ${value:,.0f}"
    if name in ("int_rate", "dti", "revol_util"):
        return f"{label} {value:g}%"
    if name in ("loan_to_income", "installment_to_monthly_income", "revol_bal_to_income"):
        return f"{label} {value:.1%}"
    value = inputs.get(name, value) if name in CATALOG else value
    return f"{label} {value:,.2f}".rstrip("0").rstrip(".")
