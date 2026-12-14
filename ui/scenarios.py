"""Synthetic loan examples shared by the two public-facing scoring views."""

from loanguard.schemas import EXAMPLE

DEFAULT = "Prime"
PRESETS = {
    "Prime": {**EXAMPLE, "fico_range_low": 760, "annual_inc": 85000, "grade": "A", "int_rate": 7,
              "dti": 11, "revol_util": 25},
    "Borderline": {**EXAMPLE, "loan_amnt": 17500, "annual_inc": 40000, "int_rate": 13,
                   "dti": 30, "fico_range_low": 660, "inq_last_6mths": 4, "term_months": 60},
    "Subprime": {**EXAMPLE, "loan_amnt": 25000, "grade": "E", "int_rate": 18,
                 "sub_grade_n": 4, "dti": 36, "fico_range_low": 665, "revol_util": 78,
                 "inq_last_6mths": 3, "term_months": 60, "purpose": "small_business",
                 "emp_length": 0, "revol_bal": 1000, "verification_status": "Not Verified"},
}
