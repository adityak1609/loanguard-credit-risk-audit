"""Transparent expected or observed portfolio costs; no scaled profit claims."""
import numpy as np
import pandas as pd

PORTFOLIO_COLUMNS = {"probability", "loan_amnt", "forgone_interest"}


def _validate_portfolio(frame: pd.DataFrame, required: set[str]) -> None:
    if not required.issubset(frame.columns):
        raise ValueError(f"Portfolio requires {sorted(required)}")
    if frame.empty:
        raise ValueError("Portfolio cannot be empty")


def _decision_costs(default, principal, forgone_interest, lgd, rejection_multiplier):
    approve = default * principal * lgd
    reject = (1 - default) * forgone_interest * rejection_multiplier
    return approve, reject


def compare_policies(
    frame: pd.DataFrame,
    cutoff_a: float,
    cutoff_b: float,
    lgd: float,
    rejection_multiplier: float = 1.0,
) -> dict:
    """Apply two strict approval cutoffs to one cohort with observed outcomes."""
    _validate_portfolio(frame, PORTFOLIO_COLUMNS | {"target"})
    if not all(0 <= value <= 1 for value in (cutoff_a, cutoff_b, lgd)):
        raise ValueError("Cutoffs and loss given default must be between zero and one")
    if not np.isfinite(rejection_multiplier) or rejection_multiplier < 0:
        raise ValueError("Rejection cost multiplier must be finite and nonnegative")

    probability, default, principal, forgone_interest = frame[
        ["probability", "target", "loan_amnt", "forgone_interest"]
    ].to_numpy(dtype=float, na_value=np.nan).T
    if not np.isin(default, [0, 1]).all():
        raise ValueError("Observed targets must be zero or one for every loan")
    if not (np.isfinite(probability) & (probability >= 0) & (probability <= 1)).all():
        raise ValueError("Probabilities must be finite and between zero and one")
    amounts = np.array([principal, forgone_interest])
    if not (np.isfinite(amounts) & (amounts >= 0)).all():
        raise ValueError("Loan and forgone interest amounts must be finite and nonnegative")

    approve_cost, reject_cost = _decision_costs(
        default, principal, forgone_interest, lgd, rejection_multiplier
    )

    def summarize(cutoff, approved):
        return {
            "cutoff": cutoff,
            "approved": int(approved.sum()),
            "approval_rate": float(approved.mean()),
            "defaults_approved": int(default[approved].sum()),
            "cost": float(np.where(approved, approve_cost, reject_cost).sum()),
        }

    approved_a = probability < cutoff_a
    approved_b = probability < cutoff_b
    switched = approved_a != approved_b
    return {
        "policy_a": summarize(cutoff_a, approved_a),
        "policy_b": summarize(cutoff_b, approved_b),
        "switched_count": int(switched.sum()),
        "switched_defaults": int(default[switched].sum()),
    }


def simulate(frame: pd.DataFrame, lgd: float, rejection_multiplier: float) -> dict:
    _validate_portfolio(frame, PORTFOLIO_COLUMNS)
    observed = "target" in frame and frame["target"].notna().all()
    default = frame["target"].to_numpy(float) if observed else frame["probability"].to_numpy(float)
    if not np.isfinite(default).all() or np.any((default < 0) | (default > 1)):
        raise ValueError("Default values must be finite and between zero and one")
    approve_cost, reject_cost = _decision_costs(
        default, frame["loan_amnt"].to_numpy(float), frame["forgone_interest"].to_numpy(float),
        lgd, rejection_multiplier,
    )
    probability = frame["probability"].to_numpy(float)
    rows = []
    # An explicit approve-all endpoint includes even probabilities equal to 1.
    for threshold in np.linspace(0, 1, 101):
        approved = probability < threshold if threshold < 1 else np.ones(len(frame), bool)
        rows.append({"threshold": float(threshold),
                     "cost": float(np.where(approved, approve_cost, reject_cost).sum()),
                     "approval_rate": float(approved.mean())})
    curve = pd.DataFrame(rows)
    best = curve.loc[curve.cost.idxmin()]
    near = curve[curve.cost <= best.cost * 1.01 + 1e-9]
    baseline = float(approve_cost.sum())
    return {
        "n": len(frame), "mode": "observed_outcomes" if observed else "model_expected",
        "optimal_threshold": float(best.threshold), "approval_rate": float(best.approval_rate),
        "policy_cost": float(best.cost), "approve_all_cost": baseline,
        "savings_vs_approve_all": baseline - float(best.cost),
        "near_optimal_range": [float(near.threshold.min()), float(near.threshold.max())],
        "curve": rows,
        "note": ("Exploratory binary policy; no manual-review outcome is assumed. "
                 "Optimizing on this displayed sample is not an independent test. "
                 "Costs include default principal loss and forgone interest on rejected good loans; "
                 "savings are not realized profit or an extrapolation to the full portfolio."),
    }
