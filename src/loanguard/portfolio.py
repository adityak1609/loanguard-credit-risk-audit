"""Transparent expected or observed portfolio costs; no scaled profit claims."""
import numpy as np
import pandas as pd


def simulate(frame: pd.DataFrame, lgd: float, rejection_multiplier: float) -> dict:
    required = {"probability", "loan_amnt", "forgone_interest"}
    if not required.issubset(frame):
        raise ValueError(f"Portfolio requires {sorted(required)}")
    if frame.empty:
        raise ValueError("Portfolio cannot be empty")
    observed = "target" in frame and frame["target"].notna().all()
    default = frame["target"].to_numpy(float) if observed else frame["probability"].to_numpy(float)
    if not np.isfinite(default).all() or np.any((default < 0) | (default > 1)):
        raise ValueError("Default values must be finite and between zero and one")
    approve_cost = default * frame["loan_amnt"].to_numpy(float) * lgd
    reject_cost = (1 - default) * frame["forgone_interest"].to_numpy(float) * rejection_multiplier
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
