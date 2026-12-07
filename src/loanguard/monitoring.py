"""Aggregate live application telemetry without exposing individual input rows."""
import json

import numpy as np
import pandas as pd

from .drift import _psi
from .fairness import audit_summary, group_report
from .features import engineer
from .policy import POLICY_VERSION, review_summary
from .schemas import LoanApplication, application_frame


def profile_psi(profile, frame):
    rows = []
    for name, reference in profile["numeric"].items():
        values = pd.to_numeric(frame[name], errors="coerce").to_numpy(float)
        finite = values[np.isfinite(values)]
        shares = np.append(
            np.histogram(finite, [-np.inf, *reference["cuts"], np.inf])[0],
            (~np.isfinite(values)).sum(),
        ) / len(values)
        rows.append({"feature": name, "psi": _psi(np.array(reference["shares"]), shares)})
    for name, reference in profile["categorical"].items():
        current = frame[name].astype("string").fillna("<missing>").value_counts(normalize=True)
        categories = sorted(set(reference) | set(current.index))
        rows.append({"feature": name, "psi": _psi(
            np.array([reference.get(c, 0) for c in categories]),
            np.array([current.get(c, 0) for c in categories]),
        )})
    return sorted(rows, key=lambda row: row["psi"], reverse=True)


def summarize(rows, calls, bundle, days, minimum, truncated):
    version = bundle.manifest["model_version"]
    model_rows = [r for r in rows if r["model_version"] == version and r["source"] in ("single", "batch")]
    live = [r for r in model_rows if (r["output"].get("policy") or {}).get("version") == POLICY_VERSION]
    days_count = {}
    for call in calls:
        date = call["timestamp"][:10]
        days_count[date] = days_count.get(date, 0) + 1
    histogram = np.histogram([r["output"]["probability"] for r in live], bins=np.linspace(0, 1, 11))[0]
    result = {
        "model_version": version, "policy_version": POLICY_VERSION,
        "excluded_older_policy_predictions": len(model_rows) - len(live),
        **review_summary(r["output"] for r in live),
        "days": days, "requests": len(calls),
        "predictions": len(live), "truncated": truncated,
        "request_volume": [{"date": day, "count": n} for day, n in sorted(days_count.items())],
        "score_distribution": [{"bin": f"{i*10}–{(i+1)*10}%", "count": int(n)}
                               for i, n in enumerate(histogram)],
        "drift": [], "geographic_screen": {}, "shadow": {},
        "note": "Drift and geographic screening use current-model, current-policy single/batch applications only; "
                "sensitivity/simulation traffic is excluded. PSI is descriptive, especially for small samples. "
                "Older policy decisions are retained in storage but excluded from this view. "
                "No repayment labels are available in prediction logs.",
    }
    if not live:
        return result
    frame = engineer(application_frame([LoanApplication.model_validate(r["inputs"]) for r in live]))
    result["drift"] = profile_psi(bundle.profile, frame)
    reports = {}
    for proxy in ("addr_state", "zip_code"):
        mask = frame[proxy].notna().to_numpy()
        if mask.any():
            reports[proxy] = group_report(
                frame.loc[mask, proxy], np.array([r["output"]["decision"] == "approve" for r in live])[mask],
                score=np.array([r["output"]["probability"] for r in live])[mask],
                min_group_size=minimum,
            )
    # pandas converts any undefined ratios to null for JSON serialization.
    result["geographic_screen"] = {
        "summary": audit_summary(reports),
        "tables": {k: json.loads(v.to_json(orient="records")) for k, v in reports.items()},
        "min_group_size": minimum,
        "note": "Manual review is counted as not approved. Geography is an optional proxy, not demographic fairness.",
    }
    shadows = [r["output"]["shadow"] for r in live
               if (r["output"].get("shadow") or {}).get("status") == "scored"]
    if shadows:
        result["shadow"] = {"n": len(shadows), "mean_probability_delta": float(np.mean(
            [s["delta"] for s in shadows])), "versions": sorted({s["model_version"] for s in shadows})}
    return result
