"""Compare calibrated models on the shared holdout without changing serving artifacts."""
import argparse
import gc
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from loanguard.bundle import sha256, write_json
from loanguard import evaluate as E
from loanguard.features import FeatureSpec
from loanguard.model import fit_lgbm, split
from loanguard.service import Bundle


def compare(data_path, output):
    data = pd.read_parquet(data_path)
    train, val, test = split(data)
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    champion = Bundle(Path("processed/manifest.json").resolve())
    rows = []
    for name in ("full", "applicant_only", "applicant_prepricing"):
        print(f"Evaluating {name}...", flush=True)
        if name == "full":
            spec = champion.spec
            val_p = np.interp(champion.model.predict(spec.transform(val), num_threads=4),
                              champion.x, champion.y)
            test_p = np.interp(champion.model.predict(spec.transform(test), num_threads=4),
                               champion.x, champion.y)
        else:
            spec = FeatureSpec.build(name, train)
            model = fit_lgbm(spec, train, val, n_jobs=4)
            raw_val = model.predict_proba(spec.transform(val))[:, 1]
            calibration = IsotonicRegression(out_of_bounds="clip").fit(raw_val, val.target)
            val_p = calibration.predict(raw_val)
            test_p = calibration.predict(model.predict_proba(spec.transform(test))[:, 1])
            del model
            gc.collect()
        curve = E.cost_curve(val.target, val_p, val.cost_fn, val.cost_fp)
        selection = E.select_threshold(curve)
        threshold = round(sum(selection["flat_region"]) / 2, 3)
        approved = test_p < threshold
        cost = float(np.where(approved,
                             test.target.to_numpy() * test.cost_fn.to_numpy(),
                             (1 - test.target.to_numpy()) * test.cost_fp.to_numpy()).sum())
        row = {"model": name, "n_features": len(spec.columns),
               **E.ranking_metrics(test.target.to_numpy(), test_p),
               **E.calibration_metrics(test.target.to_numpy(), test_p),
               "validation_threshold": threshold, "test_policy_cost": cost,
               "test_approval_rate": float(approved.mean()),
               "uses_grade_or_rate": name == "full",
               "uses_rate_dependent_installment": name != "applicant_prepricing"}
        rows.append(row)
        print(f"{name}: AUC={row['auc']:.6f}, ECE={row['ece']:.6f}", flush=True)
    full_auc = rows[0]["auc"]
    for row in rows:
        row["auc_delta_vs_full"] = row["auc"] - full_auc
    result = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data_sha256": sha256(data_path),
        "full_model_version": champion.manifest["model_version"],
        "full_artifact_sha256": champion.manifest["artifacts"]["booster.txt"],
        "split": "70/15/15 random stratified, seed 42",
        "train_rows": len(train), "validation_rows": len(val), "test_rows": len(test),
        "models": rows,
        "method": "Full model reuses the verified serving booster and calibration. "
                  "Alternatives use the same training/validation/test split and LightGBM settings. "
                  "Isotonic calibration and cost cutoffs are fitted on validation only.",
        "limitations": [
            "This repeats an existing historical holdout; it is not prospective or temporal validation.",
            "Early stopping, calibration and threshold selection reuse validation, not the test set.",
            "The old applicant_only baseline retains installment and its income ratio, both pricing-dependent.",
            "Prepricing removes grade, sub-grade, rate, installment and payment-to-income ratio.",
            "Binary-policy costs do not estimate manual-review outcomes or the new guardrails' effectiveness.",
            "No model was promoted. Applicant models need temporal, calibration and policy validation before serving.",
        ],
    }
    write_json(directory / "model_comparison.json", result)
    pd.DataFrame(rows).to_csv(directory / "model_comparison.csv", index=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("processed/loans.parquet"))
    parser.add_argument("--output", type=Path, default=Path("reports"))
    args = parser.parse_args()
    compare(args.data, args.output)
