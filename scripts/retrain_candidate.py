"""Train an isolated candidate and emit a comparison report; never promote it."""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from loanguard.bundle import build_bundle, sha256, write_json
from loanguard.evaluate import calibration_metrics, ranking_metrics
from loanguard.features import FeatureSpec
from loanguard.model import fit_lgbm, split
from loanguard.registry import Registry
from loanguard.service import Bundle


def retrain(data_path, output, version, registry_path, estimators=500):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    data = pd.read_parquet(data_path)
    train, validation, test = split(data)
    spec = FeatureSpec.build("full", train)
    model = fit_lgbm(spec, train, validation, n_estimators=estimators)
    calibrator = IsotonicRegression(out_of_bounds="clip").fit(
        model.predict_proba(spec.transform(validation))[:, 1], validation.target
    )
    spec.save(output / "feature_spec.json")
    joblib.dump(model, output / "lgbm_model.pkl")
    joblib.dump(calibrator, output / "calibrator.pkl")
    manifest = build_bundle(output, data_path, version)
    champion_registry = Registry(registry_path)
    champion = Bundle(champion_registry.manifest_path(champion_registry.read()["champion"]))
    import numpy as np
    baseline = np.interp(champion.model.predict(champion.spec.transform(test), num_threads=1),
                         champion.x, champion.y)
    baseline_metrics = {**ranking_metrics(test.target.values, baseline),
                        **calibration_metrics(test.target.values, baseline)}
    report = {
        "candidate": version, "champion": champion.manifest["model_version"],
        "data_sha256": sha256(data_path), "test_rows": len(test),
        "champion_metrics_on_same_data": baseline_metrics,
        "candidate_metrics": manifest["metrics"],
        "auc_delta": manifest["metrics"]["auc"] - baseline_metrics["auc"],
        "ece_delta": manifest["metrics"]["ece"] - baseline_metrics["ece"],
        "status": "human_review_required",
        "note": "No model was registered or promoted. A repeated historical holdout is not fresh evidence. "
                "If training data changed, assess cohort overlap and chronological holdouts before promotion.",
    }
    write_json(output / "evaluation.json", report)
    (output / "evaluation.md").write_text(
        "# Candidate evaluation\n\nHuman review required; champion unchanged.\n\n"
        + "```json\n" + json.dumps(report, indent=2) + "\n```\n", encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("processed/loans.parquet"))
    parser.add_argument("--version", default=datetime.now(timezone.utc).strftime("candidate-%Y%m%dT%H%M%SZ"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--registry", type=Path, default=Path("models/registry.json"))
    args = parser.parse_args()
    destination = args.output or Path("models/candidates") / args.version
    print(json.dumps(retrain(args.data, destination, args.version, args.registry), indent=2))
