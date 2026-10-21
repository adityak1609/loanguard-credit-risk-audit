"""Build a self-contained, verified serving bundle from held-out partitions."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import evaluate as E
from .features import FeatureSpec
from .model import split


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def build_bundle(directory, data_path, version, sample_size=3000):
    directory = Path(directory)
    model = joblib.load(directory / "lgbm_model.pkl")
    calibrator = joblib.load(directory / "calibrator.pkl")
    spec = FeatureSpec.load(directory / "feature_spec.json")
    data = pd.read_parquet(data_path)
    train, validation, test = split(data)
    model.booster_.save_model(str(directory / "booster.txt"))
    write_json(directory / "calibration.json", {
        "x": calibrator.X_thresholds_.tolist(), "y": calibrator.y_thresholds_.tolist()
    })
    profile = {"n": len(train), "source": "training partition only", "numeric": {}, "categorical": {}}
    for name in spec.numeric:
        series = pd.to_numeric(train[name], errors="coerce")
        finite = series[np.isfinite(series)]
        cuts = np.unique(finite.quantile(np.linspace(.1, .9, 9)).values).tolist()
        counts = np.histogram(finite, [-np.inf, *cuts, np.inf])[0]
        profile["numeric"][name] = {
            "cuts": cuts, "shares": [*(counts / len(series)).tolist(), float(series.isna().mean())],
            "p01": float(finite.quantile(.01)), "p99": float(finite.quantile(.99)),
            "median": float(finite.median()),
        }
    for name in spec.categorical:
        profile["categorical"][name] = train[name].astype("string").fillna("<missing>").value_counts(
            normalize=True
        ).to_dict()
    write_json(directory / "training_profile.json", profile)
    validation_p = calibrator.predict(model.predict_proba(spec.transform(validation))[:, 1])
    curve = E.cost_curve(validation.target.values, validation_p, validation.cost_fn, validation.cost_fp)
    selection = E.select_threshold(curve)
    lower, upper = selection["flat_region"]
    if upper <= lower:
        upper = min(1., lower + .01)
        lower = max(0., upper - .01)
    calibration_bins = E.reliability_curve(validation.target.values, validation_p, n_bins=100)
    calibration_bins.to_csv(directory / "validation_bins.csv", index=False)
    test_p = calibrator.predict(model.predict_proba(spec.transform(test))[:, 1])
    metrics = {**E.ranking_metrics(test.target.values, test_p),
               **E.calibration_metrics(test.target.values, test_p)}
    sample = test[["loan_amnt", "cost_fp", "target"]].copy()
    sample["probability"] = test_p
    sample = sample.rename(columns={"cost_fp": "forgone_interest"})
    sample.sample(n=min(sample_size, len(sample)), random_state=42).to_csv(
        directory / "portfolio_sample.csv", index=False
    )
    grade_ranges = {}
    for grade, group in train.groupby("grade"):
        grade_ranges[str(int(grade))] = [
            float(group.int_rate.quantile(.01)), float(group.int_rate.quantile(.99))
        ]
    artifacts = ["booster.txt", "calibration.json", "feature_spec.json", "training_profile.json",
                 "portfolio_sample.csv", "validation_bins.csv"]
    # Canonical bytes keep hashes stable across Windows and Linux checkouts.
    for name in artifacts:
        artifact = directory / name
        artifact.write_bytes(artifact.read_bytes().replace(b"\r\n", b"\n"))
    manifest = {
        "schema_version": 1, "model_version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "target": "Terminal default status among resolved historical loans",
        "intended_use": "Research demo; not a production lending decision",
        "training_window": {
            "start": str(train.issue_d.min().date()), "end": str(train.issue_d.max().date()),
            "split": "70/15/15 random stratified, seed 42", "training_rows": len(train),
            "resolved_rows": len(data), "validation_rows": len(validation), "test_rows": len(test),
        },
        "metrics": metrics,
        "thresholds": {"approve_below": lower, "decline_at": upper,
                       "economic_midpoint": round((lower + upper) / 2, 3)},
        "review_policy": {
            "method": "Validation cost-threshold bins within 1% of minimum loss",
            "tolerance": .01, "validation_only": True,
            "note": "Review band is a policy uncertainty band; review efficacy is not measured.",
        },
        "input_ranges": {name: {"low": stats["p01"], "high": stats["p99"]}
                         for name, stats in profile["numeric"].items()},
        "interest_ranges_by_grade": grade_ranges,
        "runtime_versions": {name: importlib.metadata.version(name)
                             for name in ("lightgbm", "numpy", "scikit-learn")},
        "artifacts": {name: sha256(directory / name) for name in artifacts},
    }
    write_json(directory / "manifest.json", manifest)
    write_json(directory / "serving_config.json", {
        "threshold": manifest["thresholds"]["economic_midpoint"],
        "manifest": "manifest.json", "model_version": version, "metrics": metrics,
        "trained_on": manifest["training_window"]["split"],
        "artifact_versions": manifest["runtime_versions"],
    })
    return manifest
