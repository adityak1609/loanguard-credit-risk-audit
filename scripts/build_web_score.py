"""Export the verified LightGBM model and parity cases for the browser demo."""

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from loanguard.features import FeatureSpec
from loanguard.registry import load_manifest
from loanguard.schemas import LoanApplication, application_frame
from ui.scenarios import DEFAULT, PRESETS

# The browser shows these editable inputs. All other values come from the preset.
CONTROLS = {
    "loan_amnt": ("Loan amount", 500, 50_000, 500, "usd"),
    "annual_inc": ("Annual income", 1_000, 300_000, 1_000, "usd"),
    "int_rate": ("Interest rate", 0, 40, 0.1, "percent"),
    "dti": ("Debt-to-income ratio", 0, 60, 0.5, "percent"),
    "fico_range_low": ("Credit score", 580, 850, 1, "number"),
    "revol_util": ("Revolving credit used", 0, 120, 1, "percent"),
}


def export_tree(node):
    if "leaf_value" in node:
        return node["leaf_value"]
    if node["decision_type"] != "<=" or node["missing_type"] not in {"None", "NaN"}:
        raise ValueError("Browser model requires numeric splits on complete inputs")
    return [node["split_feature"], node["threshold"],
            export_tree(node["left_child"]), export_tree(node["right_child"])]


def export_bundle(output):
    processed = ROOT / "processed"
    manifest = load_manifest(processed / "manifest.json")
    spec = FeatureSpec.load(processed / "feature_spec.json")
    calibration = json.loads((processed / "calibration.json").read_text(encoding="utf-8"))
    model = lgb.Booster(model_file=str(processed / "booster.txt"))
    dump = model.dump_model()
    if (dump["objective"] != "binary sigmoid:1" or dump["average_output"]
            or model.num_model_per_iteration() != 1
            or model.feature_name() != [name.replace(" ", "_") for name in spec.columns]):
        raise ValueError("Model differs from the browser scoring contract")

    presets = {}
    cases = []
    rng = np.random.default_rng(42)
    for name, preset in PRESETS.items():
        inputs = {key: preset[key] for key in CONTROLS}
        frame = spec.transform(application_frame([LoanApplication.model_validate(preset)]))
        presets[name] = {
            "inputs": inputs, "features": frame.iloc[0].to_dict(),
            "grade": preset["grade"], "term": preset["term_months"],
        }
        cases.append((name, inputs))
        for key, (_, low, high, _, _) in CONTROLS.items():
            cases.extend((name, {**inputs, key: limit}) for limit in (low, high))
        for _ in range(25):
            variants = {
                key: round(low + step * int(rng.integers(round((high - low) / step) + 1)), 1)
                for key, (_, low, high, step, _) in CONTROLS.items()
            }
            cases.append((name, variants))

    applications = [LoanApplication.model_validate({**PRESETS[name], **inputs})
                    for name, inputs in cases]
    features = spec.transform(application_frame(applications))
    raw = model.predict(features, num_threads=1)
    probabilities = np.interp(raw, calibration["x"], calibration["y"])

    payload = {
        "default": DEFAULT, "presets": presets, "controls": CONTROLS, "columns": spec.columns,
        "modelVersion": manifest["model_version"], "calibration": calibration,
        "trees": [export_tree(tree["tree_structure"]) for tree in dump["tree_info"]],
    }
    fixtures = [
        {"preset": name, "inputs": inputs, "raw": float(native), "probability": float(calibrated)}
        for (name, inputs), native, calibrated in zip(cases, raw, probabilities, strict=True)
    ]
    output.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    return fixtures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fixtures", type=Path)
    args = parser.parse_args()
    fixtures = export_bundle(args.output)
    if args.fixtures:
        args.fixtures.write_text(json.dumps(fixtures, allow_nan=False), encoding="utf-8")
