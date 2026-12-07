"""Export compact input reference intervals from the prepared resolved-loan data."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from loanguard.config import GRADE_MAP, ROOT
from loanguard.features import FeatureSpec


def export(data_path, output):
    spec = FeatureSpec.load(ROOT / "processed/feature_spec.json")
    frame = pd.read_parquet(data_path, columns=spec.numeric)
    ranges = {}
    for grade, code in GRADE_MAP.items():
        quantiles = frame.loc[frame.grade.eq(code), "int_rate"].quantile([.01, .99])
        if quantiles.notna().all():
            ranges[grade] = quantiles.tolist()
    payload = {
        "reference": "Resolved historical loans, 1st–99th percentiles",
        "interest_ranges_by_grade": ranges,
        "numeric_input_ranges": {
            column: frame[column].quantile([.01, .99]).tolist()
            for column in spec.numeric if frame[column].notna().any()
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "processed/loans.parquet")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/ui_input_ranges.json")
    args = parser.parse_args()
    export(args.data, args.output)
