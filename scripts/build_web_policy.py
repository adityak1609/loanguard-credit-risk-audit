"""Export aggregate portfolio results for the browser comparison."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from loanguard.portfolio import compare_policies  # noqa: E402


def build(output: Path) -> None:
    sample = pd.read_csv(ROOT / "processed" / "portfolio_sample.csv")
    cutoffs = []
    for percent in range(101):
        threshold = percent / 100
        # Each cost coefficient can be scaled independently in the browser.
        principal = compare_policies(sample, 0, threshold, lgd=1, rejection_multiplier=0)
        interest = compare_policies(sample, 0, threshold, lgd=0, rejection_multiplier=1)
        decision = principal["policy_b"]
        cutoffs.append({
            "approved": decision["approved"],
            "defaults": decision["defaults_approved"],
            "defaultPrincipal": decision["cost"],
            "forgoneInterest": interest["policy_b"]["cost"],
        })
    payload = {"loans": len(sample), "cutoffs": cutoffs}
    output.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
