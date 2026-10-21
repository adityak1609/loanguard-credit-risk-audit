"""Export native model, profile, policy, scored sample and hashes."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from loanguard.bundle import build_bundle

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, default=Path("processed"))
    parser.add_argument("--data", type=Path, default=Path("processed/loans.parquet"))
    parser.add_argument("--version", default="loanguard-v1")
    args = parser.parse_args()
    result = build_bundle(args.directory, args.data, args.version)
    print(f"Built {result['model_version']}: {result['thresholds']}")
