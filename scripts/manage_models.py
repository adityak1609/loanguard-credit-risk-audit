"""Operator-only registry changes; no HTTP endpoint can promote a model."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from loanguard.registry import Registry
from loanguard.service import Bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["status", "register", "shadow", "promote", "rollback"])
    parser.add_argument("--registry", type=Path, default=Path("models/registry.json"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--version", help="Use 'off' to disable shadow scoring")
    args = parser.parse_args()
    registry = Registry(args.registry)
    if args.action == "status":
        result = registry.read()
    else:
        version = None if args.version == "off" else args.version
        if args.action == "register":
            if not args.manifest:
                parser.error("register requires --manifest")
            Bundle(args.manifest.resolve())
        elif args.action in ("shadow", "promote"):
            if args.action == "promote" and not version:
                parser.error("promote requires --version")
            if version:
                Bundle(registry.manifest_path(version))
        elif args.action == "rollback":
            previous = registry.read().get("previous")
            if not previous:
                parser.error("No previous champion available")
            Bundle(registry.manifest_path(previous))
        result = registry.change(args.action, version, args.manifest)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
