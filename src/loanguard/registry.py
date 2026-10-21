"""Atomic local registry. Only operator CLI actions can change active versions."""
from __future__ import annotations

import json
import os
from pathlib import Path

from filelock import FileLock

from .bundle import sha256

REQUIRED = {"booster.txt", "calibration.json", "feature_spec.json", "training_profile.json",
            "portfolio_sample.csv", "validation_bins.csv"}


def load_manifest(path):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not REQUIRED.issubset(manifest["artifacts"]):
        raise ValueError("Manifest is missing required artifacts")
    for name, digest in manifest["artifacts"].items():
        artifact = (path.parent / name).resolve()
        if artifact.parent != path.parent or not artifact.is_file():
            raise ValueError("Artifact paths must be files in the bundle directory")
        if sha256(artifact) != digest:
            raise ValueError(f"Artifact checksum mismatch: {name}")
    limits = manifest["thresholds"]
    if not 0 <= limits["approve_below"] < limits["decline_at"] <= 1:
        raise ValueError("Invalid decision thresholds")
    return manifest


class Registry:
    def __init__(self, path):
        self.path = Path(path).resolve()

    def read(self):
        return json.loads(self.path.read_text(encoding="utf-8"))

    def manifest_path(self, version, state=None):
        state = state or self.read()
        return (self.path.parent / state["versions"][version]).resolve()

    def change(self, action, version=None, manifest_path=None):
        with FileLock(str(self.path) + ".lock", timeout=10):
            state = self.read()
            if action == "register":
                manifest_path = Path(manifest_path).resolve()
                manifest = load_manifest(manifest_path)
                version = manifest["model_version"]
                if version in state["versions"]:
                    raise ValueError("Version already registered; use a new immutable version")
                state["versions"][version] = os.path.relpath(manifest_path, self.path.parent)
            elif action == "shadow":
                if version is not None:
                    load_manifest(self.manifest_path(version, state))
                state["challenger"] = version
            elif action == "promote":
                load_manifest(self.manifest_path(version, state))
                if version != state["champion"]:
                    state["previous"] = state["champion"]
                    state["champion"] = version
                    state["challenger"] = None
            elif action == "rollback":
                if not state.get("previous"):
                    raise ValueError("No previous champion available")
                load_manifest(self.manifest_path(state["previous"], state))
                state["champion"], state["previous"] = state["previous"], state["champion"]
                state["challenger"] = None
            else:
                raise ValueError("Unknown registry action")
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
            os.replace(temporary, self.path)
        return state
