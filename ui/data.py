"""Read tracked reports and the verified serving bundle."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from .theme import ROOT


@st.cache_data(show_spinner=False)
def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@st.cache_data(show_spinner=False)
def read_csv(path: Path, columns: tuple[str, ...] = ()):
    try:
        frame = pd.read_csv(path)
    except (OSError, ValueError):
        return None
    if frame.empty or not set(columns).issubset(frame.columns):
        return None
    if columns:
        frame = frame.dropna(subset=list(columns))
    return None if frame.empty else frame


def report(name, *columns):
    path = ROOT / "reports" / name
    return read_json(path) if path.suffix == ".json" else read_csv(path, columns)


def serving_config():
    config = read_json(ROOT / "processed/serving_config.json")
    return config if isinstance(config, dict) else {}


def field(data, *keys):
    for key in keys:
        if not isinstance(data, dict):
            return None
        data = data.get(key)
    return data


@st.cache_resource(show_spinner=False)
def load_model():
    from loanguard.service import Bundle

    config = serving_config()
    manifest = config.get("manifest")
    if not manifest:
        raise ValueError("Serving manifest is unavailable")
    return Bundle(ROOT / "processed" / manifest)
