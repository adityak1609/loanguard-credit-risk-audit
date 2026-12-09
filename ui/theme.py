"""Visual tokens shared by the interface and its charts."""
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PAPER = "#F6F6FA"
SURFACE = "#FFFFFF"
INK = "#201C34"
MUTED = "#645F75"
HAIRLINE = "#DFDEE9"
ACCENT = "#6543D9"
APPROVE = "#166954"
REVIEW = "#8B590B"
DECLINE = "#AE3E59"
BASELINE = "#68728A"
REPO = "https://github.com/adityak1609/loanguard-credit-risk-audit"


def apply_style():
    for stylesheet in ("style.css", "score.css", "evidence.css"):
        st.html(ROOT / "assets" / stylesheet)
