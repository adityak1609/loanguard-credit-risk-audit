"""Visual tokens shared by the interface and its charts."""
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PAPER = "#F6F3EC"
SURFACE = "#FFFFFF"
INK = "#12151A"
MUTED = "#4A5360"
HAIRLINE = "#E3DED3"
ACCENT = "#2347C5"
APPROVE = "#1F7A55"
REVIEW = "#9A6700"
DECLINE = "#B3361F"
BASELINE = "#646A72"
REPO = "https://github.com/adityak1609/loanguard-credit-risk-audit"


def apply_style():
    st.html(ROOT / "assets/style.css")
