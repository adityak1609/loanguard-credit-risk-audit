"""Streamlit entry point for the LoanGuard research workspace."""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from ui.theme import apply_style

st.set_page_config(page_title="LoanGuard | Credit risk audit", layout="wide")
apply_style()
st.session_state.setdefault("section", "Score")
with st.container(key="workspace_nav"):
    brand, navigation = st.columns([1, 2], gap="small", vertical_alignment="center")
    with brand:
        st.markdown('<p class="wordmark">LoanGuard</p>', unsafe_allow_html=True)
    with navigation:
        section = st.radio(
            "Workspace", ["Score", "Audit", "Limits & method"], key="section",
            horizontal=True, label_visibility="collapsed",
        )
if section == "Score":
    from ui.sections import score
    score.render()
elif section == "Audit":
    from ui.sections import audit
    audit.render()
else:
    from ui.sections import limits
    limits.render()
