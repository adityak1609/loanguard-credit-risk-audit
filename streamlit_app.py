"""Streamlit entry point for the LoanGuard research workspace."""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from ui.components import symbol
from ui.theme import REPO, apply_style

st.set_page_config(page_title="LoanGuard | Credit risk observatory",
                   page_icon=":material/stacked_line_chart:", layout="wide")
apply_style()
st.session_state.setdefault("section", "Score")
with st.container(key="workspace_nav"):
    brand, navigation, repository = st.columns([1, 2.5, 1], gap="small", vertical_alignment="center")
    with brand:
        st.markdown('<div class="wordmark"><span class="brand-mark" aria-hidden="true">'
                    '<i></i><i></i><i></i></span><span>LoanGuard</span></div>', unsafe_allow_html=True)
    with navigation:
        section = st.radio(
            "Workspace", ["Score", "Audit", "Policy lab", "Limits & method"], key="section",
            horizontal=True, label_visibility="collapsed",
        )
    with repository:
        st.markdown(f'<div class="repo-wrap"><a class="repo-link" href="{REPO}" target="_blank" '
                    f'rel="noopener noreferrer">{symbol("code")}Repository{symbol("north_east")}</a></div>',
                    unsafe_allow_html=True)
if section == "Score":
    from ui.sections import score
    score.render()
elif section == "Audit":
    from ui.sections import audit
    audit.render()
elif section == "Policy lab":
    from ui.sections import policy
    policy.render()
else:
    from ui.sections import limits
    limits.render()
