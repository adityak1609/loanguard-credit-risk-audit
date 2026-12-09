"""Scope, reproducibility and the people behind the research."""
from html import escape

import streamlit as st

from ..components import formatted, page_intro
from ..data import field, report, serving_config
from ..theme import REPO

LINKEDIN_URL = ""


def details(rows):
    items = "".join(f"<div><dt>{escape(label)}</dt><dd>{escape(copy)}</dd></div>" for label, copy in rows)
    st.markdown(f'<dl class="method-details">{items}</dl>', unsafe_allow_html=True)


def render():
    page_intro("Limits & method", "What the historical LendingClub data can tell us, and how to reproduce the audit.")
    with st.container(border=True, key="evidence_limits"):
        st.header("Where the evidence stops")
        details([
            ("Research use", "Use synthetic applications for education and review. Underwriting, pricing, "
             "and adverse-action decisions require separate validation and governance."),
            ("Accepted applicants", "The data covers people who received a LendingClub loan. Results may "
             "transfer poorly to rejected applicants, other lenders, and other periods."),
            ("Resolved loans", "The served model uses final statuses, which overrepresent recent loans "
             "that ended early. The fixed-window audit uses a delinquency-date proxy."),
            ("Estimated economics", "Savings depend on the assumed loss and forgone interest. "
             "Manual-review outcomes and realized profit were outside the experiment."),
            ("Geographic proxy", "The screen compares approvals by state and masked ZIP. Protected-class "
             "outcomes and legal fairness remain unmeasured."),
            ("Model explanations", "Drivers show which inputs influenced the fitted score. "
             "A change in a prediction alone cannot establish cause and effect."),
        ])
    config = serving_config()
    summary = report("data_summary.json")
    manifest = field(config, "model_version")
    with st.container(border=True, key="evidence_method"):
        st.header("Model and data")
        st.write("The shipped LightGBM uses the recorded feature order and isotonic calibration. "
                 "The Audit compares this terminal-status model with separate fixed-window experiments.")
        details([
            ("Resolved loans", formatted(field(summary, "n_rows"), ",.0f")),
            ("Serving bundle", manifest or "Not available"),
            ("Training split", field(config, "trained_on") or "Not available"),
        ])
        if summary is None:
            st.info("Run `python scripts/prepare_data.py` to regenerate the data summary.")
        st.caption(f"[Serving configuration]({REPO}/blob/main/processed/serving_config.json) · "
                   f"[Data summary]({REPO}/blob/main/reports/data_summary.json)")
    with st.container(border=True, key="evidence_reproduce"):
        st.header("Reproduce the audit")
        st.write("Place the historical LendingClub accepted-loans CSV in the repository root. "
                 "The repository guide documents the download and setup.")
        with st.container(horizontal=True, gap="small"):
            for label, path in (
                ("Repository", ""), ("Model card", "/blob/main/MODEL_CARD.md"),
                ("Technical notes", "/blob/main/TECHNICAL.md"),
            ):
                st.link_button(label, f"{REPO}{path}", icon=":material/arrow_outward:")
        with st.expander("Commands in run order"):
            st.code(
                "python scripts/prepare_data.py\n"
                "python scripts/run_baselines.py\n"
                "python scripts/train_calibrate.py\n"
                "python scripts/build_serving_bundle.py\n"
                "python scripts/temporal_validation.py\n"
                "python scripts/horizon_validation.py\n"
                "python scripts/leakage_demo.py\n"
                "python scripts/drift_diagnosis.py\n"
                "python scripts/fairness_audit.py\n"
                "python scripts/export_ui_stats.py",
                language="bash",
            )
    st.divider()
    credit = "By [Aditya K](https://github.com/adityak1609)"
    if LINKEDIN_URL:
        credit += f" · [LinkedIn]({LINKEDIN_URL})"
    st.caption(credit)
