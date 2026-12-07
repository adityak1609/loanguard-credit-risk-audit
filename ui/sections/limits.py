"""Scope, reproducibility and the people behind the research."""
import streamlit as st

from ..components import formatted, source
from ..data import field, report, serving_config
from ..theme import REPO

LINKEDIN_URL = ""


def render():
    st.title("Limits & method")
    st.write("A research audit of historical LendingClub loans. Use synthetic profiles to explore the model.")
    with st.container(border=True, key="evidence_limits"):
        st.header("Where the evidence stops")
        st.markdown(
            "- **Research use.** This demo is for education and portfolio review. Underwriting, pricing "
            "and adverse-action decisions require separate validation and governance.\n"
            "- **Historical accepted loans.** Rejected applicants are missing, and patterns from this lender "
            "and period may transfer poorly.\n"
            "- **Resolved-only target.** The served model uses final statuses among resolved loans. Recent "
            "loans that ended early are overrepresented. The fixed-window audit uses a delinquency-date proxy.\n"
            "- **Estimated economics.** Savings depend on loss given default and the value assigned to forgone "
            "interest. Review outcomes and realized profit are outside this experiment.\n"
            "- **Geography as a proxy.** The audit compares state and masked ZIP approval rates. "
            "Protected-class outcomes and legal fairness remain unmeasured.\n"
            "- **Model explanations.** Drivers describe the fitted score. A changed input can move a prediction "
            "without establishing a causal effect."
        )
    config = serving_config()
    summary = report("data_summary.json")
    manifest = field(config, "model_version")
    with st.container(border=True, key="evidence_method"):
        st.header("Model and data")
        st.markdown(
            f"**{formatted(field(summary, 'n_rows'), ',.0f')} resolved loans** in the prepared LendingClub cohort."
        )
        st.write("The shipped LightGBM uses the recorded feature order and isotonic calibration. "
                 "The Audit compares this terminal-status model with separate fixed-window experiments.")
        st.caption(f"Serving bundle {manifest or 'Not available'} · "
                   f"{field(config, 'trained_on') or 'Split and seed unavailable'}")
        if summary is None:
            st.info("Run `python scripts/prepare_data.py` to regenerate the data summary.")
        source("processed/serving_config.json")
        source("reports/data_summary.json")
    with st.container(border=True, key="evidence_reproduce"):
        st.header("Reproduce the audit")
        st.write("Place the historical LendingClub accepted-loans CSV in the repository root before "
                 "running the scripts. The live demo uses the small files shipped with the repository.")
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
        st.markdown(f"[Repository]({REPO}) · [Model card]({REPO}/blob/main/MODEL_CARD.md) · "
                    f"[Technical notes]({REPO}/blob/main/TECHNICAL.md)")
    st.divider()
    credit = "By [Aditya K](https://github.com/adityak1609)"
    if LINKEDIN_URL:
        credit += f" · [LinkedIn]({LINKEDIN_URL})"
    st.markdown(credit)
