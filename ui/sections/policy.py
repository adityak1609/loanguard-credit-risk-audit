"""Compare two approval cutoffs against the same held-out loans."""
import streamlit as st

from loanguard.portfolio import compare_policies

from ..components import page_intro, source, unavailable
from ..data import load_model, read_csv


BUILD_SAMPLE = "python scripts/build_serving_bundle.py"


def policy_card(name, result, sample_size):
    approved = result["approved"]
    rate = result["approval_rate"]
    st.markdown(
        f'<article class="policy-card" data-policy="{name}">'
        f'<header class="policy-card-header"><h3>{name}</h3>'
        f'<span class="policy-cutoff">{result["cutoff"]:.0%} cutoff</span></header>'
        f'<p class="policy-rate">{rate:.1%} <small>approved</small></p>'
        f'<div class="policy-bar" aria-hidden="true"><span style="width:{rate:.4%}"></span></div>'
        '<dl>'
        f'<div><dt>Approved loans</dt><dd>{approved:,} / {sample_size:,}</dd></div>'
        f'<div><dt>Observed defaults among approvals</dt><dd>{result["defaults_approved"]:,}</dd></div>'
        f'<div><dt>Estimated cost</dt><dd>${result["cost"]:,.0f}</dd></div>'
        '</dl>'
        '</article>',
        unsafe_allow_html=True,
    )


def change_summary(comparison):
    first, second = comparison["policy_a"], comparison["policy_b"]
    approvals = second["approved"] - first["approved"]
    change = second["cost"] - first["cost"]
    sign = "+" if change >= 0.5 else "−" if change <= -0.5 else ""
    signed_cost = f"{sign}${abs(change):,.0f}"
    switched = comparison["switched_count"]
    defaults = comparison["switched_defaults"]

    with st.container(border=True, key="evidence_policy_change"):
        st.header("What changes under Policy B?")
        approval, outcomes, costs = st.columns(3, gap="small")
        approval.metric("Approval change", f"{approvals:+,} loans" if approvals else "0 loans")
        outcomes.metric("Observed defaults in switched loans", f"{defaults:,} of {switched:,}" if switched else "—")
        costs.metric("Estimated cost change", signed_cost)
        if approvals:
            direction = "approved" if approvals > 0 else "declined"
            subject, verb = ("loan", "is") if switched == 1 else ("loans", "are")
            st.caption(f"{switched:,} {subject} {verb} newly {direction} under Policy B. "
                       f"Their observed default rate was {defaults / switched:.1%}.")
        else:
            st.caption("Both cutoffs make the same decisions on this sample.")


def render():
    page_intro("Policy lab", "Compare two approval cutoffs on the same historical loans and see what each decision costs.")
    try:
        sample = read_csv(load_model().directory / "portfolio_sample.csv")
    except (OSError, ValueError, KeyError, ImportError):
        sample = None
    if sample is None:
        unavailable(BUILD_SAMPLE, "The held-out portfolio sample")
        return

    with st.container(border=True, key="evidence_policy_controls"):
        st.header("Set your approval rules")
        st.caption(f"Both policies use the same {len(sample):,} resolved LendingClub loans from the held-out test set. "
                   "Each rule approves a loan when its predicted default risk is below the cutoff.")
        first, second, loss = st.columns(3, gap="small")
        cutoff_a = first.slider("Policy A cutoff", 0, 100, 40, format="%d%%", key="policy_cutoff_a")
        cutoff_b = second.slider("Policy B cutoff", 0, 100, 50, format="%d%%", key="policy_cutoff_b")
        lgd = loss.slider("Loss given default", 0.0, 100.0, 62.2, step=0.1, format="%.1f%%", key="policy_lgd",
                          help="The percentage of principal assumed lost when an approved loan defaults.")

    try:
        comparison = compare_policies(sample, cutoff_a / 100, cutoff_b / 100, lgd / 100)
    except ValueError:
        unavailable(BUILD_SAMPLE, "The held-out portfolio sample")
        return

    first, second = st.columns(2, gap="small")
    with first:
        policy_card("Policy A", comparison["policy_a"], len(sample))
    with second:
        policy_card("Policy B", comparison["policy_b"], len(sample))
    change_summary(comparison)

    with st.expander("How the costs are estimated"):
        st.write("For loans that defaulted in the historical data, approval costs the loan amount multiplied by "
                 "loss given default. For loans that repaid, declining costs the interest the lender would have earned. "
                 "The totals use historical outcomes and the selected assumption. The cohort covers previously accepted, "
                 "resolved loans.")
        source("processed/portfolio_sample.csv", "View the held-out portfolio sample")
