import sys
from pathlib import Path

import requests
import streamlit as st
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from loanguard.client import ApiClient
from loanguard.schemas import LoanApplication
from loanguard.ui_pages import choice, numeric, other_page, render_result, show_validation

st.set_page_config(page_title="LoanGuard | Credit-Risk Model Audit", page_icon="🛡️",
                   layout="wide", initial_sidebar_state="collapsed")
st.markdown(f"<style>{Path(__file__).with_name('ui.css').read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True)
client = ApiClient()
try:
    info = client.get("/model-info")
except (requests.RequestException, RuntimeError) as exc:
    st.error(f"The scoring API is unavailable. {exc}")
    st.info("Start the API and app with docker compose up --build, or run the API locally on port 8000.")
    st.stop()

# Discard old approvals/exports after a model or decision-policy update.
workspace_version = (info["model_version"], info["decision_policy"]["version"])
if st.session_state.get("workspace_version") != workspace_version:
    for state_key in ("assessment", "submitted", "sensitivity", "batch_result"):
        st.session_state.pop(state_key, None)
    st.session_state["workspace_version"] = workspace_version

# ── Workspace header ─────────────────────────────────────────
hero = """
<div class="app-nav">
    <div class="brand"><span class="brand-mark">L<span>G</span></span>
        <span class="brand-name">Loan<span>Guard</span></span></div>
    <div class="nav-status"><span class="status-dot"></span> MODEL AUDIT WORKSPACE</div>
</div>
<div class="hero">
    <div class="hero-content">
        <div class="hero-badge"><span class="badge-spark">✦</span> CREDIT RISK INTELLIGENCE</div>
        <p class="hero-title">Know the risk.<br><span>See the reason.</span></p>
        <p class="hero-sub">Explore calibrated default probability and the factors behind it,
        all in one transparent assessment.</p>
        <div class="hero-metrics">
            <div><strong>__LOANS__</strong><span>resolved loans</span></div>
            <div><strong>__AUC__</strong><span>test AUC</span></div>
            <div><strong>__ECE__</strong><span>calibration ECE</span></div>
        </div>
    </div>
    <div class="hero-visual" aria-hidden="true">
        <div class="hero-orbit orbit-one"></div>
        <div class="hero-orbit orbit-two"></div>
        <div class="hero-orbit orbit-three"></div>
        <div class="signal-card">
            <div class="signal-top"><span class="signal-icon">✦</span><span class="signal-line"></span></div>
            <div class="signal-kicker">Every signal, in context</div>
            <div class="signal-bars"><i></i><i></i><i></i><i></i><i></i><i></i><i></i></div>
            <div class="signal-footer"><span>MODEL INSIGHT</span><span>↗</span></div>
        </div>
    </div>
</div>
"""
hero = hero.replace("__LOANS__", f"{info['training_window']['resolved_rows'] / 1e6:.2f}M")
hero = hero.replace("__AUC__", f"{info['metrics']['auc']:.3f}")
hero = hero.replace("__ECE__", f"{info['metrics']['ece']:.3f}")
st.markdown(hero, unsafe_allow_html=True)


st.caption(f"Model {info['model_version']} · Policy {info['decision_policy']['version']} · Research demo")
page = st.radio("Workspace", ["Assessment", "Batch scoring", "Portfolio simulator", "Model audit", "Monitoring"],
                horizontal=True, label_visibility="collapsed")
if page != "Assessment":
    try:
        other_page(page, client, info)
    except (requests.RequestException, RuntimeError) as exc:
        st.error(str(exc))
    st.stop()

# ── Layout ───────────────────────────────────────────────────
left, right = st.columns([1.16, 1], gap="large")

with left:
    st.markdown('<div class="panel-heading"><span class="panel-step">01</span>'
                '<div><p class="panel-kicker">APPLICATION DETAILS</p>'
                '<h2 class="panel-title">Build a borrower profile</h2></div></div>',
                unsafe_allow_html=True)

    with st.form("borrower_profile", border=False):
        with st.container(border=True):
            st.markdown('<div class="form-section"><span class="form-icon">◈</span>'
                        '<div><h3>Borrower & loan</h3><p>Core application details</p></div></div>',
                        unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                loan_amnt  = numeric(info, "Loan Amount ($)", "loan_amnt", 10000, 500)
                annual_inc = numeric(info, "Annual Income ($)", "annual_inc", 60000, 1000)
                fico       = numeric(info, "FICO Credit Score", "fico_range_low", 700, 1)
                emp_length = choice(
                    "Employment (years)", "emp_length", list(range(11)),
                    format_func=lambda years: "< 1 year" if years == 0 else (
                        "10+ years" if years == 10 else f"{years} year{'s' if years != 1 else ''}"
                    ),
                )
                open_acc   = numeric(info, "Open Accounts", "open_acc", 10, 1)
                mort_acc   = numeric(info, "Mortgage Accounts", "mort_acc", 1, 1)

            with c2:
                int_rate   = numeric(info, "Interest Rate (%)", "int_rate", 12.0, 0.1)
                dti        = numeric(info, "Debt-to-Income Ratio", "dti", 15.0, 0.5)
                revol_util = numeric(info, "Revolving Utilization (%)", "revol_util", 50.0, 1)
                revol_bal  = numeric(info, "Revolving Balance ($)", "revol_bal", 15000, 500)
                pub_rec    = numeric(info, "Public Records", "pub_rec", 0, 1)
                grade      = choice("Loan Grade", "grade", ['A','B','C','D','E','F','G'], index=2)

            home_ownership = choice(
                "Home Ownership", "home_ownership", ['RENT','OWN','MORTGAGE','OTHER'],
                format_func=str.title,
            )
            purpose = choice("Loan Purpose", "purpose", [
                'debt_consolidation','credit_card','home_improvement','other',
                'major_purchase','small_business','car','medical','moving',
                'vacation','house','wedding','renewable_energy','educational'],
                format_func=lambda value: value.replace('_', ' ').title())

        with st.container(border=True):
            st.markdown('<div class="form-section"><span class="form-icon">⌁</span>'
                        '<div><h3>Credit file</h3><p>History and verification</p></div></div>',
                        unsafe_allow_html=True)
            c3, c4 = st.columns(2)
            with c3:
                term_months  = choice("Term (months)", "term_months", [36, 60])
                sub_grade_n  = choice("Sub-grade", "sub_grade_n", [1, 2, 3, 4, 5])
                total_acc    = numeric(info, "Total Accounts", "total_acc", 25, 1)
            with c4:
                delinq_2yrs      = numeric(info, "Delinquencies (2 yrs)", "delinq_2yrs", 0, 1)
                inq_last_6mths   = numeric(info, "Inquiries (6 mths)", "inq_last_6mths", 1, 1)
                credit_hist_yrs  = numeric(info, "Credit History (years)", "credit_history_years", 15.0, 0.5)
            verification_status = choice(
                "Income Verification", "verification_status",
                ['Verified', 'Source Verified', 'Not Verified'])

        with st.expander("Optional geographic monitoring"):
            submitted = st.session_state.get("submitted", {})
            addr_state = st.text_input("State code (e.g. CA)", submitted.get("addr_state") or "",
                                       max_chars=2, key="assessment_addr_state")
            zip_code = st.text_input("Masked ZIP (e.g. 123xx)", submitted.get("zip_code") or "",
                                     max_chars=5, key="assessment_zip_code")
        predict_btn = st.form_submit_button("Analyze default risk  →", type="primary")


payload = {
    "loan_amnt": loan_amnt, "annual_inc": annual_inc, "int_rate": int_rate,
    "dti": dti, "grade": grade, "sub_grade_n": sub_grade_n, "emp_length": emp_length,
    "fico_range_low": fico, "open_acc": open_acc, "total_acc": total_acc,
    "mort_acc": mort_acc, "pub_rec": pub_rec, "revol_bal": revol_bal,
    "revol_util": revol_util, "delinq_2yrs": delinq_2yrs, "inq_last_6mths": inq_last_6mths,
    "term_months": term_months, "credit_history_years": credit_hist_yrs,
    "home_ownership": home_ownership, "purpose": purpose,
    "verification_status": verification_status, "addr_state": addr_state.upper() or None,
    "zip_code": zip_code or None,
}
if predict_btn:
    for state_key in ("assessment", "submitted", "sensitivity"):
        st.session_state.pop(state_key, None)
    try:
        validated = LoanApplication.model_validate(payload)
        with st.spinner("Scoring the application..."):
            result = client.post("/predict", validated.model_dump())
        st.session_state["assessment"] = result
        st.session_state["submitted"] = validated.model_dump()
    except ValidationError as exc:
        show_validation(exc)
    except (requests.RequestException, RuntimeError) as exc:
        st.error(str(exc))

with right:
    st.markdown('<div class="panel-heading"><span class="panel-step">02</span>'
                '<div><p class="panel-kicker">MODEL OUTPUT</p>'
                '<h2 class="panel-title">Your risk assessment</h2></div></div>', unsafe_allow_html=True)
    if "assessment" in st.session_state:
        try:
            render_result(st.session_state["assessment"], st.session_state["submitted"], info, client)
        except (requests.RequestException, RuntimeError) as exc:
            st.error(str(exc))
    else:
        st.markdown("""
<div class="await-card"><div class="await-orbit"><div class="await-core">✦</div></div>
<div class="await-eyebrow">READY WHEN YOU ARE</div>
<p class="await-title">Insight starts with the details.</p>
<p class="await-sub">Complete the profile to see a score, policy suggestion and key drivers.</p></div>
""", unsafe_allow_html=True)
