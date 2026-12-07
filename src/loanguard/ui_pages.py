"""Streamlit views. Every prediction and report is fetched through the API."""
from __future__ import annotations

import html
import io
import json
import zipfile
from datetime import datetime, timezone
from hashlib import sha256

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from .policy import SCORE_BAND_REASON, review_cause


def numeric(info, label, field, default, step=1):
    schema = info["request_schema"]["properties"][field]
    integer = schema.get("type") == "integer"
    cast = int if integer else float
    interval = info["input_ranges"].get(field)
    hint = (f"Training 1st–99th percentile: {interval['low']:.2f}–{interval['high']:.2f}. "
            "Values outside this interval are allowed but flagged." if interval else None)
    return st.number_input(
        label, min_value=cast(schema["minimum"]), max_value=cast(schema["maximum"]),
        value=cast(st.session_state.get("submitted", {}).get(field, default)),
        step=cast(step), help=hint, key=f"assessment_{field}",
    )


def choice(label, field, options, *, index=0, format_func=str):
    value = st.session_state.get("submitted", {}).get(field, options[index])
    return st.selectbox(
        label, options, index=options.index(value), format_func=format_func, key=f"assessment_{field}",
    )


def show_validation(exc):
    for error in exc.errors(include_input=False, include_context=False):
        field = ".".join(map(str, error["loc"])) or "Application"
        st.error(f"{field}: {error['msg']}")


def render_drivers(result):
    st.subheader("What shaped the model estimate?")
    drivers = pd.DataFrame(result["drivers"]).iloc[::-1]
    if drivers.empty:
        return
    st.markdown("\n".join("- " + driver["reason"] for driver in result["drivers"][:3]))
    fig, ax = plt.subplots(figsize=(7, 4.8))
    colors = ["#175cd3" if v > 0 else "#9dc4ff" for v in drivers.contribution]
    ax.barh(drivers.label, drivers.contribution, color=colors, height=.65)
    ax.axvline(0, color="#aebed3", linewidth=.8)
    ax.set_xlabel("SHAP contribution to raw log-odds")
    ax.tick_params(labelsize=8, colors="#34445f")
    ax.xaxis.grid(True, color="#e8eef7")
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Dark blue increases model risk; pale blue decreases it. "
               "SHAP explains the raw model score, not causality or calibrated percentage points.")


def render_result(result, submitted, info, client):
    policy = result["policy"]
    cause = review_cause(result)
    reference_review = cause == "reference_checks"
    scored_at = datetime.fromisoformat(result["timestamp"]).astimezone(timezone.utc)
    scored_profile = (
        f'<p class="scored-profile">Scored loan <strong>${submitted["loan_amnt"]:,.2f}</strong>'
        f' · {submitted["term_months"]} months · {scored_at:%Y-%m-%d %H:%M} UTC</p>'
    )
    tier = result["risk_band"]
    decision = result["decision"].replace("_", " ").title()
    pct = result["probability"] * 100
    thresholds = result["thresholds"]
    if reference_review:
        st.markdown(f"""
<div class="result-card unassessed">
<div class="result-top"><span class="result-eyebrow">POLICY ASSESSMENT</span>
<span class="risk-chip unassessed">MANUAL REVIEW</span></div>
<h2 class="review-title">Automatic decision withheld</h2>
<p class="risk-desc">This profile is outside supported conditions.
The model estimate is not reliable enough for an automatic decision.</p>
{scored_profile}
</div>""", unsafe_allow_html=True)
        st.subheader("Why this needs review")
        for reason in policy["reasons"]:
            st.markdown("- " + reason["message"])
        st.caption("A review flag is not a rejection. Check the supplied information before reassessing.")
    else:
        base = info["metrics"]["base_rate"]
        relative = f"{result['probability'] / base:.2f}x" if base > 0 else "Unavailable"
        policy_reason = SCORE_BAND_REASON if cause == "score_band" else "Reference checks passed."
        st.markdown(f"""
<div class="result-card {tier}">
<div class="result-top"><span class="result-eyebrow">POLICY ASSESSMENT</span>
<span class="risk-chip {tier}">{decision.upper()}</span></div>
<p class="prob-display">{pct:.1f}<span>%</span></p>
<p class="prob-caption">Model estimate of terminal default probability</p>
<div class="result-divider"></div>
<p class="risk-desc">{policy_reason} The illustrative threshold policy approves below
{thresholds['approve_below']:.0%}, reviews up to {thresholds['decline_at']:.0%}, and declines at or above it.</p>
<div class="prob-bar-container"><div class="prob-bar {tier}" style="width:{pct}%"></div></div>
<div class="stat-row"><div class="stat-pill"><div class="stat-pill-label">vs historical base</div>
<div class="stat-pill-value">{relative}</div></div>
<div class="stat-pill"><div class="stat-pill-label">Model version</div>
<div class="stat-pill-value">{html.escape(result['model_version'])}</div></div></div>
{scored_profile}
</div>
""", unsafe_allow_html=True)
        st.caption("Passing reference checks does not establish affordability or guarantee model reliability.")
    a, b = st.columns(2)
    a.metric("Monthly income", f"$ {policy['monthly_income']:,.2f}")
    b.metric("Monthly loan payment", f"$ {policy['monthly_payment']:,.2f}")
    st.caption(f"Payment / income: {policy['payment_to_income']:.1%} · "
               f"Model {result['model_version']} · Policy {policy['version']} · Research demo")
    if reference_review:
        with st.expander("Model diagnostics (outside supported conditions)"):
            st.metric("Model estimate (unreliable for this profile)", f"{pct:.1f}%")
            st.caption("Displayed for diagnosis only. The final decision remains manual review. "
                       "Historical calibration does not validate this individual estimate.")
            render_drivers(result)
    else:
        render_drivers(result)
    with st.expander("What would change this?"):
        st.caption("Model sensitivity. Grade and interest rate are held fixed; a lender may reprice these changes. "
                   "Every scenario runs the same policy checks. Estimates are hidden for flagged scenarios.")
        fraction = st.slider("Smaller loan as a share of the original", .1, 1., .8, .05)
        if st.button("Compare scenarios"):
            st.session_state["sensitivity"] = client.post(
                "/sensitivity", {"application": submitted, "amount_multiplier": fraction}
            )
        if "sensitivity" in st.session_state:
            scenarios = [{"scenario": r["scenario"], "decision": r["decision"],
                          "model_estimate": None if r["policy"]["requires_review"] else r["probability"],
                          "review_reasons": " | ".join(x["message"] for x in r["policy"]["reasons"])}
                         for r in st.session_state["sensitivity"]["scenarios"]]
            st.dataframe(pd.DataFrame(scenarios), hide_index=True)
    st.download_button("Download assessment", json.dumps(
        {"inputs": submitted, "assessment": result}, indent=2
    ), "assessment.json", "application/json")


def batch_page(client):
    st.header("Batch scoring")
    st.caption("Upload up to 1,000 rows / 2 MiB. Invalid rows are reported separately.")
    template = client.request("GET", "/predict/template").content
    st.download_button("Download CSV template", template, "loan-template.csv", "text/csv")
    upload = st.file_uploader("Loan applications", type="csv", key="batch_csv")
    if upload is None:
        st.session_state.pop("batch_result", None)
        return

    content = upload.getvalue()
    upload_id = (upload.name, sha256(content).hexdigest())
    if st.session_state.get("batch_result", {}).get("upload_id") != upload_id:
        st.session_state.pop("batch_result", None)
    if st.button("Score uploaded applications", type="primary"):
        st.session_state.pop("batch_result", None)
        response = client.request(
            "POST", "/predict/batch/csv", files={"file": (upload.name, content, "text/csv")}
        )
        st.session_state["batch_result"] = {"upload_id": upload_id, "archive": response.content}
    if "batch_result" in st.session_state:
        data = st.session_state["batch_result"]["archive"]
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            scored = archive.read("scored.csv")
            errors = archive.read("errors.csv")
            summary = json.loads(archive.read("summary.json"))
        st.subheader("Batch results")
        st.text(upload.name)
        st.info(f"{summary['scored']} scored · {summary['flagged_for_review']} need manual review · "
                f"{summary['invalid']} invalid")
        show_review_breakdown(summary)
        st.caption(summary["note"])
        preview = pd.read_csv(io.BytesIO(scored))
        preview["model_estimate"] = preview["probability"].where(~preview["review_required"].eq(True))
        st.dataframe(preview[["row", "decision", "assessment_status", "model_estimate", "top_reason"]],
                     hide_index=True)
        st.download_button("Download scored CSV", scored, "scored.csv", "text/csv")
        st.download_button("Download error report", errors, "errors.csv", "text/csv")
        st.download_button("Download complete results", data, "loan-results.zip", "application/zip")
        if summary["invalid"]:
            st.dataframe(pd.read_csv(io.BytesIO(errors)), hide_index=True)
        st.caption(summary["row_numbering"])


def portfolio_page(client):
    st.header("Portfolio simulator")
    st.write("Explore default losses and the opportunity cost of rejecting good loans.")
    source = st.radio("Portfolio source", ["Held-out historical sample", "Upload application CSV"], horizontal=True)
    rows = None
    if source == "Upload application CSV":
        upload = st.file_uploader("Application CSV using the batch template", type="csv", key="portfolio_csv")
        if upload is None:
            st.info("Upload a loan book to simulate model-expected costs.")
            return
        if upload.size > 2 * 1024 * 1024:
            st.error("The upload must be at most 2 MiB.")
            return
        try:
            frame = pd.read_csv(upload, dtype={"zip_code": str})
            if not 1 <= len(frame) <= 1000:
                st.error("Upload between 1 and 1,000 applications.")
                return
            rows = json.loads(frame.to_json(orient="records"))
            for row in rows:
                for key in list(row):
                    if row[key] is None:
                        del row[key]
        except (ValueError, pd.errors.ParserError) as exc:
            st.error(str(exc))
            return
    else:
        st.caption("A deterministic 3,000-row test sample with observed outcomes. "
                   "It does not reproduce or scale the full-test $9.37M estimate.")
    a, b = st.columns(2)
    lgd = a.slider("Loss given default", 0., 1., .622, .01)
    rejection = b.slider("Forgone-interest cost multiplier", 0., 5., 1., .1)
    result = client.post("/portfolio/simulate", {
        "lgd": lgd, "rejection_cost_multiplier": rejection, "rows": rows,
    })
    if result.get("excluded_for_review"):
        st.warning(f"{len(result['excluded_for_review'])} applications need review and are excluded "
                   "from expected-cost estimates.")
        st.json(result["excluded_for_review"])
    if result.get("policy_note"):
        st.caption(result["policy_note"])
    if not result["n"]:
        st.info("No applications are eligible for this simulation after validation and policy checks.")
        if result["errors"]:
            st.json(result["errors"])
        return
    columns = st.columns(4)
    columns[0].metric("Optimal threshold", f"{result['optimal_threshold']:.0%}")
    columns[1].metric("Approval rate", f"{result['approval_rate']:.1%}")
    columns[2].metric("Policy cost", f"$ {result['policy_cost']:,.0f}")
    columns[3].metric("Savings vs approve all", f"$ {result['savings_vs_approve_all']:,.0f}")
    curve = pd.DataFrame(result["curve"])
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(curve.threshold, curve.cost, color="#175cd3", linewidth=2)
    lo, hi = result["near_optimal_range"]
    ax.axvspan(lo, hi, color="#9dc4ff", alpha=.45, label="Within 1% of minimum cost")
    ax.axhline(result["approve_all_cost"], color="#60708b", linestyle="--", label="Approve everyone")
    ax.set(xlabel="Approval threshold", ylabel="Portfolio cost ($)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(f"{result['n']:,} loans · {result['mode'].replace('_', ' ')} · {result['note']}")
    if result.get("errors"):
        st.warning(f"{len(result['errors'])} invalid rows were excluded.")
        st.json(result["errors"])
    st.download_button("Download cost curve", curve.to_csv(index=False), "cost-curve.csv", "text/csv")


def audit_page(client):
    st.header("Model audit")
    audit = client.get("/audit")
    st.caption(audit["note"])
    calibrated = pd.DataFrame(audit["reliability_calibrated"])
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot([0, 1], [0, 1], "--", color="#9dc4ff", label="Perfect calibration")
    ax.plot(calibrated.mean_predicted, calibrated.observed_rate, "o-", color="#175cd3", label="Calibrated")
    ax.set(xlabel="Predicted default rate", ylabel="Observed default rate")
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.subheader("Performance by vintage")
    vintage = pd.DataFrame(audit["temporal_per_year"])
    st.line_chart(vintage.set_index("issue_year")[["auc"]], color="#175cd3")
    st.caption("Separate temporal experiment; late resolved-only vintages have survivorship bias.")
    clean, leaky = st.columns(2)
    clean.metric("Valid application-time AUC", f"{audit['leakage_demo']['valid_auc']:.4f}")
    leaky.metric("Leaky AUC (not deployable)", f"{audit['leakage_demo']['leaky_auc']:.4f}")
    st.write(audit["leakage_demo"]["verdict"])
    st.subheader("Baseline comparisons")
    st.dataframe(pd.DataFrame(audit["baselines"]), hide_index=True)
    comparison = audit.get("model_comparison")
    if comparison:
        st.subheader("Can the model work before loan pricing?")
        st.write("The original applicant-only baseline still uses monthly installment and its income ratio. "
                 "The prepricing comparison also removes those interest-dependent inputs.")
        comparison_frame = pd.DataFrame(comparison["models"])
        st.dataframe(comparison_frame[["model", "n_features", "auc", "ece", "brier", "auc_delta_vs_full",
                                      "uses_grade_or_rate", "uses_rate_dependent_installment"]], hide_index=True)
        st.caption(f"{comparison['test_rows']:,} test loans · {comparison['split']} · "
                   f"Full model: {comparison['full_model_version']}")
        st.caption(comparison["method"])
        with st.expander("Comparison limitations"):
            for limitation in comparison["limitations"]:
                st.write("• " + limitation)
    st.subheader("Geographic screening")
    st.caption(audit["fairness_summary"]["caveat"])
    st.dataframe(pd.DataFrame(audit["fairness_addr_state"]), hide_index=True)
    with st.expander("Masked ZIP results"):
        st.dataframe(pd.DataFrame(audit["fairness_zip_code"]), hide_index=True)


def show_review_breakdown(summary):
    counts = summary["review_breakdown"]
    st.caption(f"Review causes · Reference checks {counts['reference_checks']:,} · "
               f"Score band {counts['score_band']:,}")


def monitoring_page(client, info):
    st.header("Monitoring")
    key = None
    if info["monitoring_requires_key"]:
        key = st.text_input("Operator monitoring key", type="password")
        if not key:
            st.info("Enter the operator key to view live monitoring.")
            return
    days = st.selectbox("Observation window (days)", [7, 30, 90], index=1)
    report = client.get(f"/monitoring?days={days}", monitor_key=key)
    a, b = st.columns(2)
    a.metric("HTTP requests", report["requests"])
    b.metric("Current-model and policy predictions", report["predictions"])
    st.metric("Manual review", report["flagged_for_review"])
    show_review_breakdown(report)
    if report["excluded_older_policy_predictions"]:
        st.caption(f"{report['excluded_older_policy_predictions']} older-policy records are excluded.")
    st.caption(report["note"])
    if report["truncated"]:
        st.warning("The view is capped at the most recent 10,000 records in the window.")
    if report["request_volume"]:
        st.bar_chart(pd.DataFrame(report["request_volume"]).set_index("date"), color="#175cd3")
    st.bar_chart(pd.DataFrame(report["score_distribution"]).set_index("bin"), color="#175cd3")
    if report["drift"]:
        st.subheader("Input drift against the training partition")
        st.dataframe(pd.DataFrame(report["drift"]), hide_index=True)
    screen = report["geographic_screen"]
    if screen:
        st.subheader("Live geographic disparity screen")
        st.caption(screen["note"])
        st.caption(screen["summary"]["caveat"])
        for name, table in screen["tables"].items():
            st.write(name)
            st.dataframe(pd.DataFrame(table), hide_index=True)
        if not screen["tables"]:
            st.info("Optional state/masked-ZIP data is needed for this view.")
    if report["shadow"]:
        st.subheader("Shadow model comparison")
        st.json(report["shadow"])


def other_page(page, client, info):
    {"Batch scoring": lambda: batch_page(client), "Portfolio simulator": lambda: portfolio_page(client),
     "Model audit": lambda: audit_page(client), "Monitoring": lambda: monitoring_page(client, info)}[page]()
