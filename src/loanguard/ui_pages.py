"""Streamlit views. Every prediction and report is fetched through the API."""
from __future__ import annotations

import html
import io
import json
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st



def numeric(info, label, field, default, step=1):
    schema = info["request_schema"]["properties"][field]
    integer = schema.get("type") == "integer"
    cast = int if integer else float
    interval = info["input_ranges"].get(field)
    hint = (f"Training 1st–99th percentile: {interval['low']:.2f}–{interval['high']:.2f}. "
            "Values outside this interval are allowed but flagged." if interval else None)
    return st.number_input(
        label, min_value=cast(schema["minimum"]), max_value=cast(schema["maximum"]),
        value=cast(default), step=cast(step), help=hint,
    )


def show_validation(exc):
    for error in exc.errors(include_input=False, include_context=False):
        field = ".".join(map(str, error["loc"])) or "Application"
        st.error(f"{field}: {error['msg']}")


def render_result(result, submitted, info, client):
    tier = result["risk_band"]
    decision = result["decision"].replace("_", " ").title()
    pct = result["probability"] * 100
    thresholds = result["thresholds"]
    base = info["metrics"]["base_rate"]
    st.markdown(f"""
<div class="result-card {tier}">
<div class="result-top"><span class="result-eyebrow">CALIBRATED RISK SCORE</span>
<span class="risk-chip {tier}">{decision.upper()}</span></div>
<p class="prob-display">{pct:.1f}<span>%</span></p>
<p class="prob-caption">Estimated terminal default probability</p>
<div class="result-divider"></div>
<p class="risk-desc">Approve below {thresholds['approve_below']:.0%};
manual review up to {thresholds['decline_at']:.0%}; decline at or above it.</p>
<div class="prob-bar-container"><div class="prob-bar {tier}" style="width:{pct}%"></div></div>
<div class="stat-row">
<div class="stat-pill"><div class="stat-pill-label">vs portfolio base</div>
<div class="stat-pill-value">{result['probability'] / base:.2f}x</div></div>
<div class="stat-pill"><div class="stat-pill-label">Model version</div>
<div class="stat-pill-value">{html.escape(result['model_version'])}</div></div>
</div></div>""", unsafe_allow_html=True)
    st.caption("Research policy suggestion, not a lending decision. "
               "The review band reflects uncertainty in validation costs.")
    for warning in result["warnings"]:
        st.warning(warning)
    st.subheader("What shaped this score?")
    for driver in result["drivers"][:3]:
        st.write("• " + driver["reason"])
    drivers = pd.DataFrame(result["drivers"]).iloc[::-1]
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
    with st.expander("What would change this?"):
        st.caption("Model sensitivity. Grade and interest rate are held fixed; a lender may reprice these changes.")
        fraction = st.slider("Smaller loan as a share of the original", .1, 1., .8, .05)
        if st.button("Compare scenarios"):
            st.session_state["sensitivity"] = client.post(
                "/sensitivity", {"application": submitted, "amount_multiplier": fraction}
            )
        if "sensitivity" in st.session_state:
            scenarios = pd.DataFrame(st.session_state["sensitivity"]["scenarios"])
            st.dataframe(scenarios[["scenario", "probability", "decision"]], hide_index=True)
    st.download_button("Download assessment", json.dumps(
        {"inputs": submitted, "assessment": result}, indent=2
    ), "assessment.json", "application/json")


def batch_page(client):
    st.header("Batch scoring")
    st.caption("Upload up to 1,000 rows / 2 MiB. Invalid rows are reported separately.")
    template = client.request("GET", "/predict/template").content
    st.download_button("Download CSV template", template, "loan-template.csv", "text/csv")
    upload = st.file_uploader("Loan applications", type="csv", key="batch_csv")
    if upload is not None and st.button("Score uploaded applications", type="primary"):
        response = client.request(
            "POST", "/predict/batch/csv", files={"file": (upload.name, upload.getvalue(), "text/csv")}
        )
        st.session_state["batch_zip"] = response.content
    if "batch_zip" in st.session_state:
        data = st.session_state["batch_zip"]
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            scored = archive.read("scored.csv")
            errors = archive.read("errors.csv")
            summary = json.loads(archive.read("summary.json"))
        st.success(f"{summary['scored']} scored; {summary['invalid']} invalid.")
        st.dataframe(pd.read_csv(io.BytesIO(scored)), hide_index=True)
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
    if not result["n"]:
        st.error("No valid applications.")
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
    st.subheader("Geographic screening")
    st.caption(audit["fairness_summary"]["caveat"])
    st.dataframe(pd.DataFrame(audit["fairness_addr_state"]), hide_index=True)
    with st.expander("Masked ZIP results"):
        st.dataframe(pd.DataFrame(audit["fairness_zip_code"]), hide_index=True)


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
    b.metric("Current-model application predictions", report["predictions"])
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
