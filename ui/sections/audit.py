"""Seven pieces of evidence behind the LoanGuard score."""
from contextlib import contextmanager
from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from ..charts import show
from ..components import formatted, money_millions, page_intro, source, unavailable
from ..data import field, report
from ..labels import FEATURE_LABELS, MODEL_LABELS
from ..theme import ACCENT, BASELINE, DECLINE, INK, REPO


TOPICS = {
    "baseline": "Model ranking",
    "calibration": "Calibration",
    "economics": "Loan economics",
    "vintage": "Vintage effects",
    "leakage": "Leakage",
    "drift": "Drift",
    "fairness": "Geography",
}


@contextmanager
def evidence(key, question, sources, command, method):
    with st.container(border=True, key=f"evidence_{key}"):
        summary, analysis = st.columns([1, 1.65], gap="large")
        with summary:
            st.header(question, anchor=f"study-{key}")
        with analysis:
            yield summary
        with summary:
            primary = sources[0]
            source(f"reports/{primary}", primary)
            with st.expander("Method and reproduction"):
                st.write(method)
                st.code(command, language="bash")
                if len(sources) > 1:
                    st.markdown(" · ".join(f"[{path}]({REPO}/blob/main/reports/{path})" for path in sources[1:]))


def finding(value, copy, *, adverse=False):
    style = " adverse" if adverse else ""
    st.markdown(
        f'<div class="audit-finding"><span class="evidence-number{style}">{escape(value)}</span>'
        f'<p class="audit-summary">{escape(copy)}</p></div>',
        unsafe_allow_html=True,
    )


def bars(frame, category, measure, palette, *, fmt=".3f", height=165, domain=None):
    x = alt.X(f"{measure}:Q", title=None, axis=alt.Axis(format=fmt), scale=alt.Scale(domain=domain)
              if domain else alt.Scale(zero=True))
    base = alt.Chart(frame).encode(
        x=x,
        y=alt.Y(f"{category}:N", title=None, sort=list(frame[category]), axis=alt.Axis(labelLimit=150)),
    )
    marks = {"size": 12, "cornerRadiusEnd": 3}
    bar = base.mark_bar(**marks).encode(
        color=alt.Color("Color:N", scale=None),
        tooltip=[f"{category}:N", alt.Tooltip(f"{measure}:Q", format=fmt)],
    ) if palette is None else base.mark_bar(**marks, color=palette).encode(
        tooltip=[f"{category}:N", alt.Tooltip(f"{measure}:Q", format=fmt)]
    )
    labels = base.mark_text(align="left", dx=5, color=INK, font="monospace", fontSize=11).encode(
        text=alt.Text(f"{measure}:Q", format=fmt),
    )
    return (bar + labels).properties(height=height)


def baselines():
    cmd = "python scripts/run_baselines.py"
    with evidence("baseline", "Does it beat the lender’s own scorecard?", ["baselines.csv"], cmd,
                  "Each model ranks the same held-out loans. AUC measures how often a defaulted "
                  "loan is ranked above a repaid loan. Random ranking scores 0.5.") as summary:
        data = report("baselines.csv", "model", "auc")
        if data is None:
            unavailable(cmd)
            return
        frame = data.assign(Model=data.model.map(MODEL_LABELS),
                            Color=data.model.map(lambda m: ACCENT if m == "full" else BASELINE))
        full = data.loc[data.model.eq("full"), "auc"]
        incumbent = data.loc[data.model.eq("incumbent_only"), "auc"]
        delta = None if full.empty or incumbent.empty else float(full.iloc[0] - incumbent.iloc[0])
        with summary:
            finding(formatted(delta, "+.3f"), "AUC gain over the incumbent scorecard on this historical split."
                    if delta is not None else "The comparison requires both model rows.")
        show(bars(frame.dropna(subset=["Model"]), "Model", "auc", None, domain=[0, 1]),
             "Held-out AUC by model", "Ranking performance on the same set of loans.", height=165)


def calibration():
    cmd = "python scripts/train_calibrate.py"
    sources = ["calibration.csv", "reliability_calibrated.csv", "reliability_weighted.csv"]
    with evidence("calibration", "Are the outputs real probabilities?", sources, cmd,
                  "Loans are grouped by predicted probability and compared with observed default "
                  "rates. A point above the diagonal means the model underestimated risk in that group. "
                  "Points represent bins of different sizes.") as summary:
        variants = {"Calibrated": ("reliability_calibrated.csv", "unweighted_isotonic", ACCENT),
                    "Class-weighted": ("reliability_weighted.csv", "weighted_raw", DECLINE)}
        choice = st.radio("Probability variant", list(variants), horizontal=True)
        file, name, color = variants[choice]
        frame = report(file, "mean_predicted", "observed_rate", "n")
        metrics = report("calibration.csv", "variant", "ece")
        selected = None if metrics is None else metrics.loc[metrics.variant.eq(name), "ece"]
        error = None if selected is None or selected.empty else float(selected.iloc[0])
        with summary:
            finding(formatted(error, ".3f"), "Average gap between predicted and observed rates, weighted by loan count.")
        if frame is None:
            unavailable(cmd)
            return
        labels = {"mean_predicted": "Predicted", "observed_rate": "Observed", "n": "Loans"}
        frame = frame.rename(columns=labels)
        diagonal = pd.DataFrame({"Predicted": [0., 1.], "Observed": [0., 1.]})
        x = alt.X("Predicted:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1]))
        y = alt.Y("Observed:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1]))
        perfect = alt.Chart(diagonal).mark_line(color=BASELINE, strokeDash=[5, 4]).encode(x=x, y=y)
        reference = alt.Chart(pd.DataFrame({"Predicted": [.66], "Observed": [.66]})).mark_text(
            align="right", dy=-10, color=BASELINE, text="Perfect calibration",
        ).encode(x=x, y=y)
        actual = alt.Chart(frame).mark_line(point=True, color=color).encode(
            x=x, y=y, tooltip=[alt.Tooltip("Predicted:Q", format=".1%"),
                                alt.Tooltip("Observed:Q", format=".1%"), "Loans:Q"],
        )
        title = "Observed default rate by predicted probability"
        show(perfect + actual + reference, title,
             "Predicted versus observed default rate. Diagonal shows perfect calibration.")


def economics():
    cmd = "python scripts/train_calibrate.py"
    sources = ["decision.json", "cost_curve_test.csv", "lgd_sensitivity.csv", "data_summary.json"]
    with evidence("economics", "What cutoff do the economics imply?", sources, cmd,
                  "The validation search trades default principal loss against forgone interest. "
                  "The reported cutoff is the midpoint of the near-optimal validation band. The "
                  "curve shows the held-out test set. Each loss assumption below has its own fitted cutoff.") as panel:
        summary = report("decision.json")
        cutoff = field(summary, "threshold_selected_on_val")
        savings = field(summary, "test", "savings_vs_approve_all")
        approval = field(summary, "test", "approval_rate")
        with panel:
            finding(money_millions(savings), f"Estimated loss avoided vs approving all. "
                    f"Approval at the historical cutoff was {formatted(approval, '.1%')}.")
        frame = report("cost_curve_test.csv", "threshold", "total_cost")
        interval = field(summary, "val", "flat_region")
        if frame is None:
            unavailable(cmd, "The cost curve")
        else:
            curve = frame.assign(Cost=frame.total_cost / 1e6)
            chart = alt.Chart(curve).mark_line(color=ACCENT, strokeWidth=2.5).encode(
                x=alt.X("threshold:Q", title="Approval cutoff", axis=alt.Axis(format="%")),
                y=alt.Y("Cost:Q", title="Test cost ($M)", scale=alt.Scale(zero=False)),
                tooltip=[alt.Tooltip("threshold:Q", title="Cutoff", format=".0%"),
                         alt.Tooltip("Cost:Q", title="Cost ($M)", format=".2f")],
            )
            if isinstance(interval, list) and len(interval) == 2 and all(isinstance(v, (int, float)) for v in interval):
                band = alt.Chart(pd.DataFrame({"low": [interval[0]], "high": [interval[1]]})).mark_rect(
                    color=ACCENT, opacity=.12,
                ).encode(x="low:Q", x2="high:Q")
                chart = band + chart
                st.caption(f"Validation band {interval[0]:.0%}–{interval[1]:.0%}.")
            if cutoff is not None:
                rule = alt.Chart(pd.DataFrame({"cutoff": [cutoff]})).mark_rule(
                    color=DECLINE, strokeDash=[5, 3], strokeWidth=2,
                ).encode(x="cutoff:Q")
                marker = alt.Chart(pd.DataFrame({"cutoff": [cutoff]})).mark_text(
                    color=DECLINE, align="left", dx=5, y=12,
                    text=f"{formatted(cutoff, '.0%')} chosen",
                ).encode(x="cutoff:Q")
                chart += rule + marker
            show(chart, "Test costs flatten near the validation cutoff", "Test cost across approval cutoffs.")
        sensitivity = report("lgd_sensitivity.csv", "lgd", "threshold", "savings_vs_approve_all")
        if sensitivity is None:
            unavailable(cmd, "Loss sensitivity")
            return
        st.markdown("**How sensitive is the result to losses?**")
        choice = st.select_slider("Loss given default", list(sensitivity.lgd),
                                  format_func=lambda x: f"{x:.1%}", help="Share of principal lost when a loan defaults.")
        row = sensitivity.loc[sensitivity.lgd.eq(choice)].iloc[0]
        left, right = st.columns(2)
        left.metric("Cutoff in this run", formatted(row.threshold, ".0%"))
        right.metric("Estimated loss avoided", money_millions(row.savings_vs_approve_all))
        st.caption(f"Across these runs, savings range from "
                   f"{money_millions(sensitivity.savings_vs_approve_all.min())} to "
                   f"{money_millions(sensitivity.savings_vs_approve_all.max())}.")


def vintage():
    cmd = "python scripts/temporal_validation.py\npython scripts/horizon_validation.py"
    sources = ["temporal.json", "horizon_validation.json", "data_summary.json", "horizon_by_year.csv"]
    with evidence("vintage", "Did performance decay, or did the test cohort change?", sources, cmd,
                  "Resolved-only vintage comparisons select loans that reached a final status by the "
                  "snapshot. The fixed-window study keeps eligible loans for the same length of time, "
                  "using a delinquency-date proxy. The targets and eligible cohorts differ.") as summary:
        resolved = field(report("temporal.json"), "auc_drop")
        fixed = field(report("horizon_validation.json"), "auc_drop")
        drop = f"{resolved:.3f} → {fixed:.3f}" if resolved is not None and fixed is not None else "Not available"
        with summary:
            finding(drop, "The AUC decline is smaller with a fixed observation window.")
        if resolved is not None and fixed is not None:
            frame = pd.DataFrame({"Cohort": ["Resolved only", "Fixed window"],
                                  "Drop": [resolved, fixed], "Color": [DECLINE, ACCENT]})
            show(bars(frame, "Cohort", "Drop", None, domain=[0, max(resolved, fixed) * 1.4]),
                 "Equal observation windows shrink the apparent drop", "AUC drop by target.", height=84)
        historical = field(report("data_summary.json"), "by_year")
        cohort = report("horizon_by_year.csv", "issue_year", "default_rate")
        needed = {"issue_year", "default_rate"}
        resolved_frame = pd.DataFrame(historical or [])
        if cohort is None or not needed.issubset(resolved_frame.columns):
            unavailable("python scripts/prepare_data.py", "Vintage default rates")
            return
        x = alt.X("issue_year:O", title="Origination year", axis=alt.Axis(labelAngle=0, labelOverlap=True))
        y = alt.Y("default_rate:Q", title="Observed default rate", axis=alt.Axis(format="%"))
        chart = alt.Chart(resolved_frame).mark_line(color=DECLINE, point=True).encode(
            x=x, y=y, tooltip=[alt.Tooltip("issue_year:O", title="Year"),
                             alt.Tooltip("default_rate:Q", title="Resolved only", format=".1%")],
        )
        chart += alt.Chart(cohort).mark_line(color=ACCENT, point=True).encode(
            x=x, y=y, tooltip=[alt.Tooltip("issue_year:O", title="Year"),
                             alt.Tooltip("default_rate:Q", title="Fixed window", format=".1%")],
        )
        for frame, name, color in ((resolved_frame, "Resolved only", DECLINE), (cohort, "Fixed window", ACCENT)):
            final_year = frame.nlargest(1, "issue_year")
            chart += alt.Chart(final_year).mark_text(
                text=name, align="right", dx=-4, dy=-9, color=color,
            ).encode(x=x, y=y)
        show(chart, "Default rates by origination year",
             "The labeled lines compare resolved loans with a fixed observation window.")
        st.caption("Each line uses a different definition of default.")


def leakage():
    cmd = "python scripts/leakage_demo.py"
    with evidence("leakage", "Why can public scores look almost perfect?", ["leakage_demo.json"], cmd,
                  "The experiment holds the model family and split fixed and adds information "
                  "available only after origination. That information is unavailable at application time.") as summary:
        data = report("leakage_demo.json")
        valid, leaked = field(data, "valid_auc"), field(data, "leaky_auc")
        if valid is None or leaked is None:
            unavailable(cmd)
            return
        with summary:
            finding(f"{valid:.3f} → {leaked:.4f}", "AUC rises when the model sees post-loan information.", adverse=True)
        selections = {"Application time": (valid, ACCENT), "Post-loan leakage": (leaked, DECLINE)}
        choice = st.radio("Feature availability", list(selections), horizontal=True)
        measure, color = selections[choice]
        frame = pd.DataFrame({"Inputs": [choice], "AUC": [measure]})
        show(bars(frame, "Inputs", "AUC", color, fmt=".4f", domain=[0, 1.16]),
             "Post-loan fields inflate the score" if choice == "Post-loan leakage" else "Predictors are available at application time",
             "Held-out AUC for the selected set of inputs.", height=55)
        leaked_features = field(data, "leaky_columns_in_top10_importance")
        if choice == "Post-loan leakage" and leaked_features:
            st.markdown("**Post-loan inputs among the most influential**")
            st.markdown("\n".join(f"- {FEATURE_LABELS.get(name, 'Other post-loan field')}"
                                  for name in leaked_features))


def drift():
    cmd = "python scripts/drift_diagnosis.py"
    sources = ["drift_diagnosis.json", "drift_feature_ablation.csv",
               "drift_training_window.csv", "drift_feature_shift.csv"]
    with evidence("drift", "What explains the remaining drift?", sources, cmd,
                  "The study tests feature families and training windows. Population Stability Index "
                  "(PSI) summarizes how much an input distribution shifted. It measures change in "
                  "the inputs themselves. The economic mechanism is unknown.") as panel:
        summary = report("drift_diagnosis.json")
        recovered = field(summary, "share_of_original_drop_recovered")
        with panel:
            finding(formatted(recovered, ".0%"), "Share of the fixed-window AUC drop recovered by refreshing "
                    "training with 2015 data. The mechanism is unknown.")
        ablation = report("drift_feature_ablation.csv", "feature_set", "auc_drop")
        if ablation is None:
            unavailable(cmd, "Feature-family results")
        else:
            frame = ablation.assign(Family=ablation.feature_set.map(MODEL_LABELS)).dropna(subset=["Family"])
            show(bars(frame, "Family", "auc_drop", DECLINE, domain=[0, float(frame.auc_drop.max()) * 1.4]),
                 "Borrower inputs lose more ranking power", "AUC decline by feature family.", height=145)
        window = report("drift_training_window.csv", "training_window", "test_auc")
        if window is None:
            unavailable(cmd, "Training refresh results")
        else:
            names = {"through_2014": "Through 2014", "2015_only": "2015 only"}
            frame = window.assign(Window=window.training_window.map(names)).dropna(subset=["Window"])
            show(bars(frame, "Window", "test_auc", ACCENT, fmt=".4f", domain=[0, .84]),
                 "Refreshing training recovers some test AUC", "Test AUC by training window.", height=85)
        shifts = report("drift_feature_shift.csv", "feature", "psi")
        if shifts is None:
            unavailable(cmd, "Input-shift diagnostics")
        else:
            frame = shifts.nlargest(6, "psi").assign(
                Input=lambda data: data.feature.map(FEATURE_LABELS).fillna("Other input")
            )
            show(bars(frame, "Input", "psi", BASELINE, domain=[0, float(frame.psi.max()) * 1.4]),
                 "Interest rate shows the largest input shift", "Population stability index for the most shifted inputs.",
                 height=168)


def fairness():
    cmd = "python scripts/fairness_audit.py"
    sources = ["fairness_summary.json", "fairness_addr_state.csv", "fairness_zip_code.csv"]
    with evidence("fairness", "Does approval vary by geography?", sources, cmd,
                  "Group approval is divided by the highest group approval rate for the same proxy. "
                  "Declines were uncommon under the historical cutoff. Geography can surface signals "
                  "for review. The dataset lacks protected-class labels for a legal fairness assessment.") as hero:
        summary = report("fairness_summary.json")
        limit = field(summary, "screening_threshold")
        scopes = {"State": ("addr_state", "fairness_addr_state.csv"), "Masked ZIP": ("zip_code", "fairness_zip_code.csv")}
        scope = st.radio("Geographic proxy", list(scopes), horizontal=True)
        key, file = scopes[scope]
        minimum = field(summary, "proxies", key, "minimum_adverse_impact_ratio")
        count = field(summary, "proxies", key, "groups_analyzed")
        with hero:
            finding(
                formatted(minimum, ".3f"),
                f"Lowest approval ratio among {formatted(count, ',.0f')} groups in the geographic proxy screen.",
            )
        frame = report(file, "group", "adverse_impact_ratio", "approval_rate", "n")
        if frame is None:
            unavailable(cmd, "Group results")
            return
        lower = min(float(frame.adverse_impact_ratio.min()), limit if limit is not None else 1.0)
        approval_scale = alt.Scale(domain=[max(0., lower - .05), 1.025], nice=False)
        points = alt.Chart(frame).mark_circle(size=45, opacity=.75).encode(
            x=alt.X("adverse_impact_ratio:Q", title="Relative approval rate",
                    scale=approval_scale, axis=alt.Axis(format=".2f")),
            y=alt.Y("n:Q", title="Loans in group", scale=alt.Scale(type="log")),
            color=alt.condition(alt.datum.adverse_impact_ratio < limit, alt.value(DECLINE), alt.value(ACCENT))
            if limit is not None else alt.value(ACCENT),
            tooltip=[alt.Tooltip("group:N", title="Group"), alt.Tooltip("n:Q", title="Loans"),
                     alt.Tooltip("approval_rate:Q", title="Approval rate", format=".1%"),
                     alt.Tooltip("adverse_impact_ratio:Q", title="Approval ratio", format=".3f")],
        )
        if limit is not None:
            line = alt.Chart(pd.DataFrame({"reference": [limit]})).mark_rule(
                color=DECLINE, strokeDash=[5, 3], strokeWidth=2,
            ).encode(x=alt.X("reference:Q", scale=approval_scale))
            points += line
        show(points, f"{scope} approval ratios by group size",
             "Approval ratio versus group sample size. Each dot is a state or masked ZIP group.")
        if limit is not None:
            st.caption(f"The dashed line marks the {limit:.2f} screening cutoff. The horizontal axis is zoomed.")


def render():
    page_intro("The evidence behind the score",
               "How the model ranks risk, how its estimates hold up over time, and where the evidence ends.")
    links = "".join(f'<a href="#study-{key}" target="_self">{label}</a>' for key, label in TOPICS.items())
    st.markdown(f'<nav class="study-index" aria-label="Audit findings">{links}</nav>', unsafe_allow_html=True)
    for card in (baselines, calibration, economics, vintage, leakage, drift, fairness):
        card()
