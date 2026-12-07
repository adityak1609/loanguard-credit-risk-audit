"""Interactive historical-policy scoring with the shipped model."""
from math import isfinite

import altair as alt
import pandas as pd
import streamlit as st
from pydantic import ValidationError

from loanguard.schemas import EXAMPLE, LoanApplication

from ..charts import show
from ..components import formatted, metric_tile, money_millions, unavailable
from ..data import field, load_model, report, serving_config
from ..labels import FEATURE_LABELS, category_label, driver_label
from ..theme import APPROVE, DECLINE, REVIEW

DEFAULT = "Prime"
PRESETS = {
    "Prime": {**EXAMPLE, "fico_range_low": 760, "annual_inc": 85000, "grade": "A", "int_rate": 7,
              "dti": 11, "revol_util": 25},
    "Borderline": {**EXAMPLE, "loan_amnt": 17500, "annual_inc": 40000, "int_rate": 13,
                   "dti": 30, "fico_range_low": 660, "inq_last_6mths": 4, "term_months": 60},
    "Subprime": {**EXAMPLE, "loan_amnt": 25000, "grade": "E", "int_rate": 18,
                 "sub_grade_n": 4, "dti": 36, "fico_range_low": 665, "revol_util": 78,
                 "inq_last_6mths": 3, "term_months": 60, "purpose": "small_business",
                 "emp_length": 0, "revol_bal": 1000, "verification_status": "Not Verified"},
}
REVIEW_FRACTION = .6
FIELDS = LoanApplication.model_json_schema()["properties"]
SLIDERS = {
    "loan_amnt": (500., "$%0.0f", "Principal requested before interest."),
    "annual_inc": (1000., "$%0.0f", "Reported gross income per year."),
    "int_rate": (.1, "%0.1f%%", "Annual interest rate quoted for this loan."),
    "dti": (.5, "%0.1f%%", "Existing monthly debt divided by gross monthly income."),
    "fico_range_low": (1, "%d", "Lower bound of the credit score range."),
    "revol_util": (1., "%0.0f%%", "Share of revolving credit already used."),
}
SLIDER_WINDOWS = {
    "loan_amnt": (500, 50_000), "annual_inc": (1_000, 300_000),
    "int_rate": (0, 40), "dti": (0, 80), "revol_util": (0, 150),
}
GROUPS = {
    "Pricing and purpose": ("int_rate", "grade", "sub_grade_n", "purpose"),
    "Borrower": ("annual_inc", "dti", "emp_length", "home_ownership", "verification_status"),
    "Credit file": ("fico_range_low", "revol_util"),
}
MORE = {
    "revol_bal": "Total balance across revolving accounts.",
    "credit_history_years": "Years since the oldest recorded credit account.",
    "open_acc": "Credit accounts currently open.",
    "total_acc": "All credit accounts recorded, including closed accounts.",
    "mort_acc": "Number of reported mortgage accounts.",
    "pub_rec": "Public derogatory records in the credit file.",
    "delinq_2yrs": "Delinquencies recorded in the past two years.",
    "inq_last_6mths": "Credit inquiries recorded in the past six months.",
}
ENUM_HELP = {
    "term_months": "Scheduled repayment period.",
    "grade": "LendingClub's assigned letter grade.",
    "sub_grade_n": "Position within the letter grade, from 1 to 5.",
    "purpose": "Reported reason for borrowing.",
    "home_ownership": "Reported housing status.",
    "verification_status": "How income was checked.",
    "emp_length": "Years of employment, capped at ten.",
}
SENSITIVITY = {
    "fico_range_low": 40, "dti": 10, "loan_amnt": 5000, "revol_util": 20,
}


def verdict(probability, threshold):
    if probability >= threshold:
        return "Decline", DECLINE, "At or above the historical cost cutoff."
    if probability >= threshold * REVIEW_FRACTION:
        return "Manual review", REVIEW, "Inside the illustrative review band."
    return "Approve", APPROVE, "Below the illustrative review band."


def application_from_query(params):
    supplied = {name: params[name] for name in EXAMPLE if name in params}
    if "term_months" in supplied and supplied["term_months"] in ("36", "60"):
        supplied["term_months"] = int(supplied["term_months"])
    try:
        return LoanApplication.model_validate({**PRESETS[DEFAULT], **supplied}).model_dump()
    except ValidationError:
        return PRESETS[DEFAULT].copy()


def select_preset(name):
    st.session_state.score_profile = PRESETS[name].copy()
    for field_name, value in PRESETS[name].items():
        st.session_state[f"score_{field_name}"] = value


def slider_bounds(name, value):
    f = FIELDS[name]
    low, high = SLIDER_WINDOWS.get(name, (f["minimum"], f["maximum"]))
    return min(low, value), max(high, value)


def input_widget(name):
    f = FIELDS[name]
    key = f"score_{name}"
    label = FEATURE_LABELS[name]
    if name in SLIDERS:
        step, fmt, help_text = SLIDERS[name]
        cast = int if f["type"] == "integer" else float
        low, high = slider_bounds(name, st.session_state[key])
        return st.slider(label, cast(low), cast(high), step=step,
                         format=fmt, help=help_text, key=key)
    if name == "term_months" or name == "sub_grade_n":
        choices = f["enum"] if name == "term_months" else list(range(f["minimum"], f["maximum"] + 1))
        format_choice = (lambda months: f"{months} mo") if name == "term_months" else str
        return st.segmented_control(label, choices, help=ENUM_HELP[name], key=key,
                                    required=True, format_func=format_choice)
    if "enum" in f:
        return st.selectbox(label, f["enum"], format_func=category_label,
                            help=ENUM_HELP[name], key=key)
    cast = int if f["type"] == "integer" else float
    return st.number_input(label, cast(f["minimum"]), cast(f["maximum"]), step=cast(1),
                           help=MORE.get(name) or ENUM_HELP.get(name), key=key)


def preset_panel():
    current = {field: st.session_state[f"score_{field}"] for field in EXAMPLE}
    with st.container(key="score_presets"):
        st.markdown("**Sample applications**")
        for column, (name, preset) in zip(st.columns(3, gap="small"), PRESETS.items()):
            column.button(name, key=f"preset_{name}", on_click=select_preset, args=(name,),
                          type="primary" if current == preset else "secondary", width="stretch")


def input_panel():
    st.subheader("Application inputs")
    result = {}
    with st.container(key="primary_inputs"):
        for column, name in zip(st.columns([1.35, 1], gap="small"), ("loan_amnt", "term_months")):
            with column:
                result[name] = input_widget(name)
    for group, names in GROUPS.items():
        with st.expander(group):
            for name in names:
                result[name] = input_widget(name)
    with st.expander("More details"):
        for name in MORE:
            result[name] = input_widget(name)
        typical_hints(result)
    return result


def sync_scenario(inputs):
    params = {name: str(value) for name, value in inputs.items() if value != PRESETS[DEFAULT][name]}
    current = st.query_params.to_dict()
    target = {key: value for key, value in current.items() if key not in EXAMPLE}
    target.update(params)
    if current != target:
        st.query_params.from_dict(target)


def risk_ruler(probability, base_rate, threshold, interval):
    review_start = threshold * REVIEW_FRACTION
    base = formatted(base_rate, ".1%")
    base_marker = "" if base == "Not available" else (
        f'<span class="ruler-pin ruler-base" style="--at:{base_rate:.4%}"></span>'
    )
    band_marker, band_label = "", "Not available"
    if isinstance(interval, list) and len(interval) == 2 and all(isinstance(x, (int, float)) for x in interval):
        lo, hi = interval
        if 0 <= lo <= hi <= 1:
            band_marker = f'<span class="ruler-band" style="--start:{lo:.4%};--end:{hi:.4%}"></span>'
            band_label = f"{lo:.0%}–{hi:.0%}"
    labels = [
        ("probability", "This score", f"{probability:.1%}"),
        ("base", "Historical rate", base),
        ("cutoff", "Cost cutoff", f"{threshold:.0%}"),
        ("band", "Near-optimal cost band", band_label),
    ]
    key = "".join(
        f'<div><dt><span class="ruler-swatch {kind}"></span>{label}</dt><dd>{value}</dd></div>'
        for kind, label, value in labels
    )
    st.markdown(
        '<section class="risk-ruler" aria-label="Risk ruler"><h3>Risk ruler</h3>'
        '<div class="ruler-plot" aria-hidden="true">'
        f'<span class="ruler-track" style="--review:{review_start:.4%};--cutoff:{threshold:.4%}"></span>'
        f'{band_marker}{base_marker}'
        f'<span class="ruler-pin ruler-cutoff" style="--at:{threshold:.4%}"></span>'
        f'<span class="ruler-pin ruler-probability" style="--at:{probability:.4%}"></span>'
        '<div class="ruler-ticks"><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></div>'
        f'</div><dl class="ruler-key">{key}</dl>'
        f'<p class="ruler-note">Illustrative review starts at {review_start:.1%}. The historical policy uses one cutoff.</p>'
        '</section>',
        unsafe_allow_html=True,
    )


def driver_chart(prediction, inputs):
    drivers = prediction["drivers"][:7]
    if not drivers:
        st.info("Driver explanations are unavailable.")
        return
    frame = pd.DataFrame([
        {"Feature": driver_label(driver, inputs), "Log-odds": driver["contribution"],
         "Effect": "Raises risk" if driver["contribution"] > 0 else "Lowers risk"}
        for driver in drivers
    ])
    chart = alt.Chart(frame).mark_bar(size=13).encode(
        x=alt.X("Log-odds:Q", title=None),
        y=alt.Y("Feature:N", sort=list(frame["Feature"]), title=None, axis=alt.Axis(labelLimit=180)),
        color=alt.Color("Effect:N", scale=alt.Scale(
            domain=["Raises risk", "Lowers risk"], range=[DECLINE, APPROVE]), legend=None),
        tooltip=["Feature:N", "Effect:N", alt.Tooltip("Log-odds:Q", format="+.3f")],
    )
    show(chart, "Which inputs moved this score?", "Diverging bars show increases and decreases in risk.",
         height=205)
    st.caption("Red raises risk. Green lowers risk. Bar lengths show log-odds before calibration.")
    spec = load_model().spec
    st.caption(f"{len(spec.columns) - len(drivers)} other features contributed to the model.")


def sensitivity(model, inputs, probability):
    rows = []
    for name, magnitude in SENSITIVITY.items():
        f = FIELDS[name]
        for sign in (-1, 1):
            low, high = slider_bounds(name, inputs[name])
            value = min(min(high, f["maximum"]), max(max(low, f["minimum"]), inputs[name] + sign * magnitude))
            if value != inputs[name]:
                number = SLIDERS[name][1] % value
                label = f"{FEATURE_LABELS[name]} {number}"
                rows.append((label, {**inputs, name: value}))
    term = 60 if inputs["term_months"] == 36 else 36
    rows.append((f"Loan term {term} months", {**inputs, "term_months": term}))
    outcomes = model.score([LoanApplication.model_validate(row) for _, row in rows], explain=False)
    st.markdown("\n".join(
        f"- **{label}** · {result['probability']:.1%} ({(result['probability'] - probability) * 100:+.1f} pp)"
        for (label, _), result in zip(rows, outcomes)
    ))


def typical_hints(inputs):
    ranges = report("ui_input_ranges.json")
    if not isinstance(ranges, dict):
        st.caption("Typical input ranges are unavailable. Generate them with `python scripts/export_ui_stats.py`.")
        return
    grade_ranges = field(ranges, "interest_ranges_by_grade", inputs["grade"])
    if isinstance(grade_ranges, list) and len(grade_ranges) == 2 and not (
        grade_ranges[0] <= inputs["int_rate"] <= grade_ranges[1]
    ):
        st.warning(f"Interest is outside the typical range for grade {inputs['grade']} "
                   f"({grade_ranges[0]:.1f}%–{grade_ranges[1]:.1f}%).")
    ranges_by_input = field(ranges, "numeric_input_ranges") or {}
    unusual = []
    for name, value in inputs.items():
        interval = ranges_by_input.get(name)
        if isinstance(value, (int, float)) and isinstance(interval, list) and len(interval) == 2:
            if not interval[0] <= value <= interval[1]:
                unusual.append(FEATURE_LABELS[name])
    if unusual:
        st.caption("Outside the typical historical range · " + ", ".join(unusual))


def render_verdict(result, inputs, config):
    probability = result["probability"]
    threshold = config["threshold"]
    name, color, reason = verdict(probability, threshold)
    previous = st.session_state.get("score_previous")
    current = (inputs, probability)
    if previous != current:
        st.session_state.score_delta = None if previous is None else probability - previous[1]
        st.session_state.score_previous = current
    delta = st.session_state.get("score_delta")
    delta_label = "" if delta is None else (
        f'<span class="score-delta">{delta * 100:+.1f} pp vs previous</span>'
    )
    st.markdown(
        '<div class="score-headline"><h2>Estimated default risk</h2>'
        f'<span class="decision-label" style="color:{color}">{name}</span></div>'
        f'<div class="score-estimate"><div class="evidence-number probability">{probability:.1%}</div>'
        f'{delta_label}</div>'
        f'<p class="score-context">About {round(probability * 100)} in 100 similar resolved loans would default.</p>'
        f'<p class="score-reason">{reason}</p>',
        unsafe_allow_html=True,
    )
    risk_ruler(probability, field(config, "metrics", "base_rate"), threshold,
               field(report("decision.json"), "val", "flat_region"))


def render_stakes(result, inputs):
    payment = result["policy"]["monthly_payment"]
    lgd = field(report("data_summary.json"), "empirical_lgd")
    stakes = {
        "Monthly payment": f"${payment:,.2f}",
        "Scheduled interest": f"${max(0, payment * inputs['term_months'] - inputs['loan_amnt']):,.0f}",
        "Loss if it defaults": f"${lgd * inputs['loan_amnt']:,.0f}" if lgd is not None else "Not available",
    }
    st.subheader("Loan economics")
    rows = "".join(f"<div><dt>{label}</dt><dd>{value}</dd></div>" for label, value in stakes.items())
    st.markdown(f'<dl class="loan-economics">{rows}</dl>', unsafe_allow_html=True)
    assumption = formatted(lgd, ".1%")
    st.caption("The historical loss assumption is unavailable." if lgd is None
               else f"The loss estimate assumes that {assumption} of principal is lost on default.")


def render_sensitivity(model, inputs, probability):
    sensitivity_panel = st.expander("What would move this score?", on_change="rerun",
                                    key="score_sensitivity")
    with sensitivity_panel:
        st.caption("Model sensitivity, for illustration only. Each row changes one input. "
                   "Pricing inputs stay fixed.")
        if sensitivity_panel.open:
            sensitivity(model, inputs, probability)


@st.fragment
def score_tool():
    if "score_profile" not in st.session_state:
        st.session_state.score_profile = application_from_query(st.query_params)
    for name in EXAMPLE:
        st.session_state.setdefault(f"score_{name}", st.session_state.score_profile[name])
    preset_panel()
    with st.container(key="score_tool"):
        verdict_column, edit_column = st.columns([1.15, 1], gap="medium")
        with edit_column, st.container(border=True, key="score_editor"):
            inputs = input_panel()
        with verdict_column, st.container(border=True, key="score_verdict"):
            try:
                application = LoanApplication.model_validate(inputs)
            except ValidationError:
                st.warning("Check the credit file. Open accounts and mortgage accounts must each "
                           "fit within the total account count.")
                return
            st.session_state.score_profile = inputs
            sync_scenario(inputs)
            config = serving_config()
            threshold = config.get("threshold")
            if not isinstance(threshold, (float, int)) or not isfinite(threshold) or not 0 < threshold <= 1:
                unavailable("python scripts/build_serving_bundle.py", "The decision cutoff")
                return
            try:
                model = load_model()
                result = model.score([application])[0]
            except (OSError, ValueError, KeyError, ImportError):
                unavailable("python scripts/build_serving_bundle.py", "The scoring bundle")
                return
            render_verdict(result, inputs, config)
    with st.container(key="score_details"):
        drivers, stakes = st.columns([1.65, 1], gap="medium")
        with drivers, st.container(border=True, key="score_drivers"):
            driver_chart(result, inputs)
            render_sensitivity(model, inputs, result["probability"])
        with stakes, st.container(border=True, key="score_economics"):
            render_stakes(result, inputs)


def render():
    config = serving_config()
    leakage = report("leakage_demo.json")
    decision = report("decision.json")
    horizon = report("horizon_validation.json")
    honest = field(config, "metrics", "auc")
    leaky = field(leakage, "leaky_auc")
    tiles = [
        (formatted(honest, ".3f"), "Honest AUC",
         f"With post-loan inputs, AUC rises to {leaky:.4f}." if leaky is not None else "Leakage comparison unavailable.",
         "processed/serving_config.json", "Model metrics"),
        (formatted(field(config, "metrics", "ece"), ".3f"), "Calibration error",
         "Gap between predicted and observed rates.", "processed/serving_config.json", "Model metrics"),
        (money_millions(field(decision, "test", "savings_vs_approve_all")), "Estimated loss avoided",
         "Compared with approving all test loans.", "reports/decision.json", "Cost analysis"),
        (formatted(field(horizon, "auc_drop"), ".3f"), "Fixed-window drift",
         "AUC drop with equal observation windows.", "reports/horizon_validation.json", "Time validation"),
    ]
    with st.container(key="score_intro"):
        st.title("Explore a loan score")
        st.write("Score a synthetic loan and explore the audit behind the estimate.")
    with st.container(key="score_kpis"):
        for column, tile in zip(st.columns(4, gap="small"), tiles):
            with column:
                metric_tile(*tile)
    score_tool()
    st.button("Read the seven audit findings", on_click=lambda: st.session_state.update(section="Audit"),
              icon=":material/arrow_forward:")
