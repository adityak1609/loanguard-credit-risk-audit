"""Reusable presentation for evidence and missing data."""
import html
import math

import streamlit as st

from .theme import REPO


def symbol(name):
    return f'<span class="lg-symbol" aria-hidden="true">{html.escape(name)}</span>'


def formatted(value, spec):
    return format(value, spec) if isinstance(value, (int, float)) and math.isfinite(value) else "Not available"


def money_millions(value):
    return "Not available" if value is None else f"${value / 1e6:,.2f}M"


def source(path, label):
    st.markdown(f'<a class="source-link" href="{REPO}/blob/main/{path}">{html.escape(label)}</a>',
                unsafe_allow_html=True)


def unavailable(command, item="This evidence"):
    st.info(f"{item} is unavailable. Run `{command}` to regenerate it.")


def page_intro(title, description):
    st.markdown(
        '<header class="page-hero page-hero-compact">'
        f'<h1>{html.escape(title)}</h1><p>{html.escape(description)}</p></header>',
        unsafe_allow_html=True,
    )


def score_intro(summary):
    count = (summary or {}).get("n_rows")
    years = [row["issue_year"] for row in (summary or {}).get("by_year", []) if row.get("issue_year")]
    facts = []
    if count:
        facts.append(f'{symbol("database")}{count / 1e6:.2f}M resolved loans')
    if years:
        facts.append(f'{symbol("calendar_month")}{min(years)}–{max(years)}')
    facts.append(f'{symbol("account_tree")}LightGBM')
    chips = "".join(f"<li>{fact}</li>" for fact in facts)
    st.markdown(
        '<header class="page-hero score-hero"><div class="hero-copy">'
        '<div class="hero-kicker"><span aria-hidden="true"></span>LendingClub research</div>'
        '<h1>Credit risk <em>observatory.</em></h1>'
        '<p>Score a synthetic loan and explore the evidence behind its default risk.</p>'
        f'<ul class="hero-facts">{chips}</ul></div></header>',
        unsafe_allow_html=True,
    )


def spark_bars(frame, column, description):
    if frame is None:
        return ""
    values = [float(value) for value in frame[column] if math.isfinite(value)]
    if len(values) < 2:
        return ""
    # Sample across the full series so both endpoints survive in a small plot.
    if len(values) > 22:
        values = [values[round(i * (len(values) - 1) / 21)] for i in range(22)]
    low, high = min(values), max(values)
    heights = [4 + 20 * (v - low) / (high - low) if high > low else 14 for v in values]
    bars = "".join(f'<i style="height:{h:.1f}px"></i>' for h in heights)
    return f'<span class="spark-bars" role="img" aria-label="{description}" title="{description}">{bars}</span>'


def metric_panel(tiles):
    cells = []
    for icon, value, label, takeaway, path, file_label, plot in tiles:
        cells.append(
            f'<div class="kpi-content"><dt><span class="metric-icon">{symbol(icon)}</span>'
            f'{html.escape(label)}<a class="metric-source" href="{REPO}/blob/main/{html.escape(path)}" '
            f'target="_blank" rel="noopener noreferrer" aria-label="Open source for {html.escape(label)}" '
            f'title="{html.escape(file_label)}">{symbol("north_east")}</a></dt>'
            f'<dd class="kpi-readout"><span class="evidence-number">{html.escape(value)}</span>{plot}</dd>'
            f'<dd class="kpi-takeaway">{html.escape(takeaway)}</dd></div>'
        )
    st.markdown('<section class="snapshot"><h2>Model snapshot</h2>'
                f'<dl class="metric-panel">{"".join(cells)}</dl></section>',
                unsafe_allow_html=True)
