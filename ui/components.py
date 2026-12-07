"""Reusable presentation for evidence and missing data."""
import html
import math

import streamlit as st

from .theme import REPO


def formatted(value, spec):
    return format(value, spec) if isinstance(value, (int, float)) and math.isfinite(value) else "Not available"


def money_millions(value):
    return "Not available" if value is None else f"${value / 1e6:,.2f}M"


def source(path):
    st.markdown(f'<a class="source-link" href="{REPO}/blob/main/{path}">{path}</a>',
                unsafe_allow_html=True)


def unavailable(command, item="This evidence"):
    st.info(f"{item} is unavailable. Run `{command}` to regenerate it.")


def metric_tile(value, label, takeaway, path):
    with st.container(border=True, key=f"kpi_{label.lower().replace(' ', '_')}"):
        st.markdown(f'<p class="evidence-number">{html.escape(value)}</p>', unsafe_allow_html=True)
        st.markdown(f"**{label}**")
        st.caption(takeaway)
        source(path)
