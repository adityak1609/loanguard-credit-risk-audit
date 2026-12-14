"""Shared Altair presentation for the evidence and scoring charts."""
from html import escape

import altair as alt
import streamlit as st

from .theme import HAIRLINE, INK, MUTED


def show(chart: alt.Chart | alt.LayerChart, title, description, *, height=240):
    st.markdown(f'<p class="chart-title">{escape(title)}</p>', unsafe_allow_html=True)
    chart = (
        chart.properties(
            description=description, height=height,
        )
        .configure(background="transparent", font="Bricolage Grotesque, Arial, sans-serif")
        .configure_view(stroke=None)
        .configure_axis(labelColor=MUTED, titleColor=INK, labelFontSize=11,
                        labelPadding=6, titleFontWeight=500, titlePadding=12,
                        domain=False, ticks=False, labelLimit=240,
                        gridColor=HAIRLINE, gridDash=[2, 4])
        .configure_axisQuantitative(grid=True, tickCount=5)
        .configure_axisDiscrete(grid=False)
        .configure_line(strokeWidth=2.6, strokeJoin="round", strokeCap="round")
        .configure_point(size=55, filled=True)
    )
    st.altair_chart(chart, width="stretch", theme=None)
