"""Shared Altair presentation for the evidence and scoring charts."""
import altair as alt
import streamlit as st

from .theme import HAIRLINE, INK, MUTED


def show(chart: alt.Chart | alt.LayerChart, title, description, *, height=240):
    st.markdown(f"**{title}**")
    chart = (
        chart.properties(
            description=description, height=height,
        )
        .configure(background="transparent", font="IBM Plex Sans")
        .configure_view(stroke=None)
        .configure_axis(labelColor=MUTED, titleColor=INK, labelFontSize=12, domain=False,
                        tickColor=HAIRLINE, gridColor=HAIRLINE, labelLimit=240)
        .configure_axisX(grid=False)
        .configure_axisY(grid=True)
    )
    st.altair_chart(chart, width="stretch", theme=None)
