"""Общие настройки диаграмм для учебных выгрузок модели и SHAP."""
import textwrap

import plotly.graph_objects as go

RED = "#BA4D51"
BLUE = "#527A9D"
GREY = "#909DA9"
INK = "#334454"


def figure(height=380, left=55):
    fig = go.Figure()
    fig.update_layout(
        template="plotly_white", height=height,
        margin=dict(l=left, r=35, t=55, b=65),
        font=dict(family="Arial, sans-serif", size=13, color=INK),
        legend=dict(orientation="h", x=0, y=1.16, font=dict(size=12)),
        hoverlabel=dict(namelength=-1),
        paper_bgcolor="white", plot_bgcolor="white",
    )
    fig.update_xaxes(automargin=True, title_standoff=18)
    fig.update_yaxes(automargin=True, title_standoff=18, ticklabelstandoff=12, rangemode="tozero")
    return fig


def empty(message="Нет данных в выбранном срезе"):
    fig = figure(210)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.add_annotation(text=message, x=.5, y=.5, xref="paper", yref="paper", showarrow=False)
    return fig


def wrapped(value, width=30):
    lines = textwrap.wrap(str(value), width=width, break_long_words=True) or ["—"]
    if len(lines) > 2:
        lines = [lines[0], lines[1].rstrip() + "…"]
    return "<br>".join(lines)


def horizontal(labels, series, axis_title, percent=False):
    if not len(labels):
        return empty()
    fig = figure(max(320, 65 * len(labels) + 115), left=240)
    positions = list(range(len(labels)))
    for name, values, color in series:
        fig.add_bar(
            x=list(values), y=positions, name=name, orientation="h", marker_color=color,
            customdata=list(labels),
            hovertemplate="%{customdata}<br>" + name + ": %{x:.3f}<extra></extra>",
        )
    fig.update_layout(barmode="group")
    fig.update_yaxes(tickvals=positions, ticktext=[wrapped(x) for x in labels], autorange="reversed")
    fig.update_xaxes(title=axis_title, tickformat=".0%" if percent else None, zeroline=True)
    return fig
