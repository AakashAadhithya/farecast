"""Charts for the app: the pipeline DAG (Graphviz DOT) and Altair bar charts.

Colours are the colour-blind-safe Okabe-Ito palette, as in the Grafana dashboard.
"""

from __future__ import annotations

import altair as alt
import pandas as pd

BLUE, ORANGE, GREEN, VERMILLION, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#D9D9D9"
STATUS_STYLE = {  # fill colour, font colour, label
    "success": (GREEN, "white", "ok"),
    "failed": (VERMILLION, "white", "FAILED"),
    "running": (ORANGE, "black", "running"),
    "never_run": (GREY, "black", "not run yet"),
}


def _quote(text: str) -> str:
    return str(text).replace("\\", "\\\\").replace('"', '\\"')


def dag_dot(dag: dict) -> str:
    """DOT source for the DVC pipeline: one box per stage, coloured by its last status and
    labelled with its duration and throughput."""
    lines = [
        "digraph pipeline {",
        "  rankdir=LR; bgcolor=transparent; nodesep=0.35; ranksep=0.45;",
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, margin="0.18,0.08"];',
        '  edge [color="#666666", arrowsize=0.7];',
    ]
    for node in dag.get("nodes", []):
        status = node.get("status", "never_run")
        fill, font, word = STATUS_STYLE.get(status, STATUS_STYLE["never_run"])
        parts = [node["id"].replace("_", " ")]
        if status == "never_run":
            parts.append(word)
        else:
            if node.get("duration_s") is not None:
                parts.append(f"{node['duration_s']:.1f} s ({word})")
            if node.get("throughput_rows_per_s"):
                parts.append(f"{node['throughput_rows_per_s']:,.0f} rows/s")
        tooltip = node.get("error") or f"{node['id']}: {status}"
        label = "\\n".join(_quote(p) for p in parts)
        lines.append(
            f'  "{_quote(node["id"])}" [label="{label}", fillcolor="{fill}", '
            f'fontcolor="{font}", tooltip="{_quote(tooltip)}"];'
        )
    for edge in dag.get("edges", []):
        lines.append(f'  "{_quote(edge["from"])}" -> "{_quote(edge["to"])}";')
    lines.append("}")
    return "\n".join(lines)


def factors_chart(factors: list[dict]) -> alt.Chart:
    """'Why this price': horizontal bars, blue raises the fare, orange lowers it."""
    df = pd.DataFrame(factors)
    df["direction"] = df["impact"].map(lambda v: "raises the fare" if v >= 0 else "lowers the fare")
    return (
        alt.Chart(df)
        .mark_bar()
        .encode(
            y=alt.Y("factor:N", sort="-x", title=None),
            x=alt.X("impact:Q", title="Effect on the fare (US$, linear scale)"),
            color=alt.Color(
                "direction:N",
                scale=alt.Scale(
                    domain=["raises the fare", "lowers the fare"], range=[BLUE, ORANGE]
                ),
                legend=alt.Legend(title=None, orient="bottom"),
            ),
            tooltip=[alt.Tooltip("factor:N"), alt.Tooltip("impact:Q", format="+.2f")],
        )
        .properties(height=36 * len(df) + 40)
    )


def psi_chart(feature_psi: dict[str, float], limit: float) -> alt.Chart:
    """PSI per monitored feature with the drift threshold as a dashed line."""
    df = pd.DataFrame({"feature": list(feature_psi), "psi": list(feature_psi.values())})
    df["state"] = df["psi"].map(lambda v: "above the limit" if v > limit else "within the limit")
    bars = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            y=alt.Y("feature:N", sort="-x", title=None),
            x=alt.X(
                "psi:Q",
                title="Population Stability Index (dimensionless, linear scale)",
                scale=alt.Scale(domainMin=0, domainMax=max(limit * 1.5, df["psi"].max() * 1.1)),
            ),
            color=alt.Color(
                "state:N",
                scale=alt.Scale(
                    domain=["within the limit", "above the limit"], range=[BLUE, VERMILLION]
                ),
                legend=alt.Legend(title=None, orient="bottom"),
            ),
            tooltip=[alt.Tooltip("feature:N"), alt.Tooltip("psi:Q", format=".4f")],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"limit": [limit]}))
        .mark_rule(color=ORANGE, strokeDash=[6, 4], size=2)
        .encode(x="limit:Q", tooltip=[alt.Tooltip("limit:Q", title="drift limit")])
    )
    return (bars + rule).properties(height=36 * len(df) + 40)
