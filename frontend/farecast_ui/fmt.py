"""Number formatting for the pages.

Streamlit renders captions, alerts and markdown as Markdown with LaTeX, where ``$...$`` is a
formula; dollar amounts shown there must escape the sign (``\\$``). Metric values are plain
text and use the bare sign.
"""

from __future__ import annotations


def usd(value: float | None) -> str:
    """Dollar amount for plain-text places such as st.metric values."""
    return "–" if value is None else f"${value:,.2f}"


def usd_md(value: float | None) -> str:
    """Dollar amount for Markdown places (captions, alerts, markdown)."""
    return "–" if value is None else f"\\${value:,.2f}"
