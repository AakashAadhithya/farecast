"""How to use: the user manual (docs/user_manual.md)."""

import streamlit as st

from farecast_ui import config

try:
    st.markdown(config.MANUAL_PATH.read_text(encoding="utf-8"))
except OSError:
    st.title("How to use FareCast")
    st.info("The user manual is not available in this deployment.")
