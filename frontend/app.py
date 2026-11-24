"""FareCast web app entry point:  streamlit run app.py

Three pages (st.navigation): estimate a trip, the pipeline console and the user manual.
"""

import streamlit as st

st.set_page_config(page_title="FareCast", page_icon=":material/local_taxi:", layout="wide")

pages = [
    st.Page(
        "views/estimate.py", title="Estimate a trip", icon=":material/local_taxi:", default=True
    ),
    st.Page("views/console.py", title="Pipeline console", icon=":material/monitoring:"),
    st.Page("views/manual.py", title="How to use", icon=":material/help:"),
]
st.navigation(pages).run()
