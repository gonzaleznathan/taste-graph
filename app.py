"""Streamlit entry point: streamlit run app.py"""

import streamlit as st

from src import ui

st.set_page_config(page_title="TasteGraph", page_icon="🎬", layout="wide")
# The folder is not called pages/ because Streamlit would then run those files without this one.
page = st.navigation([
    st.Page("views/explore.py", title="Explore", icon=":material/search:", default=True),
    st.Page("views/network.py", title="Taste Network", icon=":material/hub:"),
    st.Page("views/comparison.py", title="Model Comparison", icon=":material/view_column:"),
    st.Page("views/research.py", title="Research Lab", icon=":material/science:"),
])
ui.sidebar(picker=page.title != "Research Lab")
with st.sidebar:
    st.caption(
        "Independent portfolio project by Nathan Gonzalez. Not affiliated with any streaming service. "
        "Ratings: MovieLens ml-latest-small (Harper and Konstan, 2015), from GroupLens, which does not endorse this project."
    )
page.run()
