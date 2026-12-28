from collections import Counter

import pandas as pd
import streamlit as st

from src import recommend, ui
from src.recommend import METHODS

st.title("Four methods, same films")
liked, disliked = ui.picks()
model, names = ui.model(), ui.titles()
lists = {m: ui.recommendations(m, liked, disliked) for m in METHODS}
seeds = model.features.rows(liked)
votes = Counter(int(r) for result in lists.values() for r in result.rows)

unique = sum(1 for n in votes.values() if n == 1)
st.markdown(f"The four lists hold **{len(votes)} different films**. {unique} appear in only one list.")
grid = [*st.columns(2), *st.columns(2)]
for column, (method, result) in zip(grid, lists.items(), strict=True):
    with column:
        st.subheader(METHODS[method])
        if result.fallback:
            st.info(result.fallback)
        st.dataframe({
            "Film": [f"{place}. {names[int(model.ids[r])]}" for place, r in enumerate(result.rows, start=1)],
            "Score": result.scores,
            "Lists": [votes[int(r)] for r in result.rows],
        }, hide_index=True, height=390, column_config={
            "Film": st.column_config.TextColumn(width=235),
            "Score": st.column_config.NumberColumn(format="%.2f", help=ui.SCORE_HELP[method], width=60),
            "Lists": st.column_config.NumberColumn(help="How many of the four lists include this film", width=45),
        })
st.caption("Scores use a different scale in each method, so compare order, not size.")

st.subheader("How the lists differ")
stats = pd.DataFrame({METHODS[m]: ui.list_stats(model, r.rows) for m, r in lists.items()}).T
stats["Shared with Popularity"] = [len(set(r.rows) & set(lists["popularity"].rows)) for r in lists.values()]
st.dataframe(stats, column_config={
    "Novelty (bits)": st.column_config.NumberColumn(format="%.2f", help="Higher means fewer people have liked these films"),
    "Diversity": st.column_config.NumberColumn(format="%.2f", help="Average difference between descriptions in the list"),
    "From the most-liked 5%": st.column_config.NumberColumn(format="percent"),
    "Shared with Popularity": st.column_config.NumberColumn(format="%d of 10"),
})
st.caption("These describe one set of picks. Research Lab has results across many people.")

st.subheader("Why each film is there")
method = st.selectbox("Method", list(METHODS), index=3, format_func=METHODS.get, key="reasons")
st.dataframe({"Film": [names[int(model.ids[r])] for r in lists[method].rows],
              "Reason": [recommend.explain(model, method, int(r), seeds) for r in lists[method].rows]}, hide_index=True)
