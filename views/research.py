import pandas as pd
import streamlit as st

from src import charts, findings, ui
from src.recommend import METHODS

st.title("Research Lab")
data = ui.results()
if data is None:
    st.error("No benchmark results found. Run this command, then reload the page. It takes about 20 minutes.")
    st.code("python scripts/run_benchmark.py", language="bash")
    st.stop()

st.markdown("**Question:** can graph-based recommendations widen discovery without giving up relevance?")
for line in findings.headline(data):
    st.markdown(f"- {line}")

results, sample, tuning, slots, people, notes = st.tabs(["Results", "Data and split", "Calibration", "Editorial slots", "Example users", "Definitions and limits"])
METRICS = {"ndcg": "NDCG@10", "recall": "Recall@10", "hit_rate": "Hit rate@10"}
SPREAD = {"diversity": "Diversity", "novelty": "Novelty (bits)", "genre_gap": "Genre gap"}

with results:
    left, right = st.columns(2)
    stage = left.segmented_control("Period", ["test", "validation"], default="test", required=True, format_func=str.capitalize,
                                   help="Settings were chosen on validation, so its scores are optimistic. Test was scored with settings frozen.")
    group = right.segmented_control("People", ["all", "returning", "new"], default="all", required=True, format_func=str.capitalize,
                                    help="Returning people had likes before the period began. New people first appear in it.")
    block = data["stages"][stage]["cohorts"][group]
    st.markdown(f"**{block['people']:,} people, {block['targets']:,} later likes.** Dots are means and lines are 95% intervals.")
    st.markdown("**Graph hybrid against EASE**")
    st.plotly_chart(charts.lead(data["stages"][stage]["cohorts"]), key="lead", config={"displayModeBar": False})
    st.markdown("**All six methods**")
    st.plotly_chart(charts.intervals(block["methods"], METRICS), key="relevance", config={"displayModeBar": False})
    st.plotly_chart(charts.intervals(block["methods"], SPREAD), key="discovery", config={"displayModeBar": False})
    a, b = st.columns(2)
    with a:
        st.markdown("**Relevance against coverage**")
        st.plotly_chart(charts.tradeoff(block["methods"]), key="tradeoff", config={"displayModeBar": False})
    with b:
        st.markdown("**How well-liked the recommended films are**")
        st.plotly_chart(charts.exposure(block["methods"]), key="exposure", config={"displayModeBar": False})
    st.markdown("**All metrics**")
    table = pd.DataFrame({
        METHODS[m]: {n: f"{v[k]['mean']:.3f} ({v[k]['low']:.3f} to {v[k]['high']:.3f})" for k, n in (METRICS | SPREAD | {"tail_share": "Tail share"}).items()}
        | {"Coverage": f"{v['coverage']:.2%}"} for m, v in block["methods"].items()}).T
    st.dataframe(table)
    st.markdown("**Graph hybrid minus each baseline, same people**")
    st.dataframe(findings.differences(block, "graph"), hide_index=True)
    margin = data["settings"]["evaluation"]["relevance_margin"]
    st.caption(f"Maintained: the interval includes zero and rules out losing more than {margin:.0%} of the baseline's NDCG@10. "
               "Inconclusive: it does not rule that out. The rule was set before anything was scored.")
    st.markdown("**Calibrated version minus the plain hybrid and EASE**")
    st.dataframe(findings.differences(block, "calibrated"), hide_index=True)
    st.markdown("**Does the graph itself help?** (exploratory)")
    st.dataframe(findings.ablation(data["stages"][stage]["ablation"][group]), hide_index=True)
    st.caption(findings.ablation_note(data))

with sample:
    periods = data["periods"]
    st.dataframe({
        "Period": ["Train", "Validation", "Test"],
        "From": [periods["first_rating"], periods["train_ends"], periods["validation_ends"]],
        "Until": [periods["train_ends"], periods["validation_ends"], periods["last_rating"]],
        "Used for": ["Fitting models while tuning", "Choosing settings", "One final score, after refitting on train and validation"],
    }, hide_index=True)
    rows = []
    for stage_name, content in data["stages"].items():
        c, f = content["cases"], content["fitted_on"]
        rows.append({
            "Period": stage_name.capitalize(), "People active": c["users_in_window"], "Scored": c["eligible"],
            "Left out": c["users_in_window"] - c["eligible"], "Films in catalog": f["catalog"], "Films with tags": f["films_with_tags"],
            "Later likes scored": c["targets"], "Likes for films not in catalog": c["window_likes_outside_catalog"],
        })
    st.dataframe(rows, hide_index=True)
    st.markdown(findings.SAMPLE_NOTE)
    d = data["dataset"]
    st.caption(f"{d['name']}: {d['ratings']:,} ratings, {d['users']:,} users, {d['movies']:,} films. Checksum {d['checksum'][:12]}. "
               f"Descriptions encoded with {data['embedder']}. Run {data['run_date']} on {data['machine']}, seed {data['seed']}.")
    with st.expander("Settings used"):
        st.json(data["settings"])

with tuning:
    st.markdown("Calibration re-orders the hybrid's best candidates so a list's genres match the person's likes. "
                "More strength means a closer match and less weight on the score. Each strength was tried on validation.")
    chosen = data["settings"]["calibration"]["strength"]
    st.plotly_chart(charts.calibration(data["calibration_curve"], chosen), key="calibration", config={"displayModeBar": False})
    st.caption(f"The filled dot is the setting in use, {chosen}: the strongest one that lost no more than 2% of validation NDCG@10.")

with slots:
    policy = data["stages"]["test"]["policy"]
    st.markdown("What happens offline if one, two or three of the ten graph hybrid slots go to an editorial list? "
                f"The picks take positions {', '.join(map(str, policy['slots']))}. "
                f"Based on a random {policy['people']:,} people from the test period.")
    st.plotly_chart(charts.policy(policy["summary"]), key="policy", config={"displayModeBar": False})
    st.dataframe(findings.policy_table(policy), hide_index=True)
    st.markdown(findings.policy_note(policy))
    with st.expander("The simulated editorial list"):
        st.markdown("Chosen by rule from data before the test period: well-rated films outside the most-liked 20%.")
        st.markdown(", ".join(policy["editorial"]))

with people:
    st.markdown("Chosen by rule, not by hand: the people one tenth, half and nine tenths of the way up the graph hybrid NDCG@10 scores.")
    for example in data["stages"]["test"]["examples"]:
        st.subheader(f"{example['label']} score")
        extra = example["seed_count"] - len(example["seeds"])
        st.markdown(f"A {example['cohort']} user. **Liked first:** {', '.join(example['seeds'])}{f' and {extra} more' if extra > 0 else ''}. "
                    f"**Liked later:** {example['targets']} films.")
        st.dataframe({f"{METHODS[m]} ({example['ndcg'][m]:.2f})": [("✓ " if f["liked_later"] else "") + f["title"] for f in films]
                      for m, films in example["lists"].items()}, hide_index=True)
    st.caption("✓ marks a film the person liked later. An unmarked film may never have been seen or rated.")

with notes:
    st.markdown(findings.DEFINITIONS)
    st.markdown(findings.LIMITS)
