"""Sentences and tables built from the saved benchmark, so the words always match the numbers."""

import pandas as pd

from src.recommend import METHODS

SAMPLE_NOTE = """
**Why two groups of people.** Half of MovieLens users did all their rating within about 80 minutes, so few appear on both sides
of a date. *Returning* people had likes before the period; their earlier likes are the input. *New* people first appear during it;
their first five likes are the input and only later likes are scored. No model sees anything from after the period begins,
apart from those inputs.
"""

DEFINITIONS = """
**Relevance**, higher is better, averaged over people

- **NDCG@10:** credit for each later-liked film in the ten, with more credit near the top. 1 is a perfect list.
- **Recall@10:** share of a person's later likes that appear in the ten. Many people have over ten, so 1 is often impossible.
- **Hit rate@10:** share of people with at least one later-liked film in the ten.

**Discovery**

- **Coverage:** share of the catalog recommended to at least one person. It depends on the number of people, so compare methods only within a group.
- **Novelty:** −log₂ of a film's share of all likes, after adding one like to every film. One more bit means half as popular.
- **Diversity:** mean of 1 − cosine similarity between descriptions in a list. The semantic method selects for similar descriptions,
  so it scores low here by design.
- **Tail share:** share of recommendations outside the most-liked 20% of films.

**Intervals** are 95% percentile bootstraps over people (10,000 resamples). They do not cover the choice of dataset, dates or settings.
"""

LIMITS = """
**Limits**

- One small, old dataset that GroupLens describes as a development set, not one for shared research results.
- Ratings are not viewing. There is no record of what was shown, played, finished or abandoned.
- People rate well-known films first, and MovieLens itself suggests what to rate. Both favor popularity and collaborative filtering.
- A film nobody rated is unknown, not disliked, so good suggestions of obscure films earn nothing.
- Only films rated before the period can be recommended. New releases are out of reach.
- The language model was trained on text written after some of these dates, which could slightly help the semantic and graph methods.
- This is not an online test. It cannot show that any method would change what people watch.
"""


def gap(block: dict, other: str, metric: str) -> dict:
    return next(d for d in block["differences"] if d["other"] == other and d["metric"] == metric)


def headline(data: dict) -> list[str]:
    """Answer the research question from the test period, all people."""
    block = data["stages"]["test"]["cohorts"]["all"]
    m, graph = block["methods"], block["methods"]["graph"]
    said = {"better": "higher, and the interval excludes zero", "worse": "lower, and the interval excludes zero",
            "maintained": "close enough to call relevance maintained", "inconclusive": "too uncertain to call relevance maintained"}
    lines = []
    for other in ("collaborative", "popularity", "semantic"):
        d = gap(block, other, "ndcg")
        lines.append(f"**Relevance against {METHODS[other]}:** NDCG@10 {graph['ndcg']['mean']:.3f} against {m[other]['ndcg']['mean']:.3f}. "
                     f"Difference {signed(d['mean'])} ({signed(d['low'])} to {signed(d['high'])}): {said[d['verdict']]}.")
    new = gap(block, "collaborative", "novelty")
    lines.append(f"**Discovery against Collaborative:** coverage {graph['coverage']:.1%} against {m['collaborative']['coverage']:.1%}, "
                 f"novelty {signed(new['mean'], 2)} bits ({signed(new['low'], 2)} to {signed(new['high'], 2)}). "
                 f"Still, {graph['exposure']['Top 1%'] + graph['exposure']['1 to 5%']:.0%} of its picks are among the most-liked 5% of films.")
    return lines


def signed(value: float, places: int = 3) -> str:
    return f"{value:+.{places}f}".replace("-", "−")


def differences(block: dict) -> pd.DataFrame:
    labels = {"ndcg": "NDCG@10", "recall": "Recall@10", "hit_rate": "Hit rate@10", "diversity": "Diversity",
              "novelty": "Novelty (bits)", "tail_share": "Tail share"}
    return pd.DataFrame([{
        "Against": METHODS[d["other"]], "Metric": labels[d["metric"]], "Difference": signed(d["mean"]),
        "95% interval": f"{signed(d['low'])} to {signed(d['high'])}", "Relevance": d.get("verdict", "").capitalize(),
    } for d in block["differences"]])


VARIANTS = {"graph": "Graph hybrid (tuned)", "spec_defaults": "Graph hybrid, starting settings", "ppr_only": "PageRank alone",
            "no_graph": "Best mix without the graph"}


def ablation(block: dict) -> pd.DataFrame:
    rows = []
    for name, m in block["methods"].items():
        d = None if name == "graph" else gap(block, name, "ndcg")
        rows.append({
            "Version": VARIANTS[name], "NDCG@10": f"{m['ndcg']['mean']:.3f}", "Coverage": f"{m['coverage']:.1%}",
            "Novelty (bits)": f"{m['novelty']['mean']:.2f}",
            "Tuned hybrid minus this, NDCG@10": f"{signed(d['mean'])} ({signed(d['low'])} to {signed(d['high'])})" if d else "",
        })
    return pd.DataFrame(rows)


def ablation_note(data: dict) -> str:
    weights, floor = data["settings"]["hybrid"]["weights"], 0.25
    text = "Weights chosen on validation: " + ", ".join(
        f"{n} {weights[k]:.0%}" for k, n in (("ppr", "PageRank"), ("collaborative", "collaborative"), ("semantic", "semantic"))) + "."
    if weights["ppr"] <= floor:
        text += " PageRank got the smallest weight the search allowed, so relevance alone gives no reason to include the graph."
    if data["without_graph_weights"]["collaborative"] == 1:
        text += " Without the graph, the best mix was Collaborative alone."
    return text


def policy_table(policy: dict) -> pd.DataFrame:
    rows = []
    for count, m in policy["summary"].items():
        d = next((d for d in policy["differences"] if d["method"] == count and d["metric"] == "ndcg"), None)
        rows.append({
            "Editorial slots": int(count), "NDCG@10": f"{m['ndcg']['mean']:.3f}",
            "Change": f"{signed(d['mean'])} ({signed(d['low'])} to {signed(d['high'])})" if d else "",
            "Diversity": f"{m['diversity']['mean']:.3f}", "Tail share": f"{m['tail_share']['mean']:.0%}", "Coverage": f"{m['coverage']:.1%}",
        })
    return pd.DataFrame(rows)


def policy_note(policy: dict) -> str:
    base, one = policy["summary"]["0"], policy["summary"]["1"]
    loss = 1 - one["ndcg"]["mean"] / base["ndcg"]["mean"]
    text = (f"**Reading:** one slot costs about {loss:.0%} of offline relevance and moves tail share from "
            f"{base['tail_share']['mean']:.0%} to {one['tail_share']['mean']:.0%}. ")
    if one["coverage"] < base["coverage"]:
        text += "Coverage falls, because everyone gets the same few picks in place of varied ones. "
    return text + ("This is how the ranking responds to a rule, not a measured effect on viewers. Few people had the chance to rate these films, "
                   "so offline relevance probably overstates the cost. More data is needed before using fixed slots: "
                   "a small randomized test on one slot would be the next step.")
