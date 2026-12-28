"""Tune on validation, freeze the settings, then score the test period. Run: python scripts/run_benchmark.py

Writes configs/tuned.yaml, reports/benchmark/ (aggregates the app reads) and artifacts/benchmark/ (per person).
"""

import argparse
import json
import platform
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import yaml

from src import config, data, evaluate, features, policy, recommend
from src.recommend import METHODS

COHORTS = {"all": ("returning", "new"), "returning": ("returning",), "new": ("new",)}


def prepare(dataset, cfg, start, end, cache):
    """Fit on everything before `start`; build cases from [start, end)."""
    history, window = data.period(dataset.ratings, end=start), data.period(dataset.ratings, start, end)
    fitted = features.fit(dataset, history, data.period(dataset.tags, end=start), cfg, cache)
    assert history["timestamp"].max() < start <= window["timestamp"].min()
    cases, counts = data.build_cases(history, window, **cfg["eligibility"])
    return fitted, cases, counts


def report(per_user, fitted, cfg, methods, against, main="graph"):
    ev, out = cfg["evaluation"], {}
    for name, cohorts in COHORTS.items():
        part = per_user[per_user["cohort"].isin(cohorts)]
        chosen = part[part["method"].isin(methods)]
        out[name] = {
            "people": int(part["user"].nunique()),
            "targets": int(part.drop_duplicates("user")["targets"].sum()),
            "median_targets": float(part.drop_duplicates("user")["targets"].median()),
            "median_seeds": float(part.drop_duplicates("user")["seeds"].median()),
            "methods": evaluate.summarize(chosen, fitted, ev["bootstrap"], cfg["seed"]),
            "differences": evaluate.compare(chosen, main, against, ev["bootstrap"], cfg["seed"], ev["relevance_margin"]),
        }
    return out


def day(stamp: int) -> str:
    return pd.to_datetime(stamp, unit="s").strftime("%Y-%m-%d %H:%M UTC")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true", help="use TF-IDF embeddings")
    parser.add_argument("--validation-only", action="store_true", help="tune and stop before the test period")
    args = parser.parse_args()
    began, cfg, cache = time.time(), config.load(tuned=False), config.ARTIFACTS / "minilm_cache.npz"
    if args.offline:
        cfg["embedding"]["backend"] = "tfidf"
    ev = cfg["evaluation"]
    dataset = data.load(config.ROOT / cfg["data"]["dir"], cfg["data"]["positive_threshold"])
    first, second = data.cutoffs(dataset.ratings, **cfg["split"])

    # 1. Validation: choose settings.
    fitted, cases, val_counts = prepare(dataset, cfg, first, second, cache)
    defaults = recommend.fit(fitted, cfg)
    tuning = evaluate.tune(defaults, cases, cfg)
    tuned = config.merge(cfg, tuning["params"])
    note = "# Written by scripts/run_benchmark.py: chosen by NDCG@10 on the validation period only.\n"
    config.TUNED.write_text(note + yaml.safe_dump({"params": tuning["params"]}, sort_keys=False))
    print("chosen on validation:", tuning["params"], f"[{time.time() - began:.0f}s]")

    def score(fitted, cases, change=None):
        model = recommend.fit(fitted, tuned)
        k, head = ev["k"], ev["head_share"]
        core = evaluate.run(model, cases, METHODS, k, head, change=change)
        extra = [  # exploratory: does the graph itself help?
            evaluate.run(recommend.fit(fitted, cfg), cases, ["graph"], k, head).assign(method="spec_defaults"),
            evaluate.run(model, cases, ["graph"], k, head, weights={"ppr": 1.0}).assign(method="ppr_only"),
            evaluate.run(model, cases, ["graph"], k, head, weights=tuning["without_graph"]).assign(method="no_graph"),
        ]
        return model, core, pd.concat([core, *extra], ignore_index=True)

    baselines = [m for m in METHODS if m != "graph"]
    ablations = ["spec_defaults", "ppr_only", "no_graph"]
    stages, tables = {}, []

    def finish(stage, fitted, cases, counts):
        model, core, everything = score(fitted, cases)
        tables.append(everything.assign(stage=stage))
        stages[stage] = {
            "fitted_on": fitted.fitted, "cases": counts,
            "cohorts": report(core, fitted, cfg, list(METHODS), baselines),
            "ablation": report(everything, fitted, cfg, ["graph", *ablations], ablations),
        }
        return model, core

    finish("validation", fitted, cases, val_counts)
    if args.validation_only:
        for method, m in stages["validation"]["cohorts"]["all"]["methods"].items():
            print(f"{method:14s} ndcg {m['ndcg']['mean']:.4f} coverage {m['coverage']:.4f} novelty {m['novelty']['mean']:.2f}")
        return

    # 2. Test: refit on everything before the test period with settings frozen, and score once.
    fitted, cases, test_counts = prepare(dataset, cfg, second, None, cache)
    model, core = finish("test", fitted, cases, test_counts)
    stages["test"]["policy"] = policy.simulate(model, cases, core, tuned)
    stages["test"]["examples"] = examples(model, cases, core)

    top_graph = sorted(tuning["log"]["graph"], key=lambda t: -t["ndcg"])
    result = {
        "run_date": date.today().isoformat(),
        "seconds": round(time.time() - began),
        "machine": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "dataset": dataset.checks | {"name": "MovieLens ml-latest-small", "source_md5": cfg["data"]["md5"]},
        "embedder": fitted.embedder,
        "seed": cfg["seed"],
        "settings": {k: tuned[k] for k in ("collaborative", "graph", "hybrid", "eligibility", "evaluation", "split")},
        "without_graph_weights": tuning["without_graph"],
        "periods": {"train_ends": day(first), "validation_ends": day(second),
                    "first_rating": day(dataset.ratings["timestamp"].min()),
                    "last_rating": day(dataset.ratings["timestamp"].max())},
        "tuning": {"graph_options": len(top_graph), "graph_top": top_graph[:10],
                   "graph_worst": top_graph[-1]["ndcg"], "collaborative": tuning["log"]["collaborative"],
                   "without_graph": tuning["log"]["without_graph"]},
        "stages": stages,
    }
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    (config.REPORTS / "metrics.json").write_text(json.dumps(result, indent=1, allow_nan=False))
    flat(stages).to_csv(config.REPORTS / "metrics.csv", index=False)
    folder = config.ARTIFACTS / "benchmark"
    folder.mkdir(parents=True, exist_ok=True)
    per_user = pd.concat(tables, ignore_index=True).drop(columns="rows")
    per_user.to_csv(folder / "per_user.csv", index=False)
    print(flat(stages).query("cohort == 'all' and stage == 'test'").to_string(index=False))
    for line in stages["test"]["cohorts"]["all"]["differences"]:
        if line["metric"] == "ndcg":
            print(f"graph minus {line['other']}: {line['mean']:+.4f} [{line['low']:+.4f}, {line['high']:+.4f}] {line['verdict']}")
    print(f"Done in {result['seconds']}s. Wrote {config.REPORTS}")


def examples(model, cases, core) -> list[dict]:
    """The worst, middle and best person for the graph method, chosen by rule."""
    by_user, titles, out = {c.user: c for c in cases}, model.features.movies["title"].to_numpy(), []
    for label, user in zip(("Lowest", "Middle", "Highest"), evaluate.example_users(core), strict=True):
        case, lists = by_user[user], core[core["user"] == user].set_index("method")
        targets = set(model.features.rows(case.targets).tolist())
        out.append({
            "label": label, "cohort": case.cohort, "targets": len(targets),
            "seeds": titles[model.features.rows(case.seeds)][:10].tolist(), "seed_count": len(case.seeds),
            "lists": {m: [{"title": titles[r], "liked_later": r in targets} for r in lists.loc[m, "rows"]] for m in METHODS},
            "ndcg": {m: float(lists.loc[m, "ndcg"]) for m in METHODS},
        })
    return out


def flat(stages: dict) -> pd.DataFrame:
    lines = []
    for stage, content in stages.items():
        for cohort, block in content["cohorts"].items():
            for method, m in block["methods"].items():
                line = {"stage": stage, "cohort": cohort, "people": block["people"], "method": method}
                for metric in evaluate.PER_USER:
                    line |= {metric: m[metric]["mean"], f"{metric}_low": m[metric]["low"], f"{metric}_high": m[metric]["high"]}
                lines.append(line | {"coverage": m["coverage"]})
    return pd.DataFrame(lines).round(4)


if __name__ == "__main__":
    np.seterr(all="raise", under="ignore")
    main()
