"""Tune on validation, freeze the settings, then score the test period once. Run: python scripts/run_benchmark.py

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

import pandas as pd
import yaml

from src import config, data, evaluate, features, policy, recommend
from src.recommend import METHODS

COHORTS = {"all": ("returning", "new"), "returning": ("returning",), "new": ("new",)}
BEGAN = time.time()


def say(*words) -> None:
    print(f"[{time.time() - BEGAN:4.0f}s]", *words, flush=True)


def prepare(dataset, cfg, start, end):
    """Fit features on everything before `start`; build cases from [start, end)."""
    history, window = data.period(dataset.ratings, end=start), data.period(dataset.ratings, start, end)
    assert history["timestamp"].max() < start <= window["timestamp"].min()
    fitted = features.fit(dataset, history, data.period(dataset.tags, end=start), cfg, config.ARTIFACTS / "minilm_cache.npz")
    cases, counts = data.build_cases(history, window, **cfg["eligibility"], catalog=fitted.ids)
    shared = features.shared_likes(fitted.likes)
    fitted.likes = None
    say(f"{len(fitted.ids)} films, {counts['eligible']} people")
    return fitted, cases, counts, shared


def report(table, fitted, cfg, pairs):
    """`pairs` lists (method, others) comparisons."""
    ev, out = cfg["evaluation"], {}
    for name, cohorts in COHORTS.items():
        part = table[table["cohort"].isin(cohorts)]
        people, boot = part.drop_duplicates("user"), evaluate.Bootstrap(part, ev["bootstrap"], cfg["seed"])
        out[name] = {
            "people": len(people),
            "targets": int(people["targets"].sum()),
            "median_targets": float(people["targets"].median()),
            "median_seeds": float(people["seeds"].median()),
            "methods": evaluate.summarize(part, boot, fitted),
            "differences": [d for method, others in pairs for d in evaluate.compare(boot, method, others, ev["relevance_margin"])],
        }
    return out


def evaluate_stage(stage, fitted, cases, counts, shared, tuned, without) -> tuple[dict, pd.DataFrame, recommend.Model]:
    ev = tuned["evaluation"]
    k, head = ev["k"], ev["head_share"]
    model = recommend.fit(fitted, tuned, shared, groups=False)
    say(stage, "models fitted")
    core = evaluate.run(model, cases, METHODS, k, head)
    say(stage, "six methods scored")
    # Exploratory: what does each part of the graph add?
    text_only = recommend.fit(fitted, config.merge(tuned, {"graph": {"like_share": 0.0}}), shared, model.ease, groups=False)
    plain = recommend.fit(fitted, config.merge(tuned, {"hybrid": {"scaling": without["scaling"]}}), shared, model.ease, groups=False)
    extra = [
        evaluate.run(text_only, cases, ["graph"], k, head).assign(method="text_graph"),
        evaluate.run(model, cases, ["graph"], k, head, weights={"ppr": 1.0}).assign(method="ppr_only"),
        evaluate.run(plain, cases, ["graph"], k, head, weights=without["weights"]).assign(method="no_graph"),
    ]
    say(stage, "ablations scored")
    everything = pd.concat([core, *extra], ignore_index=True)
    names = [m for m in METHODS if m not in ("graph", "calibrated")]
    chosen = everything[everything["method"].isin(["graph", "text_graph", "ppr_only", "no_graph"])]
    result = {
        "fitted_on": fitted.fitted, "cases": counts,
        "cohorts": report(core, fitted, tuned, [("graph", names), ("calibrated", ["graph", "ease"])]),
        "ablation": report(chosen, fitted, tuned, [("graph", ["text_graph", "ppr_only", "no_graph"])]),
    }
    return result, everything.assign(stage=stage), model


def day(stamp: int) -> str:
    return pd.to_datetime(stamp, unit="s").strftime("%Y-%m-%d")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--validation-only", action="store_true", help="tune and stop before the test period")
    parser.add_argument("--keep-tuning", action="store_true", help="use configs/tuned.yaml instead of tuning again")
    args = parser.parse_args()
    cfg = config.load(tuned=False)
    source = config.ROOT / cfg["data"]["dir"], cfg["data"]["positive_threshold"]
    dataset = data.load(*source)
    first, second = data.cutoffs(dataset.ratings, **cfg["split"])
    edges = [day(dataset.ratings["timestamp"].min()), day(first), day(second), day(dataset.ratings["timestamp"].max())]
    log_file, folder = config.REPORTS / "tuning.json", config.ARTIFACTS / "benchmark"
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    folder.mkdir(parents=True, exist_ok=True)

    # 1. Validation: choose settings.
    fitted, cases, counts, shared = prepare(dataset, cfg, first, second)
    dataset = None   # 32 million ratings: free them while tuning, and load them again for the test
    cases = data.sample(cases, cfg["tuning"]["people"], cfg["seed"])
    counts["sampled"] = len(cases)
    if args.keep_tuning:
        tuning = json.loads(log_file.read_text())
    else:
        tuning = evaluate.tune(fitted, cases, shared, cfg, say)
        log_file.write_text(json.dumps(tuning, indent=1))
        note = "# Written by scripts/run_benchmark.py: chosen by NDCG@10 on the validation period only.\n"
        config.TUNED.write_text(note + yaml.safe_dump({"params": tuning["params"]}, sort_keys=False))
    tuned = config.merge(cfg, tuning["params"])
    say("settings", tuning["params"])
    stages, tables = {}, []
    stages["validation"], table, model = evaluate_stage("validation", fitted, cases, counts, shared, tuned, tuning["without_graph"])
    tables.append(table)
    if args.validation_only:
        print(flat(stages).query("cohort == 'all'").to_string(index=False))
        return
    del fitted, shared, model

    # 2. Test: refit on everything before the test period with settings frozen, and score once.
    dataset = data.load(*source)
    fitted, cases, counts, shared = prepare(dataset, cfg, second, None)
    checks, dataset = dataset.checks, None
    stages["test"], table, model = evaluate_stage("test", fitted, cases, counts, shared, tuned, tuning["without_graph"])
    tables.append(table)
    stages["test"]["policy"] = policy.simulate(model, data.sample(cases, 5000, cfg["seed"]), tuned)
    stages["test"]["examples"] = examples(model, cases, table)

    result = {
        "run_date": date.today().isoformat(),
        "seconds": round(time.time() - BEGAN),
        "machine": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "dataset": checks | {"name": cfg["data"]["name"]},
        "embedder": fitted.embedder,
        "seed": cfg["seed"],
        "settings": {k: tuned[k] for k in ("collaborative", "ease", "graph", "hybrid", "calibration", "catalog",
                                          "eligibility", "evaluation", "split")},
        "without_graph": tuning["without_graph"],
        "periods": dict(zip(("first_rating", "train_ends", "validation_ends", "last_rating"), edges, strict=True)),
        "calibration_curve": tuning["log"]["calibration"],
        "stages": stages,
    }
    (config.REPORTS / "metrics.json").write_text(json.dumps(result, indent=1, allow_nan=False))
    flat(stages).to_csv(config.REPORTS / "metrics.csv", index=False)
    pd.concat(tables, ignore_index=True).drop(columns="rows").to_csv(folder / "per_user.csv", index=False)
    print(flat(stages).query("cohort == 'all' and stage == 'test'").to_string(index=False))
    for line in stages["test"]["cohorts"]["all"]["differences"]:
        if line["metric"] == "ndcg":
            print(f"{line['method']} minus {line['other']}: {line['mean']:+.4f} [{line['low']:+.4f}, {line['high']:+.4f}] {line['verdict']}")
    say(f"wrote {config.REPORTS}")


def examples(model, cases, table) -> list[dict]:
    """People at three fixed points of the graph method's scores, chosen by rule."""
    by_user, titles, out = {c.user: c for c in cases}, model.features.movies["title"].to_numpy(), []
    core = table[table["method"].isin(METHODS)]
    for label, user in zip(("Low", "Middle", "High"), evaluate.example_users(core), strict=True):
        case, lists = by_user[user], core[core["user"] == user].set_index("method")
        targets = set(model.features.rows(case.targets).tolist())
        out.append({
            "label": label, "cohort": case.cohort, "targets": len(targets),
            "seeds": titles[model.features.rows(case.seeds)][:10].tolist(), "seed_count": len(case.seeds),
            "lists": {m: [{"title": titles[r], "liked_later": int(r) in targets} for r in lists.loc[m, "rows"]] for m in METHODS},
            "ndcg": {m: float(lists.loc[m, "ndcg"]) for m in METHODS},
        })
    return out


def flat(stages: dict) -> pd.DataFrame:
    lines = []
    for stage, content in stages.items():
        for part in ("cohorts", "ablation"):
            for cohort, block in content[part].items():
                for method, m in block["methods"].items():
                    if part == "ablation" and method == "graph":
                        continue
                    line = {"stage": stage, "cohort": cohort, "people": block["people"], "method": method}
                    for metric in evaluate.PER_USER:
                        line |= {metric: m[metric]["mean"], f"{metric}_low": m[metric]["low"], f"{metric}_high": m[metric]["high"]}
                    lines.append(line | {"coverage": m["coverage"]})
    return pd.DataFrame(lines).round(4)


if __name__ == "__main__":
    main()
