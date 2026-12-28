"""Make the compact model the online app uses, from the full one. Run after build_artifacts.py: python scripts/build_demo.py"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src import config, recommend, small
from src.recommend import METHODS

FILMS, PEOPLE = 6000, 400


def main() -> None:
    model, meta = recommend.restore(config.ARTIFACTS / "live")
    keep = {k: meta[k] for k in ("data_checksum", "fitted_on")}
    small.save(model, config.DEMO, FILMS, keep)
    demo, _ = small.restore(config.DEMO)

    # How often do the two agree? Made-up people, each with 3 to 20 films drawn in proportion to likes.
    rng, likes = np.random.default_rng(config.load()["seed"]), demo.features.movies["likes"].to_numpy(float)
    people = [np.sort(rng.choice(len(likes), int(rng.integers(3, 21)), replace=False, p=likes / likes.sum())) for _ in range(PEOPLE)]
    lists = []
    for fitted in (model, demo):
        seeds = [fitted.features.rows(demo.ids[p]).astype(int) for p in people]
        raw, open_ = recommend.signals(fitted, seeds), recommend.open_films(len(fitted.ids), seeds)
        lists.append({m: fitted.ids[recommend.rank(fitted, m, seeds, raw, open_)[0]] for m in METHODS})
    same = {m: round(float(np.mean([len({*a} & {*b}) / 10 for a, b in zip(lists[0][m], lists[1][m], strict=True)])), 3) for m in METHODS}
    path = config.DEMO / "model.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"picks_in_common": same}, indent=2))
    size = sum(f.stat().st_size for f in config.DEMO.iterdir()) / 1e6
    print(f"{FILMS} of {len(model.ids)} films, {size:.0f} MB. Picks shared with the full model: {same}")


if __name__ == "__main__":
    main()
