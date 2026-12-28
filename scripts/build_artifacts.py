"""Fit the live model on all the data and cache it for the app. Run: python scripts/build_artifacts.py

--offline uses the TF-IDF fallback instead of downloading the MiniLM model (about 90 MB, once).
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config, data, features, recommend


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true", help="use TF-IDF embeddings")
    args = parser.parse_args()
    cfg, began = config.load(), time.time()
    if args.offline:
        cfg["embedding"]["backend"] = "tfidf"
    dataset = data.load(config.ROOT / cfg["data"]["dir"], cfg["data"]["positive_threshold"])
    fitted = features.fit(dataset, dataset.ratings, dataset.tags, cfg, config.ARTIFACTS / "minilm_cache.npz")
    model = recommend.fit(fitted, cfg)
    meta = {"data_checksum": dataset.checks["checksum"], "fitted_on": fitted.fitted}
    recommend.save(model, config.ARTIFACTS / "live", meta)
    print(f"{len(model.ids)} films, {model.like_links.nnz // 2} shared-fan links, {model.text_links.nnz // 2} description links, "
          f"{len(model.community_names)} groups, embeddings: {fitted.embedder}. Built in {time.time() - began:.0f}s.")


if __name__ == "__main__":
    main()
