# TasteGraph

**Can a graph of similar films help people discover more, without making recommendations worse?**

TasteGraph recommends films from the ones you like in four different ways, shows the graph behind them, and measures all four on real MovieLens ratings.

![The taste network, with three film noirs as the starting point](docs/images/network.jpg)

## Result

**Partly.** Next to standard collaborative filtering, the graph hybrid recommended a wider and less obvious set of films. Relevance was about the same, but the test was too small to rule out a meaningful loss. The gain in discovery is also modest: 95% of its picks were still among the most-liked 5% of films.

| Test period, 95 people | NDCG@10 (relevance) | Catalog coverage | Novelty (bits) |
|---|---|---|---|
| Popularity | 0.213 | 0.9% | 8.30 |
| Collaborative filtering | **0.249** | 1.5% | 8.72 |
| Semantic similarity | 0.107 | **3.7%** | **12.58** |
| Graph hybrid | 0.241 | 2.4% | 9.23 |

| Graph hybrid minus | NDCG@10 difference | 95% interval | Reading |
|---|---|---|---|
| Collaborative filtering | −0.008 | −0.039 to +0.022 | Inconclusive |
| Popularity | +0.028 | −0.017 to +0.072 | Relevance maintained |
| Semantic similarity | +0.134 | +0.097 to +0.174 | Better |

"Maintained" means the interval rules out losing more than 10% of the baseline's score. That rule, the split and the main comparison were [written down](docs/protocol.md) before the test period was scored.

**The graph is not what drives relevance.** Tuning gave it the smallest weight allowed (25%), and the best mix without it was plain collaborative filtering. Its case rests on discovery. The [research summary](reports/research_summary.md) covers what to do next.

## Quick start

Needs Python 3.12. No API key or account.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_data.py
python scripts/build_artifacts.py
streamlit run app.py
```

The first build downloads a 90 MB language model and takes two or three minutes. Later builds take seconds. Without access to that model, use `python scripts/build_artifacts.py --offline`. It switches to TF-IDF, and the app says so.

## The app

- **Explore:** pick three or more films and get ten you haven't picked, each with a score and a reason.
- **Taste Network:** see how your films connect to the recommendations. Click a film for details.
- **Model Comparison:** all four lists side by side.
- **Research Lab:** benchmark results, intervals, sample sizes, examples and limits.

![Research Lab](docs/images/research.jpg)

## How it works

```mermaid
flowchart LR
    A[MovieLens ratings and tags] --> B[Split by time]
    B --> C[Like counts]
    B --> D[Films liked by the same people]
    B --> E[Text of title, genres and tags]
    E --> F[MiniLM embeddings]
    F --> G[Graph: each film and its nearest neighbors]
    G --> H[PageRank from your films]
    C --> P[Popularity]
    D --> Q[Collaborative]
    F --> R[Semantic]
    H --> S[Graph hybrid]
    D --> S
```

| Method | How it ranks films you haven't rated |
|---|---|
| Popularity | Number of likes, then mean rating |
| Collaborative | Films liked by the same people who liked yours, discounted when few people overlap |
| Semantic | Similarity between a film's description and the average of yours |
| Graph hybrid | Personalized PageRank on the film graph, blended with collaborative percentiles (25% and 75%) |

The hybrid can also use semantic scores, but tuning set that weight to zero. A like is a rating of 4 or more. Ties go to the lower movie ID. With no usable films, every method returns the popularity list and says so. Films you dislike lower similar titles in the app only; that part is not benchmarked.

The code is in `src/`: `data.py`, `features.py`, `graph.py`, `recommend.py`, `evaluate.py` and `policy.py`. Every setting is in [configs/default.yaml](configs/default.yaml), and tuned values are in [configs/tuned.yaml](configs/tuned.yaml).

## Reproduce the benchmark

```bash
python scripts/run_benchmark.py
```

This takes about a minute once embeddings are cached. It tunes on validation, freezes the settings, scores the test period and rewrites [reports/benchmark](reports/benchmark). The seed is 42.

```bash
scripts/check.sh
```

This runs the linter and 83 tests on a small made-up dataset, without internet. They cover split order, excluded history, cold starts, repeatable lists, PageRank against NetworkX, NDCG against scikit-learn, and every screen.

## Choices worth knowing

- **Two groups of people.** Half of MovieLens users did all their rating within about 80 minutes, so a strict time split leaves only 29 usable people in the test period. I added 66 people who first appear in that period, using their first five likes to predict later ones. Research Lab shows each group separately.
- **Refit before the test.** With settings frozen, models are refitted on train plus validation, all of it from before the test period.
- **`views/`, not `pages/`.** Streamlit treats a folder named `pages/` specially and can run its files without `app.py`.

## Limits

- One small, old dataset. GroupLens calls it a development set and says it is not suited to shared research results.
- Ratings are not viewing. There is no record of what people were shown, played or finished.
- People tend to rate well-known films, which favors popularity and collaborative filtering. A good obscure suggestion earns nothing if nobody rated it.
- Nothing here shows what would happen with real viewers.

## Data and license

Ratings come from MovieLens `ml-latest-small`, downloaded from GroupLens and not included here. Its terms allow research use with citation, but not commercial use without permission. GroupLens does not endorse this project.

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems* 5, 4, Article 19. https://doi.org/10.1145/2827872

Code is released under the [MIT License](LICENSE). This is an independent portfolio project, not affiliated with Netflix or any streaming service.
