# TasteGraph

**Can a graph of similar films help people discover more, without making recommendations worse?**

**[Open the live app](https://taste-graph.streamlit.app)** (no install or sign-in; it may take a moment to wake up). It uses a compact model of the 6,000 most-liked films.

TasteGraph recommends films from the ones you like in six different ways, shows the graph behind them, and measures all six on 32 million real MovieLens ratings.

![The taste network, with three film noirs as the starting point](docs/images/network.jpg)

*Diamonds are films you like, large circles are the ten recommendations, and small circles are films in between.*

## Result

**Yes, but the gain is small, and it comes from new users.** The graph hybrid scored about 1% higher on relevance than EASE, a strong baseline published by a Netflix researcher. It also recommended a slightly wider range of films.

| Test period, 29,660 people | NDCG@10 (relevance) | Catalog coverage | Novelty (bits) | Genre gap (lower is closer) |
|---|---|---|---|---|
| Popularity | 0.231 | 2.5% | 8.01 | 1.143 |
| Semantic similarity | 0.108 | **27.2%** | **13.61** | 0.690 |
| Collaborative filtering | 0.335 | 17.2% | 8.80 | 0.755 |
| EASE | 0.348 | 21.8% | 9.37 | 0.537 |
| Graph hybrid | **0.352** | 24.4% | 9.41 | 0.542 |
| Graph hybrid, calibrated | 0.350 | 25.2% | 9.44 | **0.396** |

| Graph hybrid minus EASE | NDCG@10 difference | 95% interval | Reading |
|---|---|---|---|
| Everyone (the main comparison) | +0.0038 | +0.0032 to +0.0044 | Better |
| New people (22,216) | +0.0054 | +0.0048 to +0.0060 | Better |
| Returning people (7,444) | −0.0011 | −0.0024 to +0.0003 | Relevance maintained |

![Difference between the graph hybrid and EASE, by group](docs/images/versus_ease.jpg)

- **The graph earns its place.** The best blend without it scored 0.0030 lower (exploratory).
- **Calibration is cheap.** Matching each list to the person's genre mix closed 27% of the genre gap and cost 0.5% of relevance.
- **Discovery is still limited.** 87% of the hybrid's picks are among the most-liked 5% of films, against 88% for EASE, and its lists are slightly less varied.

The split, the main comparison and the rules for reading it were [written down](docs/protocol.md) before the test period was scored, and it was scored once. The [research summary](reports/research_summary.md) covers what I would do with this.

## How it got here

**Version 1 did not work well enough.** Its graph linked films by description only, and tuning gave the graph the smallest weight allowed. With 95 test people, the result against collaborative filtering was inconclusive ([archived results](reports/version1/research_summary.md)).

**Version 2 fixed the cause and raised the bar.** It adds links between films with fans in common, a tougher baseline, calibration, and a test period that starts after version 1's data ends. In both versions the graph was also scored alone:

| PageRank alone, compared with collaborative filtering | NDCG@10 | Collaborative |
|---|---|---|
| Version 1, description links | 0.094 | 0.249 |
| Version 2, description and shared-fan links | 0.324 | 0.335 |

The two versions use different data, so compare across a row, not down a column.

## Quick start

Needs Python 3.12. No API key or account.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

This runs a compact model included in [demo/](demo/README.md). It covers the 6,000 most-liked films in 56 MB, and in a check it made 94% of the same Graph hybrid picks as the full model.

To build the full model of 14,407 films:

```bash
python -m pip install -r requirements-dev.txt
python scripts/download_data.py
python scripts/build_artifacts.py
```

The dataset is a 239 MB download and takes 560 MB once prepared. The built model takes about 1.1 GB. The first build takes about four minutes, including encoding every film description with a 90 MB language model. Use a machine with 16 GB of memory. Without access to the language model, use `python scripts/build_artifacts.py --offline`. It switches to TF-IDF, and the app says so.

## The app

- **Explore:** pick three or more films and get ten you haven't picked, each with a score and a reason.
- **Taste Network:** see how your films connect to the recommendations. Click a film for details.
- **Model Comparison:** all six lists side by side.
- **Research Lab:** benchmark results, intervals, sample sizes, examples and limits.

## How it works

```mermaid
flowchart LR
    A[MovieLens ratings and tags] --> B[Split by time]
    B --> D[Who liked which films]
    B --> E[Text of title, genres and tags]
    E --> F[MiniLM embeddings]
    F -->|similar descriptions| G[Film graph]
    D -->|shared fans| G
    G --> H[PageRank from your films]
    D --> I[EASE]
    F --> J[Semantic]
    H --> S[Graph hybrid]
    I --> S
    J --> S
    S --> C[Calibrated to your genres]
```

| Method | How it ranks films you haven't rated |
|---|---|
| Popularity | Number of likes, then mean rating |
| Collaborative | Films liked by the same people who liked yours |
| Semantic | Similarity between a film's description and the average of yours |
| EASE | A linear model that predicts each film from all the others, solved in one step ([Steck, 2019](https://arxiv.org/abs/1905.03375)) |
| Graph hybrid | PageRank on the film graph (25%), EASE (37.5%) and semantic (37.5%). A walker on the graph follows a shared-fan link 80% of the time |
| Graph hybrid, calibrated | The hybrid's best 100 films, re-ordered so the list's genres match your likes ([Steck, 2018](https://doi.org/10.1145/3240323.3240372)) |

The weights were chosen on the validation period. A like is a rating of 4 or more. Ties go to the lower movie ID. With no usable films, every method returns the popularity list and says so. Films you dislike lower similar titles in the app only; that part is not benchmarked.

The code is in `src/`: `data.py`, `features.py`, `graph.py`, `recommend.py`, `evaluate.py` and `policy.py`. Every setting is in [configs/default.yaml](configs/default.yaml), and tuned values are in [configs/tuned.yaml](configs/tuned.yaml).

## Reproduce the benchmark

```bash
python scripts/run_benchmark.py
```

This takes about 20 minutes on an M1 Pro with 16 GB of memory. It tunes on validation, freezes the settings, scores the test period and rewrites [reports/benchmark](reports/benchmark). The seed is 42.

```bash
scripts/check.sh
```

This runs the linter and 117 tests on a small made-up dataset, without internet. They cover split order, excluded history, cold starts, repeatable lists, EASE against ridge regression, PageRank against NetworkX, NDCG against scikit-learn, and every screen.

## Choices worth knowing

- **Two groups of people.** Few MovieLens users appear on both sides of a date. *Returning* people had likes before the test period. *New* people first appear in it, and their first five likes are used to predict later ones. New people are 75% of the test, so they dominate the headline. Research Lab shows each group separately.
- **Baselines got a fair chance.** Each was tuned on the same validation people as the hybrid. I also widened the collaborative search and let EASE keep all its weights after seeing that the first plan held them back.
- **Refit before the test.** With settings frozen, models are refitted on train plus validation, all of it from before the test period.
- **`views/`, not `pages/`.** Streamlit treats a folder named `pages/` specially and can run its files without `app.py`.

## Limits

- Ratings are not viewing. There is no record of what people were shown, played or finished.
- People tend to rate well-known films, which favors popularity and the methods that learn from likes. A good obscure suggestion earns nothing if nobody rated it.
- Only films with at least 20 likes before the test can be recommended. That leaves out 10% of later likes, mostly new releases.
- Statistically clear is not the same as noticeable. A 1% offline gain may not be visible to anyone.
- Nothing here shows what would happen with real viewers.

## Data and license

Ratings come from [MovieLens 32M](https://grouplens.org/datasets/movielens/32m/), downloaded from GroupLens. The raw data is not included here; the compact model derived from it is, under the same terms. Its terms allow research use with citation, but not commercial use without permission. GroupLens does not endorse this project.

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems* 5, 4, Article 19. https://doi.org/10.1145/2827872

Code is released under the [MIT License](LICENSE), which does not cover the files in `demo/`. This is an independent portfolio project, not affiliated with Netflix or any streaming service.
