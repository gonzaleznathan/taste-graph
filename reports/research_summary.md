# Decision brief: should a graph shape recommendations?

**Recommendation:** keep collaborative filtering as the default. Don't replace it with the graph hybrid yet. The hybrid is worth a small online test, because it widens the range of films shown and offline relevance looks similar.

## What was tested

Four ways to pick ten films, scored on MovieLens ratings from November 2016 to September 2018. The models saw only earlier data. The test covered 95 people and 5,109 later likes.

## What happened

| | NDCG@10 (95% interval) | Hit rate@10 | Coverage | Novelty (bits) | Picks from the most-liked 5% |
|---|---|---|---|---|---|
| Popularity | 0.213 (0.161 to 0.269) | 58% | 0.9% | 8.30 | 100% |
| Collaborative | 0.249 (0.196 to 0.306) | 67% | 1.5% | 8.72 | 99% |
| Semantic | 0.107 (0.075 to 0.141) | 43% | 3.7% | 12.58 | 30% |
| Graph hybrid | 0.241 (0.188 to 0.297) | 69% | 2.4% | 9.23 | 95% |

- **Relevance is unresolved.** The hybrid scored 0.008 below collaborative filtering, with an interval of −0.039 to +0.022. That includes losses above the 10% limit set in advance (0.025).
- **Discovery improved a little.** The hybrid recommended 1.6 times as many different films as collaborative filtering, and novelty rose by 0.52 bits (0.44 to 0.60). Almost no picks came from outside the most-liked 20%.
- **Lists became slightly less varied.** Diversity fell by 0.027 (0.021 to 0.033), because the graph pulls in films with similar descriptions.
- **The graph adds reach, not accuracy.** Alone, PageRank scored 0.094. Tuning gave it the smallest weight allowed, and the best mix without the graph was plain collaborative filtering.

## The trade-off

Every step toward less familiar films cost offline relevance. Semantic similarity reached furthest and scored lowest. Some of that cost may not be real: people rarely rate obscure films, so a good obscure suggestion usually counts as a miss.

**Editorial slots.** Giving one of the ten hybrid slots to a well-rated, less-known film cut NDCG@10 by about 8% (0.019, interval 0.014 to 0.025). It raised the share of picks outside the most-liked 20% from 0% to 10%. Coverage fell, because everyone saw the same few titles. This shows how the ranking responds to a rule, not how viewers would respond.

## What to do next

1. **Repeat this on a larger MovieLens release.** With 95 people, the intervals are too wide to settle a difference this small.
2. **If the relevance loss stays under 10%, run a randomized test** of collaborative filtering against the hybrid. Measure completed viewing and return visits, not only clicks.
3. **Log what people are shown.** Without that, a film someone rejected and a film they never saw look the same.
4. **Vary editorial picks by person** before testing fixed slots.

## How sure is this?

Moderately sure that the hybrid is more novel than collaborative filtering and more relevant than semantic similarity: both held in validation and test, and in both groups of people. Not sure about hybrid against collaborative filtering on relevance. The intervals cover differences between people, not the choice of dataset, dates or settings. The dataset is small and old, and ratings are not viewing.

Method: [protocol](../docs/protocol.md). Numbers: [metrics.csv](benchmark/metrics.csv). Benchmark run 27 December 2026, seed 42.
