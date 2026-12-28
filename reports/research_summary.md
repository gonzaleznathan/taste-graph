# Decision brief: should a graph shape recommendations?

**Recommendation:** test the calibrated graph hybrid online with new users. Keep the simpler EASE model for returning users, because the hybrid gave them no measurable benefit.

## What was tested

Six ways to pick ten films, scored on MovieLens ratings from November 2019 to October 2023. The models saw only earlier data. The test covered 29,660 people and 2,025,427 later likes. The main comparison was set in advance: the graph hybrid against EASE, a strong linear model, on NDCG@10.

## What happened

| | NDCG@10 (95% interval) | Hit rate@10 | Coverage | Novelty (bits) | Genre gap |
|---|---|---|---|---|---|
| Popularity | 0.231 (0.228 to 0.234) | 66% | 2.5% | 8.01 | 1.143 |
| Semantic | 0.108 (0.106 to 0.109) | 49% | 27.2% | 13.61 | 0.690 |
| Collaborative | 0.335 (0.332 to 0.339) | 79% | 17.2% | 8.80 | 0.755 |
| EASE | 0.348 (0.345 to 0.351) | 84% | 21.8% | 9.37 | 0.537 |
| Graph hybrid | 0.352 (0.349 to 0.355) | 84% | 24.4% | 9.41 | 0.542 |
| Graph hybrid, calibrated | 0.350 (0.347 to 0.354) | 84% | 25.2% | 9.44 | 0.396 |

- **The hybrid beat EASE by about 1%.** The difference was +0.0038 (+0.0032 to +0.0044). Hit rate was the same, so the gain is in how many good films appear and how high they rank.
- **New people account for all of it.** The hybrid gained 0.0054 (0.0048 to 0.0060) for people known only by five likes. For returning people the difference was −0.0011 (−0.0024 to +0.0003).
- **The graph is what helps.** The best blend without it scored 0.0030 lower. Limiting the graph to description links, as in version 1, cost 0.0120. These two checks are exploratory.
- **Calibration costs little.** It closed 27% of the genre gap for a relevance loss of 0.0018 (0.0011 to 0.0024), and still beat EASE overall by 0.0020 (0.0012 to 0.0028).
- **Discovery barely moved.** Novelty rose by 0.05 bits over EASE, and 87% of picks were still among the most-liked 5% of films. Diversity fell by 0.016.

## Editorial slots

Giving one of ten hybrid slots to a well-rated, less-known film cut NDCG@10 by 0.030 (0.029 to 0.031), about 9%. It raised the share of picks outside the most-liked 20% from 2% to 12%. Coverage fell, because everyone saw the same few titles. This shows how the ranking responds to a rule, not how viewers would respond.

## What to do next

1. **Run a randomized test with new users:** EASE against the calibrated hybrid. Measure completed viewing and return visits, not only clicks.
2. **Set the stopping rule first.** Stop if completed viewing falls, or if the gain does not cover the cost of running a graph.
3. **Log what people are shown.** Without that, a film someone rejected and a film they never saw look the same.
4. **For real discovery, change the goal, not the model.** Every method tuned for relevance leaned on well-known films. Reaching further needs an explicit target for it.

## How sure is this?

Very sure the hybrid scored higher than EASE on this data: the interval is narrow, and validation pointed the same way. Less sure it matters in practice, because 1% offline may not be noticeable. The split between new and returning people was reported as planned but was not the main comparison, so the online test should confirm it. The intervals cover differences between people, not the choice of dataset, dates or settings. Ratings are not viewing.

Method: [protocol](../docs/protocol.md). Numbers: [metrics.csv](benchmark/metrics.csv). Version 1: [archived summary](version1/research_summary.md). Benchmark run 28 December 2026, seed 42.
