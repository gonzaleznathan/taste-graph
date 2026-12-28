# Evaluation protocol, version 2

Written on 27 December 2026, before any method was scored on the version 2 test period. Version 1 is in [protocol_v1.md](protocol_v1.md).

**Why a second version.** Version 1 had 95 test people, too few to tell the graph hybrid from collaborative filtering. Its graph used film descriptions only. Its test results have been seen, so they cannot judge new work.

**Data.** MovieLens 32M: 32,000,204 ratings from 200,948 people, January 1995 to October 2023.

**Split.** Global and chronological, 70% / 15% / 15%, equal timestamps kept together. Validation runs from October 2016 to November 2019. The test runs from November 2019 to October 2023. Version 1 data ended in September 2018, so no test rating has been seen before. The two datasets come from the same service, so version 1 data may overlap with training and validation. That does not affect the test.

**Catalog.** Films with at least 20 likes before the window. Likes for other films, mostly new releases, are counted and reported but cannot be scored.

**People.** As in version 1. *Returning* people have at least 3 likes before the window. *New* people first appear in it, and their first 5 likes are the seeds. Targets are later likes. Tuning uses a random 5,000 validation people. The test uses everyone eligible. The headline combines both groups.

**Methods.**

1. Popularity
2. Collaborative: item cosine similarity with shrinkage, nearest neighbors only
3. Semantic: MiniLM embeddings of title, genres and tags
4. EASE (Steck, 2019): a linear item-to-item model with a closed-form solution. This is the strong baseline.
5. Graph hybrid: Personalized PageRank on a graph with two kinds of links, similar descriptions and shared fans, blended with EASE and semantic scores
6. Graph hybrid, calibrated: the same list re-ranked so its genre mix is closer to the person's likes (Steck, 2018)

**Tuning.** Validation only, by mean NDCG@10. PageRank keeps at least 25% of the blend, as in version 1. Calibration strength is the largest that loses no more than 2% of validation NDCG@10.

**Main comparison.** Graph hybrid minus EASE on NDCG@10, paired by person, 95% bootstrap interval, seed 42. Verdicts are as in version 1, with a stricter margin of 5% because the sample is larger: *better*, *worse*, *maintained* (rules out losing more than 5%), or *inconclusive*.

**Secondary.** Graph hybrid against the other baselines, and calibrated against uncalibrated. Coverage, novelty, diversity, tail share and genre mismatch for every method.

**Exploratory.** Three ablations: the descriptions-only graph, PageRank alone, and the best blend without PageRank. Also the editorial-slot simulation. No correction is made for multiple comparisons.

The test is scored once, after all of this is fixed. If a bug forces a rerun, the README will say so.

## Changes made during validation

Made on 28 December 2026, before any method was scored on the test period.

- **EASE uses all its weights.** The first plan kept only the strongest 400 per film to save space. On validation that lowered EASE's NDCG@10 from 0.3398 to 0.3372, which would have handicapped the main baseline.
- **Collaborative search widened.** Its best settings were at the edge of the first grid, so shrinkage 0 and 1,000 neighbors were added.

**Test run.** Scored once, on 28 December 2026, with the settings in [tuned.yaml](../configs/tuned.yaml). No rerun was needed. Changes after that touched only the app and the write-up.
