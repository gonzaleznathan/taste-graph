# Evaluation protocol

Written on 27 December 2026, before any method was scored on the test period.

**Split.** Global and chronological: the first 70% of ratings train, the next 15% validate, the last 15% test. Ratings with equal timestamps stay on the same side.

**Problem found in the data.** Half of all users did all their rating within about 80 minutes, so few people appear on both sides of a cutoff. Only 14 people in validation and 29 in test have earlier likes. That is too few to compare four methods.

**Two groups, both free of future data.**

- *Returning*: people with at least 3 likes before the window. Seeds are all their earlier likes. Targets are films they liked in the window. This is the split in the build specification.
- *New*: people first seen in the window. Seeds are their first 5 likes (more if timestamps tie). Targets are films they liked at a strictly later timestamp. The models were fitted before this person existed. This matches the app, where a visitor picks a few films.

The headline is both groups together. Each group is also reported alone.

**Fitting.** Popularity, co-likes, tags and the graph use only ratings and tags from before the window. For the test run, the models are refitted on train plus validation with every setting frozen.

**Candidates.** Every film rated at least once before the window, minus everything the person has already rated. No negative sampling. An unrated film is unknown, not disliked.

**Tuning.** On validation only, by mean NDCG@10 over both groups. The graph hybrid must keep at least 25% weight on PageRank, or it would not be a graph method.

**Main comparison.** Graph hybrid minus each baseline on NDCG@10, paired by person, with a 95% bootstrap interval (10,000 resamples, seed 42).

- *Better*: the whole interval is above zero.
- *Worse*: the whole interval is below zero.
- *Maintained*: the interval includes zero and rules out a loss above 10% of the baseline's NDCG@10.
- *Inconclusive*: anything else.

**Exploratory.** The three variants without tuned graph weights and the editorial-slot simulation. No correction is made for multiple comparisons.
