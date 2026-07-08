# Content Behavior Corpus Experiments

This folder contains reusable scripts for multi-agent aggregation experiments on
the Content Behavior Corpus (CBC).

Local benchmark data:

- `benchmarks/tweet_engagement/content-behavior-corpus/`

Default MVP target:

- predict `likes` as a normalized 1-7 relative engagement score.
- the normalization is fitted on the train split using `log1p(likes)` 5th/95th
  percentiles, then reused for train/test.

The JSONL output format intentionally mirrors `webpage_likability`, so the same
aggregation ideas can be reused later.
