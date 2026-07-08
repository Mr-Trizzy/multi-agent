# Tweet Engagement MVP Checks

Status: planning only. No model inference has been launched from this folder yet.

## Dataset Identity

We need to distinguish two related but not necessarily identical things:

- Social Agents "Tweet Engagement": the exact benchmark used in the Social Agents paper. Current evidence suggests this may be a Twitter/X industry-domain benchmark, but I have not found a public downloadable dataset yet.
- CBC / Content Behavior Corpus: the public Behavior-in-the-Wild dataset we downloaded locally. It predicts receiver behavior from YouTube content, with labels such as `likes` and `views`.

Local CBC path:

- `benchmarks/tweet_engagement/content-behavior-corpus/`

Until we obtain the exact Social Agents Tweet Engagement data, CBC can only be treated as a related public proxy benchmark, not as an exact reproduction.

## MVP Goal

Before training any aggregator, verify whether this benchmark has the properties our method needs:

1. dev/test behavior is stable enough to generalize.
2. 8 persona agents produce meaningfully different outputs.
3. oracle is clearly stronger than single-agent and vote baselines.
4. agent reliability learned on dev transfers to test.
5. content/context features add real signal beyond agent output statistics.

## Planned Checks

### 00 Dataset Identity

Confirm whether the exact Social Agents Tweet Engagement dataset is available. If not, record CBC as a proxy only.

### 01 Distribution Shift

Check train/dev/test differences in label distribution, channel overlap, metadata time, text length, OCR/ASR/BLIP2 feature distribution, and simple baseline stability.

### 02 Agent Diversity

Run a small sample, e.g. 200 dev + 200 test, with 8 persona agents. Measure disagreement, vote entropy, label bias, confidence distribution, and reason diversity.

### 03 Oracle Gap

Compare single no-persona, best single persona, majority vote, confidence-weighted vote, repeated persona, real 8-persona oracle, and paper/SOTA numbers when available.

### 04 Reliability Transfer

Estimate per-agent and per-label reliability on dev, then compare with test using rank correlation, cosine similarity, and weighted Jaccard.

### 05 Selector Signal

Compare output-only, context-only, context+agent-output, and shuffled-context selector variants. This checks whether semantic context actually helps choose or fuse agents.

## Stop Criteria

Stop investing in this benchmark if:

- exact Social Agents data cannot be obtained and CBC oracle is not competitive;
- real 8-persona oracle is not better than repeated persona;
- dev/test reliability is unstable;
- context+agent-output selector does not beat output-only selector.
