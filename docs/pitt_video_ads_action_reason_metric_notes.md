# Pitt Video Ads Action/Reason Metric Notes

Date: 2026-07-06

## Key Finding

For Pitt / Hussain video advertisement Action and Reason, recent papers do not evaluate open-ended generation with exact string match.

The common comparable protocol is retrieval accuracy:

- For each video and task, build a 30-option candidate set.
- The set contains 1 ground-truth action or reason statement and 29 random distractor statements.
- The model chooses which option is the ground truth.
- Metric is top-1 accuracy.

This is the protocol used by Video4096 / "A Video Is Worth 4096 Tokens" and followed by LCBM / Behavior-LLaVA. SocialAgent reports Behavioral Attribute Classification accuracy in the same table/format.

## Dataset Format

The Pitt video ads release has:

- Topic: cleaned majority-vote class id, 38 classes.
- Emotion/Sentiment: cleaned majority-vote class id, 30 classes, plus clubbed emotion variants in later papers.
- Action: raw free-form answers to "What should I do?"
- Reason: raw free-form answers to "Why should I do it?"

The Pitt readme explicitly says QA Action/Reason are unprocessed free-form sentences.

## Practical Implication

Do not run Action/Reason as normal classification unless we first construct candidate sets.

Two valid tracks:

1. Retrieval track for comparable numbers:
   use 1 ground-truth sentence + 29 random negative sentences, report top-1 accuracy.

2. Generation track for additional analysis:
   generate action/reason and evaluate with BLEU/ROUGE/METEOR/CIDEr or semantic similarity. This is not directly comparable to SocialAgent Table 9 Action/Reason accuracy.

## Relevant Reported Numbers

Video4096 / Behavior-LLaVA style table reports:

- Random: Action 3.34, Reason 3.34, matching 30-way retrieval.
- Video4096 GPT-3.5 story + GPT-3.5 classifier: Action 66.27, Reason 59.59.
- Behavior-LLaVA zero-shot with video + GPT-3.5 story: Action 67.10, Reason 79.18.
- Behavior-LLaVA finetuned with video + GPT-3.5 story: Action 80.44, Reason 81.67.
- SocialAgent GPT-4o + GPT-4o story: Action 92.30, Reason 85.71.
