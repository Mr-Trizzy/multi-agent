# Pitt Video Ads Behavioral Attribute Experiments

## Tasks

- `topic`: 38-way classification from cleaned majority-vote labels.
- `emotion`: 30-way classification from cleaned majority-vote labels.
- `action`: 30-way retrieval from raw QA Action statements.
- `reason`: 30-way retrieval from raw QA Reason statements.

## Action / Reason Retrieval Protocol

This follows the Video4096 / LCBM / Behavior-LLaVA style evaluation:

1. Pick one ground-truth action or reason statement for a video.
2. Sample 29 random statements from other videos as distractors.
3. Shuffle the 30 options.
4. Each persona agent chooses one `option_id`.
5. Evaluate top-1 retrieval accuracy.

The scripts use deterministic sampling, so the same `task/split/seed/video/qa_index` always gets the same candidate set.

For medium experiments, `QA_PER_VIDEO=first` keeps one QA target per video. For fuller reproduction, use `QA_PER_VIDEO=all` to expand all human QA statements.

## Main Scripts

- Topic/Emotion generation:
  `experiments/run_prepare_topic_emotion_medium.sh`
- Action/Reason generation:
  `experiments/run_action_reason_medium.sh`
- Qwen story + story-only Action/Reason generation:
  `experiments/run_story_action_reason_medium.sh`
- Queue story/action/reason after Topic/Emotion finishes:
  `experiments/run_story_action_reason_medium_after_topic_emotion.sh`
- Story generation:
  `scripts/run_pitt_video_ads_story_hf.py`
- Classification inference:
  `scripts/run_pitt_video_ads_classification_hf.py`
- Retrieval inference:
  `scripts/run_pitt_video_ads_retrieval_hf.py`
- Classification evaluation:
  `scripts/eval_pitt_video_ads_classification.py`
- Retrieval evaluation:
  `scripts/eval_pitt_video_ads_retrieval.py`
