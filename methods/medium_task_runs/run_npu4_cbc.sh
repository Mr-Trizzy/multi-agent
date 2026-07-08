#!/usr/bin/env bash
set -euo pipefail

cd /data/liangjs/multi_agent_aggregate

ASCEND_RT_VISIBLE_DEVICES=4 bash methods/medium_task_runs/content_behavior_corpus/scripts/run_medium_outputs.sh
