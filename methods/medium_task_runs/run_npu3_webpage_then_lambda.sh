#!/usr/bin/env bash
set -euo pipefail

cd /data/liangjs/multi_agent_aggregate

ASCEND_RT_VISIBLE_DEVICES=3 bash methods/medium_task_runs/webpage_likability/scripts/run_medium_outputs.sh
ASCEND_RT_VISIBLE_DEVICES=3 bash methods/medium_task_runs/lambda_ad_memorability/scripts/run_medium_outputs.sh
