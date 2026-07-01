# TAXI-PRO MVP Summary

## What Was Tested

This MVP did not use Qwen or eight persona agents. It used structured features from TAXI-PRO JSON:

- recent event types
- recent time intervals
- region/action parsed from `image_path`
- source area parsed from text
- passengers and trip distance parsed from text

Weak agents:

- global prior
- transition agent
- region/action agent
- area agent
- last-type agent

Aggregation:

- majority vote
- EM/confusion-style reliability fusion
- linear softmax classifier
- ridge regression for time interval

## Key Interpretation

TAXI-PRO is clearly more learnable than DanmakuTPP:

- dev/test behavior is stable
- EM reliability improves type prediction strongly
- oracle remains meaningfully above learned methods
- time prediction has a stable regression signal

This makes TAXI-PRO a better main benchmark for multi-agent reliability aggregation.

## Data Status

The current data copy contains both JSON files and extracted map image patches. JSON `image_path` values are directly resolvable relative to `benchmarks/taxipro`.
