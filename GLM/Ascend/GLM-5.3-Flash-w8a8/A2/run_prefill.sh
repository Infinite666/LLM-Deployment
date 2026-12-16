#!/usr/bin/env bash
set -e

python launch_online_dp.py \
    --template ./run_prefill_template.sh \
    --dp-size 1 \
    --tp-size 8 \
    --vllm-start-port 9081
