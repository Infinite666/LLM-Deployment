#!/usr/bin/env bash
set -e

# Configure these values for the current host.
: "${LOCAL_IP:?Set LOCAL_IP before running}"

python launch_online_dp.py \
    --template ./run_prefill_template.sh \
    --dp-size 1 \
    --tp-size 1 \
    --pcp-size 8 \
    --vllm-start-port 9081
