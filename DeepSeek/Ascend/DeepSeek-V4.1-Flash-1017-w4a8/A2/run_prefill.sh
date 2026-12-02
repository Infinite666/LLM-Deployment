#!/usr/bin/env bash
set -e

# Configure these values for the current host.
: "${LOCAL_IP:?Set LOCAL_IP before running}"

python launch_online_dp.py \
    --template ./run_prefill_dp_template.sh \
    --dp-size 2 \
    --tp-size 1 \
    --pcp-size 4 \
    --dp-size-local 2 \
    --dp-rank-start 0 \
    --dp-address "$LOCAL_IP" \
    --dp-rpc-port 12321 \
    --vllm-start-port 7100
