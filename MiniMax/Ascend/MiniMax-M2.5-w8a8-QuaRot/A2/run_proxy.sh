#!/usr/bin/env bash
set -e

# Configure these values for the current host.
: "${PREFILL_IP:?Set PREFILL_IP before running}"
: "${DECODE_IP:?Set DECODE_IP before running}"
: "${VLLM_ASCEND_DIR:?Set VLLM_ASCEND_DIR before running}"
PREFILL_PORT="${PREFILL_PORT:-7000}"
DECODE_PORT="${DECODE_PORT:-7100}"

cd "$VLLM_ASCEND_DIR"/examples/disaggregated_prefill_v1

python3 load_balance_proxy_server_example.py \
    --host 0.0.0.0 --port 8009 \
    --prefiller-hosts "$PREFILL_IP" \
    --prefiller-ports "$PREFILL_PORT" \
    --decoder-hosts "$DECODE_IP" \
    --decoder-ports "$DECODE_PORT"
