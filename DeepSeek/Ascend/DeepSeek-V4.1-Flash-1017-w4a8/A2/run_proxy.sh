#!/usr/bin/env bash
set -e

# Configure these values for the current host.
: "${PREFILL_IP:?Set PREFILL_IP before running}"
: "${DECODE_IP:?Set DECODE_IP before running}"
: "${VLLM_ASCEND_DIR:?Set VLLM_ASCEND_DIR before running}"

cd "$VLLM_ASCEND_DIR"/examples/disaggregated_prefill_v1

python3 load_balance_proxy_server_example.py \
    --host 0.0.0.0 --port 2999 \
    --prefiller-hosts "$PREFILL_IP" "$PREFILL_IP" \
    --prefiller-ports 7100 7101 \
    --decoder-hosts "$DECODE_IP" "$DECODE_IP" "$DECODE_IP" "$DECODE_IP" "$DECODE_IP" "$DECODE_IP" "$DECODE_IP" "$DECODE_IP" \
    --decoder-ports 7100 7101 7102 7103 7104 7105 7106 7107
