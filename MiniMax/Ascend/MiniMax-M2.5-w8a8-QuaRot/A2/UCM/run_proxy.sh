#!/usr/bin/env bash
set -e

# Backend addresses and ports
: "${PREFILL_IP:?Set PREFILL_IP before running}"
: "${DECODE_IP:?Set DECODE_IP before running}"
: "${PREFILL_PORT:?Set PREFILL_PORT before running}"
: "${DECODE_PORT:?Set DECODE_PORT before running}"

# Proxy listening address and port
: "${PROXY_HOST:?Set PROXY_HOST before running}"
: "${PROXY_PORT:?Set PROXY_PORT before running}"

VLLM_ASCEND_DIR="${VLLM_ASCEND_DIR:-/vllm-workspace/vllm-ascend}"
cd -- "$VLLM_ASCEND_DIR/examples/disaggregated_prefill_v1"

exec python3 load_balance_proxy_layerwise_server_example.py \
    --host "$PROXY_HOST" \
    --port "$PROXY_PORT" \
    --prefiller-hosts "$PREFILL_IP" \
    --prefiller-ports "$PREFILL_PORT" \
    --decoder-hosts "$DECODE_IP" \
    --decoder-ports "$DECODE_PORT"
