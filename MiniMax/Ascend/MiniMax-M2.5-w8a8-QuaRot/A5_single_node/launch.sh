#!/usr/bin/env bash
set -e

: "${MODEL_PATH:?Set MODEL_PATH before running}"

export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export HCCL_BUFFSIZE=1600
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_EXEC_TIMEOUT=3600
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

exec vllm serve "$MODEL_PATH" \
    --host 0.0.0.0 \
    --port "${SERVICE_PORT:-8000}" \
    --served-model-name minimax \
    --data-parallel-size 1 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --max-model-len "${MAX_MODEL_LEN:-196608}" \
    --max-num-batched-tokens "${MAX_BATCHED_TOKENS:-16384}" \
    --max-num-seqs "${MAX_NUM_SEQS:-16}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.85}" \
    --block-size 128 \
    --quantization ascend \
    --trust-remote-code \
    --enforce-eager \
    --additional-config '{"enable_cpu_binding":true}' \
    "$@"
