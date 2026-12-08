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

case "${EXECUTION_MODE:-EAGER}" in
    EAGER) execution_args=(--enforce-eager) ;;
    FULL_DECODE_ONLY) execution_args=(--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}') ;;
    *) echo "EXECUTION_MODE must be EAGER or FULL_DECODE_ONLY" >&2; exit 1 ;;
esac

load_threads="${LOAD_THREADS:-16}"
loader_args=()
if [[ "$load_threads" =~ ^[1-9][0-9]*$ ]]; then
    loader_args=(--model-loader-extra-config "{\"enable_multithread_load\":true,\"num_threads\":$load_threads}")
elif [[ "$load_threads" != 0 ]]; then
    echo "LOAD_THREADS must be a positive integer or 0 to disable multithreaded loading" >&2
    exit 1
fi

exec vllm serve "$MODEL_PATH" \
    --host 0.0.0.0 \
    --port "${SERVICE_PORT:-8000}" \
    --served-model-name minimax \
    --data-parallel-size 1 \
    --tensor-parallel-size 8 \
    --seed "${SEED:-1024}" \
    --max-model-len "${MAX_MODEL_LEN:-196608}" \
    --max-num-batched-tokens "${MAX_BATCHED_TOKENS:-16384}" \
    --max-num-seqs "${MAX_NUM_SEQS:-16}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.85}" \
    --block-size 128 \
    --quantization ascend \
    --trust-remote-code \
    "${execution_args[@]}" \
    "${loader_args[@]}" \
    --additional-config '{"enable_cpu_binding":true,"ascend_fusion_config":{"fusion_ops_gmmswigluquant":false}}' \
    "$@"
