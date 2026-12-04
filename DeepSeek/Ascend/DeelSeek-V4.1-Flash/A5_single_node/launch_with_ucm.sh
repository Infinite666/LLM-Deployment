#!/usr/bin/env bash

# Replace <YOUR_MODEL_PATH> with the actual path
# Replace <YOUR_UCM_PATH> with the actual path
MODEL_PATH="<YOUR_MODEL_PATH>"

export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export HCCL_BUFFSIZE=1600
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_EXEC_TIMEOUT=3600
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

vllm serve "$MODEL_PATH" \
    --host 0.0.0.0 \
    --port 8000 \
    --served-model-name dsv41 \
    --data-parallel-size 8 \
    --tensor-parallel-size 1 \
    --enable-expert-parallel \
    --max-model-len 1048576 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 64 \
    --gpu-memory-utilization 0.90 \
    --block-size 128 \
    --quantization deepseek_v4_fp8 \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
    --tokenizer-mode deepseek_v41 \
    --tool-call-parser deepseek_v41 \
    --reasoning-parser deepseek_v41 \
    --enable-auto-tool-choice \
    --trust-remote-code \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --speculative-config '{"method":"dspark","num_speculative_tokens":5}' \
    --additional-config '{
        "multistream_overlap_shared_expert": true,
        "combine_quant_mode": 4
    }' \
    --kv-transfer-config '{
        "kv_connector": "UCMConnector",
        "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "UCM_CONFIG_FILE": "<YOUR_UCM_PATH>/examples/ucm_config_asu.yaml"
        }
    }'
