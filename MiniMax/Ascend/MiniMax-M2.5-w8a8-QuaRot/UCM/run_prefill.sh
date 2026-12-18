#!/usr/bin/env bash

# Configure these values for the current host.
: "${LOCAL_IP:?Set LOCAL_IP before running}"
: "${NIC_NAME:?Set NIC_NAME before running}"
: "${MODEL_PATH:?Set MODEL_PATH before running}"
: "${EAGLE_PATH:?Set EAGLE_PATH before running}"
: "${NIDS_PATH:?Set NIDS_PATH before running}"
: "${UCM_CONFIG_PATH:?Set UCM_CONFIG_PATH before running}"
SERVICE_PORT="${SERVICE_PORT:-7000}"
KV_PORT="${KV_PORT:-56900}"

# Shared library and Python paths
export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/python/site-packages:/usr/local/lib:${LD_LIBRARY_PATH:-}"

# NIDS libraries
export LD_LIBRARY_PATH="${NIDS_PATH}/build:${NIDS_PATH}/lib:${LD_LIBRARY_PATH:-}"
export LD_PRELOAD="${NIDS_PATH}/lib/liblog_shim.so:${LD_PRELOAD:-}"

# jemalloc
export LD_PRELOAD="/usr/lib/aarch64-linux-gnu/libjemalloc.so.2:$LD_PRELOAD"

# NPU devices and memory
export ASCEND_RT_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"
export ACL_OP_INIT_MODE=1
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"

# Networking and HCCL communication
export HCCL_IF_IP="$LOCAL_IP"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export GLOO_SOCKET_IFNAME="$NIC_NAME"

# HCCL performance tuning
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE="AIV"

# CPU affinity and thread count
export OMP_NUM_THREADS=1

# Kernel scheduling and memory management
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0
sysctl kernel.sched_migration_cost_ns=50000

# vLLM-Ascend inference optimizations
export TASK_QUEUE_ENABLE=1
export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
export PYTHONHASHSEED=0

# Clear proxy settings
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

vllm serve "$MODEL_PATH" \
    --host "$LOCAL_IP" \
    --port "$SERVICE_PORT" \
    --served-model-name minimax_m2.5 \
    --trust-remote-code \
    --tensor-parallel-size 8 \
    --data-parallel-size 1 \
    --enable-expert-parallel \
    --quantization ascend \
    --gpu-memory-utilization 0.85 \
    --max-num-seqs 256 \
    --max-model-len 196608 \
    --max-num-batched-tokens 32768 \
    --enforce-eager \
    --async-scheduling \
    --mm_processor_cache_type="shm" \
    --model-loader-extra-config '{"enable_multithread_load": true, "num_threads": 16}' \
    --additional-config '{"enable_cpu_binding": true}' \
    --kv-transfer-config '{
        "kv_connector": "MultiConnector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {
            "connectors": [
                {
                    "kv_connector": "MooncakeLayerwiseConnector",
                    "kv_role": "kv_producer",
                    "kv_port": '"$KV_PORT"',
                    "kv_connector_extra_config": {
                        "prefill": {
                            "dp_size": 1,
                            "tp_size": 8
                        },
                        "decode": {
                            "dp_size": 1,
                            "tp_size": 8
                        }
                    }
                },
                {
                    "kv_connector": "UCMConnector",
                    "kv_role": "kv_both",
                    "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                    "kv_connector_extra_config": {
                        "UCM_CONFIG_FILE": "'"${UCM_CONFIG_PATH}"'"
                    }
                }
            ]
        }
    }' 2>&1 |
    tee "prefill_$(date +%Y%m%d_%H%M%S).log"
