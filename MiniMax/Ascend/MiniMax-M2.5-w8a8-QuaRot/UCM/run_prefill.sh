#!/usr/bin/env bash

# -----------------------------------------------------------------------------
# 自定义配置
# -----------------------------------------------------------------------------

export MODEL_PATH="/data/models/MiniMax-M2.5-w8a8-QuaRot"
export EAGLE_PATH="/data/models/MiniMax-M2.5-eagle-model-0318"

export PREFILL_IP=""
export DECODE_IP=""
export LOCAL_IP="$PREFILL_IP"
export NIC_NAME=""

: "${LOCAL_IP:?Set LOCAL_IP before running}"
: "${NIC_NAME:?Set NIC_NAME before running}"
: "${MODEL_PATH:?Set MODEL_PATH before running}"

SERVICE_PORT="${SERVICE_PORT:-7000}"
KV_PORT="${KV_PORT:-56900}"

# -----------------------------------------------------------------------------
# 1. 动态库和 Python 路径
# -----------------------------------------------------------------------------

# 昇腾算子库和本地动态库
export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/python/site-packages:/usr/local/lib:${LD_LIBRARY_PATH:-}"

# NIDS 库
export LD_LIBRARY_PATH="/path/to/NIDS/build:/path/to/NIDS/lib:${LD_LIBRARY_PATH:-}"
export LD_PRELOAD="/path/to/NIDS/lib/liblog_shim.so:$LD_PRELOAD"

# jemalloc
export LD_PRELOAD="/usr/lib/aarch64-linux-gnu/libjemalloc.so.2:$LD_PRELOAD"

# -----------------------------------------------------------------------------
# 2. NPU 设备与显存
# -----------------------------------------------------------------------------

export ASCEND_RT_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"
export ACL_OP_INIT_MODE=1
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"

# -----------------------------------------------------------------------------
# 3. 网络与 HCCL 通信
# -----------------------------------------------------------------------------

export HCCL_IF_IP="$LOCAL_IP"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["roce:device"]}'

# export HCCL_INTRA_PCIE_ENABLE=1
# export HCCL_INTRA_ROCE_ENABLE=0

# -----------------------------------------------------------------------------
# 4. HCCL 性能调优
# -----------------------------------------------------------------------------

export HCCL_BUFFSIZE=2048
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_RDMA_TIMEOUT=17

# -----------------------------------------------------------------------------
# 5. CPU 亲和性与线程数
# -----------------------------------------------------------------------------

export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# -----------------------------------------------------------------------------
# 6. 内核调度与内存管理
# -----------------------------------------------------------------------------

sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0
sysctl kernel.sched_migration_cost_ns=50000

# -----------------------------------------------------------------------------
# 7. vLLM-Ascend 推理优化
# -----------------------------------------------------------------------------

export TASK_QUEUE_ENABLE=1
export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
export PYTHONHASHSEED=0
# export VLLM_USE_V2_MODEL_RUNNER=1

# -----------------------------------------------------------------------------
# 8. 清除代理设置
# -----------------------------------------------------------------------------

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

# -----------------------------------------------------------------------------
# 9. 启动 Prefill 服务
# -----------------------------------------------------------------------------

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
    --max-num-seqs 128 \
    --max-model-len 196608 \
    --max-num-batched-tokens 32768 \
    --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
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
                        "UCM_CONFIG_FILE": "/path/to/unified-cache-management/examples/ucm_config_asu_nids.yaml"
                    }
                }
            ]
        }
    }' 2>&1 |
    tee "prefill_$(date +%Y%m%d_%H%M%S).log"
