# MiniMax\-M2\.5 模型部署

## 模型权重

- M2\.5 W8A8 quantized version

https://modelscope\.cn/models/Eco\-Tech/MiniMax\-M2\.5\-w8a8\-QuaRot

- M2\.5 speculative decoding head model

https://www\.modelscope\.cn/models/vllm\-ascend/MiniMax\-M2\.5\-eagle\-model\-0318

## 环境信息

### A2 双机 PD 分离

- 2 × Atlas 800I A2 \(64GB × 8\)

- vllm\-ascend: v0\.30\.0

- CANN: 9\.2\.1

    - 版本配套：https://www\.hiascend\.com/document/detail/zh/CANNCommunityEdition/920/softwareinst/releasenote/9\.2\.1/release\-notes\.md

## 部署参数

**参考文档：**

https://docs\.vllm\.ai/projects/ascend/en/v0\.23\.0/tutorials/models/MiniMax\-M2\.html\#multi\-node\-pd\-separation\-deployment

Vllm\-ascend v0\.30\.0 版本官方部署文档中不再维护 MiniMax\-M2\.5 系列模型，旧版本 v0\.23\.0 中仅有 2 机 A3 的 PD 分离配置，推荐配置为 Prefill 节点 DP2/TP8，Decode 节点跨机 DP2/TP8。2 机 A2 采取 DP1 的配置：

|**Role**|**TP**|**EP**|
|---|---|---|
|Prefill|8|8|
|Decode|8|8|

- Prefill 节点部署：

```Bash
export MODEL_PATH="<MODEL_PATH>"
export LOCAL_IP="<CURRENT_NODE_IP>"
export NIC_NAME="<CURRENT_NODE_NIC>"

bash run_prefill.sh
```

- Decode 节点部署：

```Bash
export MODEL_PATH="<MODEL_PATH>"
export EAGLE_PATH="<EAGLE_PATH>"
export LOCAL_IP="<CURRENT_NODE_IP>"
export NIC_NAME="<CURRENT_NODE_NIC>"

bash run_decode.sh
```

- Proxy 部署：

```Bash
export PREFILL_IP="<PREFILL_IP>"
export DECODE_IP="<DECODE_IP>"
export VLLM_ASCEND_DIR="<VLLM_ASCEND_DIR>"

bash run_proxy.sh
```

## A5 单机部署

以下脚本在单节点上同时执行 Prefill 和 Decode，无需 EAGLE 权重或 PD Proxy。普通模式和 UCM 模式均使用 TP8 和 Ascend W8A8 量化，默认关闭专家并行（EP）。参数参考本项目的 MiniMax A2 配置及 DeepSeek A5 单机配置，**尚未在 A5 上验证**。请确认安装的 CANN、vLLM 和 vLLM-Ascend 版本支持 A5、该权重及所选参数，并根据显存和业务需求调整上下文长度、并发数等配置。

进入 `A5_single_node` 目录后，不使用 UCM：

```Bash
export MODEL_PATH="<MODEL_PATH>"
bash launch.sh
```

使用 UCM：

```Bash
export MODEL_PATH="<MODEL_PATH>"
export UCM_CONFIG_FILE="<UCM_CONFIG_FILE>"
bash launch_with_ucm.sh
```

两个入口都支持以下环境变量，未设置或值为空时使用默认值。

| 环境变量 | vLLM 参数 | 默认值 |
|---|---|---|
| `SERVICE_PORT` | `--port` | 8000 |
| `MAX_MODEL_LEN` | `--max-model-len` | 196608 |
| `MAX_BATCHED_TOKENS` | `--max-num-batched-tokens` | 16384 |
| `MAX_NUM_SEQS` | `--max-num-seqs` | 16 |
| `GPU_MEMORY_UTILIZATION` | `--gpu-memory-utilization` | 0.85 |
| `SEED` | `--seed` | 1024 |
| `LOAD_THREADS` | `--model-loader-extra-config` 中的 `num_threads` | 16 |
| `EXECUTION_MODE` | `--enforce-eager` 或 `--compilation-config` | `EAGER` |

默认使用 16 个线程加载权重。设置 `LOAD_THREADS=0` 可恢复框架默认加载方式。多线程加载使用默认的 lazy 策略，若需指定其他 safetensors 加载策略，请先设置 `LOAD_THREADS=0`。

默认使用 Eager 模式。基础推理跑通后，可用以下命令单独测试解码图模式。普通模式和 UCM 模式都保持 TP8、DP1，不启用 FlashComm1 或 EAGLE3，无需额外下载草稿模型。

```Bash
EXECUTION_MODE=FULL_DECODE_ONLY bash launch.sh
```

两个入口都会将追加参数传给 `vllm serve`。例如，设置好上述模型和 UCM 路径后，可临时调整端口和上下文长度，并在当前 vLLM 版本支持时启用 MiniMax 推理解析器。

```Bash
SERVICE_PORT=8010 MAX_MODEL_LEN=32768 bash launch_with_ucm.sh \
    --reasoning-parser minimax_m2
```

使用自定义端口时，下面的健康检查也要使用相同端口。

UCM 方式需要预先安装与 vLLM、vLLM-Ascend 和 A5 兼容的 UCM，并准备可读的 UCM YAML 配置及其存储后端。脚本启用 UCM patch 和前缀缓存；配置格式和环境要求参见 [UCM MiniMax 部署指南](https://ucm.readthedocs.io/en/v0.10.0/user-guide/model-tour/minimax/)。该指南的示例针对 M2.7 和 A2，不能视为本配置已验证。

服务默认监听 `0.0.0.0:8000`，模型名为 `minimax`。启动后可通过 `curl --fail http://127.0.0.1:8000/health` 和 `curl --fail http://127.0.0.1:8000/v1/models` 检查服务。这些检查不能证明 UCM 缓存生效；请按照 [UCM 缓存验证指南](https://ucm.readthedocs.io/en/v0.10.0/user-guide/observability/verify-cache/)检查外部缓存命中与加载。
