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

**A5 单机实测通过。** 在 Ascend 950PR、CANN 9.2.1 和 `vllm-ascend:v0.30.0-a5` 镜像上，MiniMax-M2.5-w8a8-QuaRot 已通过以下两种模式的启动和推理验证。

| 部署模式 | 启动脚本 | 实测结果 |
|---|---|---|
| 无 UCM | `launch.sh` | 服务正常启动，推理成功 |
| UCM + ASUStore | `launch_with_ucm.sh` | 服务正常启动，推理成功 |

两种模式均在单节点上执行 Prefill 和 Decode，使用 TP8、DP1 和 Ascend W8A8 量化，关闭专家并行（EP），无需 EAGLE 权重或 PD Proxy。实测时关闭了 GMM SwiGLU 量化融合，并应用了下文的 BF16 补丁。启动脚本已包含融合开关，**BF16 补丁需在受影响的容器中单独应用**。

### 启动服务

进入 `A5_single_node` 目录后，不使用 UCM：

```Bash
export MODEL_PATH="<MODEL_PATH>"
bash launch.sh
```

**使用 UCM + ASUStore** 时，先按内网部署说明准备 UCM 和配置文件。

1. 安装与 A5 镜像兼容且支持 ASUStore 的 UCM。若没有匹配的预编译包，需从源码编译安装。
2. 无外网时，提前准备并离线安装所需的 Python 包和编译依赖。若从源码编译，在 UCM 的 CMake 配置阶段加入 `-DDOWNLOAD_DEPENDENCE=OFF`，关闭构建过程中的依赖自动下载。该开关不能替代离线安装依赖。
3. 使用内网提供的 YAML 配置，确认 ASUStore 后端和存储目录与部署环境一致。将 `UCM_CONFIG_FILE` 指向容器内可读的配置文件。启动脚本会启用 UCM patch 和前缀缓存。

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

### 追加参数与服务检查

两个入口都会将追加参数传给 `vllm serve`。例如，设置好上述模型和 UCM 路径后，可临时调整端口和上下文长度，并在当前 vLLM 版本支持时启用 MiniMax 推理解析器。

```Bash
SERVICE_PORT=8010 MAX_MODEL_LEN=32768 bash launch_with_ucm.sh \
    --reasoning-parser minimax_m2
```

使用自定义端口时，下面的健康检查也要使用相同端口。

服务默认监听 `0.0.0.0:8000`，模型名为 `minimax`。启动后可通过 `curl --fail http://127.0.0.1:8000/health` 和 `curl --fail http://127.0.0.1:8000/v1/models` 检查服务。验证外部缓存加载还需要检查 UCM 的命中和加载记录。

### 验证从 ASUStore 加载外部 KV 缓存

同一服务进程内重复发送相同长前缀请求时，只要对应的 KV 块仍在 NPU 的 HBM 中，就会优先命中本地缓存。仅凭重复请求变快，无法判断是否从 ASUStore 读取了数据。本次部署的 vLLM 0.30.0 默认未开放 `/reset_prefix_cache`，该路由属于[开发模式接口](https://docs.vllm.ai/en/v0.30.0/serving/online_serving/)。验证时按以下步骤重启服务。

1. 用 `bash launch_with_ucm.sh` 启动服务，确认启动日志中的后端为 ASUStore。发送一条包含多个完整 KV 块的新长前缀请求，保存原始请求体，等到 UCM 日志或指标显示外部缓存写入完成。
2. **停止并重启整个 vLLM 服务以清空 HBM 中的 KV 缓存，保留 ASUStore 的外部存储文件。** 重启时使用相同的模型、分词器、TP 配置、块大小和 UCM 存储路径。
3. 服务就绪后，首次使用该前缀时原样重放保存的请求。按请求 ID 核对 UCM 日志，预期本地命中为零（`hit hbm: 0`）、外部命中大于零（`hit external`），且有对应的 KV 加载完成记录。也可在无其他请求时核对加载字节数是否增加。

若只有 HBM 命中，或外部命中后没有完成加载，不能据此确认 ASUStore 缓存已被复用。排查时参见 [UCM 缓存命中与加载说明](https://ucm.readthedocs.io/en/latest/reference/troubleshooting/)。

### A5 排障记录：GroupedMatmulSwigluQuantWeightNZ 报 EZ1013

在 `vllm-ascend:v0.30.0-a5` 镜像中使用 TP8、关闭 EP 启动 MiniMax-M2.5-w8a8-QuaRot 时，遇到以下报错。

```text
RuntimeError: call aclnnGroupedMatmulSwigluQuantWeightNZ failed
Config_Error(EZ1013)
```

**判断依据**：如果后续日志还提示找不到算子的 JSON 配置或 `Failed to ParseDynamicKernels`，优先检查 CANN 算子包与 NPU 型号是否匹配，以及容器内 `ASCEND_OPP_PATH` 是否指向实际安装目录。仅凭错误码无法确认根因。参见 [950DT 同类问题 #19322](https://github.com/vllm-project/vllm-ascend/issues/19322)。

**950PR 实测有效。** 在 CANN 9.2.1 和 `vllm-ascend:v0.30.0-a5` 环境中，设置 `fusion_ops_gmmswigluquant=false` 后未再触发该算子的 EZ1013。配合下节的 BF16 补丁，服务可正常启动并完成推理。两种模式共用的 `A5_single_node/launch.sh` 已将该设置加入 `--additional-config`，保留 CPU 绑核和 TP8。

```json
{"enable_cpu_binding":true,"ascend_fusion_config":{"fusion_ops_gmmswigluquant":false}}
```

该开关让 [v0.30.0 的 W8A8 MoE 实现](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py#L380-L469) 绕过上述融合算子，可能增加显存占用或降低吞吐。

**验证方法**：重启服务，确认启动日志中未再出现该算子报错。服务就绪后，在容器内发送一次推理请求，确认响应中有 `choices[0].text` 且非空。若仍失败，请保留首次报错前后的完整日志、NPU 型号及 CANN 和算子包版本。

```Bash
curl --fail-with-body "http://127.0.0.1:${SERVICE_PORT:-8000}/v1/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"minimax","prompt":"1 + 1 =","max_tokens":16,"temperature":0}'
```

### 关闭融合后 Triton 编译 SwiGLU 时拒绝 BF16

本次 A5 部署在关闭融合算子以绕过 EZ1013 后，遇到 `Expected dtype ['fp16', 'fp32'] but got bf16`。堆栈确认 [W8A8 的 apply_gmm1_act_quant](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py#L447-L469) 进入了 `elif HAS_TRITON` 分支，调用 `swiglu_quant.py` 中的 `_swiglu_quant_kernel`。该环境的 Triton 后端只接受 FP16 或 FP32 的指数运算输入，`tl.sigmoid(x1)` 收到 BF16 后编译失败。

**仅在报错堆栈与上述路径一致时使用此补丁。** 保持 `fusion_ops_gmmswigluquant=false`，避免再次触发 EZ1013。无需把整个模型切换到 FP16。

[v0.30.0 的内核](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/ops/triton/activation/swiglu_quant.py#L42) 直接调用 `tl.sigmoid(x1)`。vLLM-Ascend 于 2026 年 10 月 26 日将 [PR #19519](https://github.com/vllm-project/vllm-ascend/pull/19519) 合入主分支（[提交 06aac45](https://github.com/vllm-project/vllm-ascend/commit/06aac4532fc338f4db85c4cc71a0d84074de5f15)）。本项目的 `patch_swiglu_bf16.py` 将这行修复回移到 v0.30.0，改用 `tl.sigmoid(x1.to(tl.float32))`，保留输出类型和 TP8 配置。

**本项目实机验证通过。** 在 950PR、CANN 9.2.1 和 `vllm-ascend:v0.30.0-a5` 环境中应用 `patch_swiglu_bf16.py` 后，SwiGLU 的 BF16 编译错误消失，MiniMax-M2.5 W8A8 服务可正常启动并完成推理。

上游在 Triton Ascend 3.6.0 环境中验证了该修复，A2 和 A5（950PR）各通过 116 项 SwiGLU 和 MoE 测试。上游 A5 测试使用 vLLM 0.31.0。

在容器的 `A5_single_node` 目录中，使用与 vLLM 相同的 Python 环境运行。先停止相关服务，确认打印的路径与堆栈一致。默认命令只检查文件。

```Bash
python3 patch_swiglu_bf16.py
```

确认匹配后再执行下列命令。补丁会修改该 Python 环境中所有服务共用的 vLLM-Ascend 源文件，并在同目录保留 `.pre-bf16-fix` 备份。启动脚本不会自动执行补丁。

```Bash
python3 patch_swiglu_bf16.py --apply
python3 patch_swiglu_bf16.py
```

第二条命令应显示 `FP32 sigmoid cast already present`。重新启动原服务并按上节发送推理请求，确认 EZ1013 和 BF16 编译错误都未再出现。若需回退，停止服务后执行 `python3 patch_swiglu_bf16.py --restore`，再重新启动。
