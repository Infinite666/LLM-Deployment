# MiniMax\-M2\.5 模型部署

## 模型权重

- M2\.5 W8A8 quantized version

https://modelscope\.cn/models/Eco\-Tech/MiniMax\-M2\.5\-w8a8\-QuaRot

- M2\.5 speculative decoding head model

https://www\.modelscope\.cn/models/vllm\-ascend/MiniMax\-M2\.5\-eagle\-model\-0318

## 环境信息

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
