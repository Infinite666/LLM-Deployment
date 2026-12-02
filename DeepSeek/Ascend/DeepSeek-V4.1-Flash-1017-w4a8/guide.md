# DeepSeek\-V4\.1\-Flash 模型部署

## 模型权重

- DeepSeek\-V4\.1\-Flash\-1017\-w4a8

https://www\.modelscope\.cn/models/Eco\-Tech/DeepSeek\-V4\.1\-Flash\-1017\-w4a8

## 环境信息

- 2 × Atlas 800I A2 \(64GB × 8\)

- vllm\-ascend: v0\.30\.0

- CANN: 9\.2\.1

    - 版本配套：https://www\.hiascend\.com/document/detail/zh/CANNCommunityEdition/920/softwareinst/releasenote/9\.2\.1/release\-notes\.md

## 部署参数

**参考文档：**

https://docs\.vllm\.ai/projects/ascend/en/v0\.32\.0rc/tutorials/models/DeepSeek\-V4\.1\-Flash\.html\#52\-1p1d\-pd\-disaggregated\-deployment

Vllm\-ascend v0\.30\.0 版本官方部署文档中只有针对 4 机 A2 的 PD 分离配置推荐，推荐配置为 Prefill 节点跨机 DP4/TP4，Decode 节点跨机 DP8/TP2。两机先采取 v0\.32\.0rc 的推荐配置测试：

|**Role**|**TP**|**DP**|**CP**|**EP**|
|---|---|---|---|---|
|Prefill|1|2|4|8|
|Decode|1|8|1|8|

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
