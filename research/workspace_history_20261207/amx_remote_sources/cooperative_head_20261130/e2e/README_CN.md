# A3B 双核 KDA：端到端生成正确性

## 接入边界

这是隔离的 SGLang 功能测试，不改变默认 serving 路由。测试从现有 `gpu_graph_ab_v2` 完整 C++ KDA operator 派生出第三个 core variant：长度超过 16 的 prefill 使用 `kda_cache_team::prefill`（C32、pv2、team W8）；短 prefill 和 decode 沿用现有 AMX core。短卷积、gate/β、gated RMSNorm、输入/输出投影、MoE 和 activation pool 沿用同一条真实 A3B serving 路径。

为使原 AMX 库和协作库能在同一进程加载，测试专用的 team binary 仅去掉了重复的 `kda_cache_vecnorm` 算子注册；计算代码仍是 SHA256 `fb7153e496bbc77aafdbebc897ee7d60792aa42732fb73218c2d75eb576d9b47` 的 `cooperative_head.inc`。完整 operator 的五组预检中，输出、短卷积 state 和 KDA state 均与现有 AMX 路径逐位一致，包括 decode。

## 实际生成结果

在 `amx-a3b-bench` Docker 中，用 Kimi-Linear-48B-A3B-Instruct 做温度 0 的真实 SGLang 生成。每个用例各跑一次现有 AMX 和双核候选：

| 用例 | 输入 | 双核候选生成内容 | 与现有 AMX 路径 |
|---|---:|---|---|
| 杯子颜色 | 21 tokens | 红色 | 文本相同 |
| 快速排序解释 | 22 tokens | 正确解释分治，给出平均复杂度 O(n log n) | 文本相同 |
| 长文末尾代号 | 4096 + 2538 tokens | 蓝色彗星-731 | 文本相同 |
| 长文总结 | 4096 + 2542 tokens | 服务器先处理输入、再逐个生成输出；代号为蓝色彗星-731 | 文本相同 |
| 固定 token 输入 | 128 tokens，生成 32 tokens | 连贯的英文记录续写 | 32/32 output IDs 与解码文本相同 |
| 固定长 token 输入 | 4096 + 2747 tokens，生成 64 tokens | 连贯的英文部署记录续写 | 64/64 output IDs 与解码文本相同 |

四个 chat 用例的完整 `content`、`reasoning` 和停止原因两路相同；两个固定输入的全部 output IDs 及解码文本相同。六个用例的路由记录共包含 **180 次双核 prefill 完整 operator 调用**，覆盖每个 prefill chunk 的 20 个 KDA layer；长输入由 SGLang 按 4096 tokens 分块。decode 在两路都执行原有 AMX core。直接按固定 token 前缀续写的 128-token 用例从半句开始，且两项固定输入都按 `ignore_eos=True` 截至 token 上限，因此末句可能不完整；自然语言问答用例正常结束，内容符合问题。

这轮检查的是 **生成内容与基线一致且没有明显语义错误**；未测新方案的 serving 收益，也没有把双核候选设为默认路径。结果只覆盖 A3B、单请求、温度 0 和这些输入。

## 复现与证据

在 AMX 主机项目目录运行 `bash research/kda_system/cooperative_head_20261130/e2e/run_host.sh`。脚本持有 pipeline lock、使用 Docker，结束后恢复 `amx-explore`。原始输出见 [生成状态](evidence/generation_status.json)、[完整 operator 预检](evidence/graph_validation.json)、[路由记录](evidence/core_route.jsonl)、[team binary 构建记录](evidence/team_only_receipt.json) 和 [graph binary 构建记录](evidence/graph_receipt.json)。主机原始日志位于 `/home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research/reports/kda_system/cooperative_head_20261130/e2e/generation_20261201T010849Z`。
