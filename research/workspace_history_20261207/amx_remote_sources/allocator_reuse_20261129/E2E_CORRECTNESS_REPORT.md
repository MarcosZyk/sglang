# A3B 缓冲池修复后的端到端正确性（2026-11-29）

## 验证范围

在 `amx-a3b-bench` Docker 中，分别启动 **默认 allocator** 和 **模型构造阶段预留 955.7 MiB、逐层复用的缓冲池** 两个独立 SGLang 进程。两者使用相同的 A3B BF16 权重、GPU-flow CPU KDA operator、可复用 MoE workspace、AMX 后端、模型 revision、镜像和 serving 命令；区别只在大激活缓冲池。使用独立的无 profiler serving 插件测试真实生成。温度为 0，radix cache 关闭。

短文本为颜色问答及快速排序解释；长聊天输入通过模型 tokenizer 预先校准，约 **6.6K tokens**，超过 4096-token 的 prefill 分块阈值。另用固定输入 ID 执行 128-token 与 **6843-token** 两个 `/generate` 用例，各强制生成 64 tokens，检查完整 decode 序列。服务返回的 prompt/completion token 数分别等于 128/6843 和 64，`cached_tokens=0`。缓冲池 serving 插件对每次 EXTEND 检查不超过 4096 tokens；6843-token 用例成功，说明跨分块 prefill 路径已实际执行。

## 结果

| 用例 | 输出检查 | 默认 allocator 与缓冲池 |
| --- | --- | --- |
| 短问答 | 「红色」 | 文本、finish reason 完全一致 |
| 短解释 | 连贯解释分治和 **O(n log n)** | 文本、finish reason 完全一致 |
| 长文本取回 | 「蓝色彗星-731」 | 文本、finish reason 完全一致 |
| 长文本概括 | 「服务器执行流程：先处理输入，再逐个生成输出；实验代号是蓝色彗星-731。」 | 文本、finish reason 完全一致 |
| 固定 ID 短输入 | 128 输入 tokens，64 输出 tokens | **64/64 输出 token ID 完全一致** |
| 固定 ID 长输入 | 6843 输入 tokens，64 输出 tokens | **64/64 输出 token ID 完全一致** |

所有聊天用例均正常结束（`finish_reason=stop`），回复内容与指令相符，没有空回复、乱码或异常中断。多 token 输出和长输入均跑通，说明这次缓冲池修复没有破坏当前验证范围内的 prefill、chunked prefill 或 decode 数值结果。

## 边界和证据

这是 **单请求、确定性输出的功能正确性检查**，不代表并发压测或不同采样温度下的概率分布验证。长聊天输入长度为 tokenizer 预估，精确 token 数只对固定 ID 用例作接口断言。完整 12 条输出、64-token ID 列表、源码 SHA、模型 revision、命令和日志见 [原始 status](evidence/e2e_correctness_20261129T114640Z/status.json)；可复现脚本为 [run_e2e_correctness.py](run_e2e_correctness.py)。对照镜像 digest：`sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`，模型 revision：`e1df551a447157d4658b573f9a695d57658590e9`。
