# 干净正文实验（EXP-1～EXP-5）
基于 GitHub review ffa112cee5，独立分支；不覆盖旧实现/旧结果。
所有运行/编译/统计在 amx-a3b-bench Docker。
流程：数值/worker/workspace审计 → Stage0 去噪 → private/shared裁决 → 直接配对消融/长度扫描 → decode → 核扩展 → 分解与论文汇总。
主协议：ACTIVE，balanced round-robin 物理核，P线程上限，3独立加载 × 5 A/C/A pairs × 5连续请求/arm（臂内中位数）。保留全部样本，不合成配对比值。失败噪声门槛明确标为诊断。
统一公共工程：FP32 conv、MoE workspace、activation pool、正确Base decode；两端相同。
指标：recurrence kernel、完整KDA operator、inclusive layer1、model.forward、TTFT。trace写盘在model计时后。
正确性：token逐位一致，数值/状态bitwise或NRMS阈值，真实EXTEND/DECODE几何，零稳态workspace扩容/pool miss。
最终 publication_check 必须逐项判断，不将缺测项目默认通过。仅正文五包，无附录实验。

当前状态：grow-only 修复后的六长度数值、大小形状切换复用，以及 32K/1K 全模型零扩容功能验证通过。此前 32/48/80 核数值、五 batch decode 64 步、V7 分解与真实分层插桩证据保留各自原版本。Stage0 v5/v6 未通过；宿主 SMT 兄弟仍在线且共享。正式 EXP-1～5 时延矩阵等待可验证的静默测量时段及新的三加载 Stage0，见 evidence/REPORT_CN.md 与 HOST_ISOLATION_CN.md。
后续 campaign 必须提供 --stage0-root，且 gate 的 native receipt 和 serving 源码 SHA 与当前版本一致。validation_only 功能冒烟不能生成正式时延统计。
