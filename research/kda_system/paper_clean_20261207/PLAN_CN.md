# 干净正文实验（EXP-1～EXP-5）
基于 GitHub review ffa112cee5，独立分支；不覆盖旧实现/旧结果。
所有运行/编译/统计在 amx-a3b-bench Docker。
流程：数值/worker/workspace审计 → Stage0 去噪 → private/shared裁决 → 直接配对消融/长度扫描 → decode → 核扩展 → 分解与论文汇总。
主协议：ACTIVE，balanced round-robin 物理核，P线程上限，3独立加载 × 5 A/C/A pairs × 3连续请求/arm（臂内中位数）。保留全部样本，不合成配对比值。失败噪声门槛明确标为诊断。
统一公共工程：FP32 conv、MoE workspace、activation pool、正确Base decode；两端相同。
指标：recurrence kernel、完整KDA operator、inclusive layer1、model.forward、TTFT。trace写盘在model计时后。
正确性：token逐位一致，数值/状态bitwise或NRMS阈值，真实EXTEND/DECODE几何，零稳态workspace扩容/pool miss。
最终 publication_check 必须逐项判断，不将缺测项目默认通过。仅正文五包，无附录实验。
