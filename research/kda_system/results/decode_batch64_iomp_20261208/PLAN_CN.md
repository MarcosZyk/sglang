# 固定 64 核的 decode batch 扫描

状态：已完成。一次模型加载、五档、15 组直接配对、2835 个有效主 DECODE step；模型加载/预热/采样段 385.2 秒。数值、workspace、输入/输出、绑核、隔离和恢复通过，未删样本或重采样。结果见 [REPORT_CN.md](REPORT_CN.md)。按停止条件结束，未追加原因诊断。

只回答当前问题：CPU-native FuseRow1 相对 GPU-design CPU Base 的收益如何随 B=1/2/4/8/16 变化。固定 P64、H32/D128、L128/O64、TP1、BF16/FP32 state、S3 prefill，保持最新 iomp 常驻 worker、ACTIVE、显式逐核绑定。全部 SMT 兄弟及辅助服务核预留，前后严格清理/恢复。生产 native/runtime 不改，cost/task 诊断关闭。

同一次独立模型加载中，每个 batch 的 Base/FuseRow1 各两次预热，再各三组 A/C/A、每臂一次请求。每请求取 63 个 DECODE 步均值，首步 EXTEND 排除；不按 B 除 kernel batch latency。总计一次加载、20 个预热请求、45 个主请求，2835 个主 DECODE batch step。预计约 8–12 分钟，单组硬上限 1200 秒。

沿用 prompts_b16.json 前 B 条输入，逐 batch 核验相同输入/输出 token、实际 batch/步数、cache=0、worker mask、workspace/pool 增长为零。功能核验复用真实 B8 fixture，B1/2/4 从前 B 条切片，B16 构造两份真实 B8 数据和独立 state slots；仅检验任务覆盖与相同算术、output/state 逐位一致，不采性能、不重新加载模型，不产生重复 tensor capture。

只导出 kernel 表格、直接配对、原始记录、数值与恢复标识。完成五个 requested batch 后停止，不追加原因诊断或扩测；下一步深挖方向由用户看完结果后决定。
