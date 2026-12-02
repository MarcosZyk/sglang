# Decode 研究源码与证据归档

本轮已拉取方案文档提交 `4b6ed99845`，在 `research/amx-kda-graph-ab-20261130` 上保存新的decode研究。AMX服务器的项目目录是源码快照，没有Git；Git提交在Mac的sglang checkout完成。原有prefill与head研究的工作树修改保留，本轮只提交decode目录及研究索引。

## 实现与有效范围

`decode.cpp` 提供三个阶段的干净Base、相同BV32网格的Row/Alg消融、whole-head Fuse和B1/RV64同步对照。主候选FuseRow1保留conv/core两处BF16边界及更新后的state readout。热调用复用caller张量，worker scratch为固定栈数组；Torch/C10 metadata可能仍有普通malloc。

这是显式opt-in的同步A3B CPU研究adapter，H32/D128、B1..16、4-tap SiLU conv、BF16投影、FP32 recurrent state。未修改无插件生产默认路径。返回output别名caller buffer，下一次覆盖前须消费/复制。whole-head模式不提供全局qkv/core中间buffer的有效输出。

## 已保存证据

- [REPORT_CN.md](evidence/REPORT_CN.md)：冷缓存消融、七指标及独立detail诊断；完整decode算子另列，融合recurrence正式计时N/A。
- `validation_31/32/33.json`：687条主比较及FP64算术oracle，显式Torch BF16转换。double转BF16内部经过FP32，极靠近midpoint时会双重舍入。
- `legacy_chain_31/32/33.json`：60组连续32步旧实现对照；58组通过严格state NRMS<1e-5。两组safe/FP32 history失败完整保留。
- `legacy_rounding_diagnostic.json`：seed31/B16卷积舍入定位；仅统一conv BF16输入后旧递推与Base的32步最大state NRMS为1.5859e-8。
- `cold_*.json`、`cold_active_*.json`：六个独立进程、2484组A/C/A；两种等待策略分别汇总，最大A/A均未通过5%门槛。Legacy内部小常量缓存未全部显式刷冷，仅作历史工程诊断。
- `serving/main_*/`：三次模型加载、108主cohort、783请求，逐请求32输出IDs、实际31次纯batch decode、原始layer trace、server日志、控制文件。warmup/detail/pilot不计入主收益。
- `implementation_audit.json`、`decode_disassembly.txt`：4×32热调用无Torch张量分配事件；双行微内核无live-state ZMM栈spill。
- `pre_kq_cleanup/`：旧版本的独立存档，与最终47ed源码的正式矩阵分开。
- [publication_check.json](evidence/publication_check.json)：Docker内核对source/binary、三次实际执行几何、token parity、steady workspace、原始trace与指标的一致性。
- [evidence_manifest.json](evidence/evidence_manifest.json)：全部证据的SHA256及字节数；不包含它自身。

所有性能值均按实际A/A标记。约1.33–1.44×算子改善仅作诊断，E2E约0–1%的变化未证明稳定收益；没有PMU DRAM byte或跨OS NUMA node计量。

## 冻结依赖

最终source SHA256：

```text
decode.cpp  47ed0334a4a74f4767a7f182344d8c765936b929874e8263fe8255e884b45114
binary      348d340afe4f65427431163e34af3e80ad483fccb15b2afa36a3e68ffba6faf0
build.py    094b18baa74c0f4fd1a2797f3938f05e26840707cd8507fa3a1c474dee843c8b
```

编译参数为 `-O3 -march=native -DCPU_CAPABILITY_AVX512 -fopenmp -ffp-contract=off`；Torch 2.14.0+cpu；Docker image `sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`。模型revision、启动命令、installed SGLang source SHA和依赖binary SHA见status/publication receipt。installed package与Git中的python源版本不同，不能替换成checkout wheel后沿用数据。

`evidence/frozen_inputs/`保存实际plan、128 input IDs、native receipt和依赖Python路由。原始payload的SHA保存在publication receipt。此前prefill/MoE/pool的构建输入已在同仓库[前一轮发布材料](../three_step_ablation_20261202/PUBLICATION_CN.md)归档；本轮不提交compiled .so、模型、tensor dump或pycache。重新构建的binary hash可能随编译器环境变化，应重新验证。

## 复现

服务器项目挂载在Docker的 `/workspace`。项目程序、构建、测试、分析全部在Docker执行，host脚本仅持pipeline lock与暂停/恢复amx-explore。

```sh
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench python research/kda_system/decode_custom_20261202/build.py
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench python research/kda_system/decode_custom_20261202/prepare_runtime.py
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench python research/kda_system/decode_custom_20261202/validate.py --seed 31
```

同样执行seed32/33。host在服务器项目目录依次执行 `bash research/kda_system/decode_custom_20261202/run_cold_host.sh`、`run_active_host.sh`、`run_main_host.sh`；需要保留旧对照的严格失败记录时执行 `run_legacy_validation_host.sh`，其默认运行三个种子并保留非零退出码。不要将这些过程并行测量。

最后在Docker执行 `analyze.py`、`write_report.py`、`publication_check.py`。原始实验目录按日期生成；再次跑完整主矩阵应使用新的证据目录或单独聚合清单，避免把额外模型加载与本轮三次结果混合。
