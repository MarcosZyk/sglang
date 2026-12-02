# 保存范围与复现前提

本次保存三步消融的代码、完整七指标、逐请求/逐层原始时钟、输出检查和A/A；同时保存缓冲复用修正、消费数据尺寸诊断、C/W与state I/O诊断、GPU/CPU pipeline来源核查及其源码与证据。

三步消融实测入口 build.py、run_serving.py、runtime_study.py、validate_replay.py、analyze.py 保持测量时的版本；证据中的SHA仍标识对应实测版本。新增 snapshot_build_inputs.py / restore_frozen_inputs.py 用于归档和校验依赖，不改变测量结论。

frozen_build_inputs/manifest.json 索引39份构建源码/receipt/Ninja配置及serving plan/payload，逐项保留SHA256。其.cache子目录是冻结的文本输入快照。generated/保留最终graph源码与原始构建receipt；旧core源码位于 ../intra_head_allocation_fix_20261202/legacy_core/。

代码仍是AMX服务器上的SGLang CPU研究overlay。复现需要已验证的Docker镜像、已安装的CPU SGLang/Torch与native baseline依赖、模型revision、捕获输入及CPU几何；不能仅在Mac checkout中运行。模型和真实layer1捕获输入继续位于AMX项目，捕获文件路径与SHA在回放记录中。

在checkout挂载为/workspace的Docker内，先执行：

```sh
python research/kda_system/three_step_ablation_20261202/restore_frozen_inputs.py --check-only
python research/kda_system/three_step_ablation_20261202/restore_frozen_inputs.py
```

restore只补齐缺失的文本依赖，存在但SHA不同的文件会报错；不替换已有的不同版本。native库必须在同一Docker baseline中构建；已存在的已验证库可直接用于重放。代码与.so的原始SHA、编译参数和fixture身份在manifest、receipts与原始status中。

缓冲复用构建入口为 ../intra_head_allocation_fix_20261202/patch_and_build.py；C/W构建为 ../state_io_cw_study_20261202/build.py；最终消融graph构建为本目录build.py。host编排脚本通过docker exec启动所有测试和统计，并持有pipeline lock、暂停/恢复amx-explore。

本轮仅B1/8192输入/32输出。各core对照未过最大A/A≤5%门槛，数字用于诊断；不能作为完整workload矩阵或实际GPU→CPU硬件加速。
