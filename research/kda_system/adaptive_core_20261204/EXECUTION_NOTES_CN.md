# 执行记录

- 初次 build 的原生编译成功，receipt 写入失败：Torch load 返回 str 路径，sha helper 调用了 Path.read_bytes。改为 Path(p).read_bytes 后写入成功；没有重建或覆盖旧库。
- 初次边界验证在空序列的 affinity 断言失败：空调用直接返回零 metrics。断言修正后四档全部完成，数值均逐位一致。
- 第一次完整数值验证结束时，正在执行的 host wrapper 因更新文件发生额外 shell 解析错误。Python 验证已完成并写入 complete=true；wrapper 在后续运行前固定，后续 campaign 均正常退出并恢复 amx-explore。
- 补充 team screen 首次 launcher 错误启动了 benchmark.py 子进程。错误运行的一个80核JSON保留为 failed_team_launcher_c80_seed10.json，不作为team候选数据；原 screen_c80_seed10.json 从首次筛选留存副本恢复。launcher 改为 Path(__file__).resolve() 后重新完成全部 team screen。这是启动失败记录，不是按性能筛样本。
- 首次 screen 的脚本 SHA 对应提交31ea4a0324，原文保存为 source_history/screen_v1_benchmark.py；入口修正在cf368788be。最终验证分别校验这些版本。
- 所有构建、测试、时延测量、统计均在 amx-a3b-bench Docker。普通时延与profiling分开；每档核数使用独立进程和固定物理CPU places。host wrapper 持有 pipeline flock，并保存/恢复 amx-explore 的暂停状态。
- 原工作目录和主研究分支保留；新源码、namespace、build缓存和reports隔离。旧S3和graph库以SHA校验；默认serving路由未改动。
