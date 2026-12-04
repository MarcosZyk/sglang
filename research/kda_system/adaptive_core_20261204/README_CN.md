# AMX KDA 按核数预算的调度探索

独立分支 research/amx-kda-adaptive-core-20261204，基准28aab5b196；原研究分支、默认serving路由、冻结库和旧实验保留。

结果、统计口径、限制与全部候选见 [evidence/REPORT_CN.md](evidence/REPORT_CN.md)。原始普通调用和profile样本、数值验证、核绑定和SHA均在evidence。设计见 [PLAN_CN.md](PLAN_CN.md)，执行中修正的启动问题见 [EXECUTION_NOTES_CN.md](EXECUTION_NOTES_CN.md)。

按设计、kernel实现、配对实验、共享preparation方案、启动修正、独立确认和graph入口、最终证据分开commit。primary源码为adaptive_core.inc、shared_team.inc和三个build脚本；generated*为编译源码和receipt。so保留在服务器独立build目录，未加入Git。

所有程序在AMX Docker运行。服务器项目 /home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research，容器路径 /workspace，容器 amx-a3b-bench。run_host.sh保持pipeline锁并保存/恢复amx-explore暂停状态。benchmark.py和benchmark_team.py筛选种子10/11/12；select_final.py冻结选择；benchmark_final.py确认种子20/21/22；graph_benchmark.py额外种子30/31/32。analyze.py、render_report.py、verify_evidence.py在Docker生成统计与报告。

固定B1/T16384/H32/D128、C32/W8，按实际P预算分配value行并在固定worker团队中分担preparation。其他长度和shape通过数值验证，性能选型限于本轮负载。
