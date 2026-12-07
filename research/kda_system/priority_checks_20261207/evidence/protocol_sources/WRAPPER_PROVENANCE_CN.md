adjudication_v3 启动时使用 b836061535 的 run_isolated.sh；本文件从该 Git 提交重建，与本轮接手时读取的执行入口一致。此前 protocol runner 原文也保存在本目录。

之后增加的六长度 profile、MSR/PMU 与条件 cap 编排未作用于正在运行的 adjudication_v3 wrapper。后续每个新会话均在启动时将执行入口复制到 runner_wrapper.sh，并纳入无损归档；以会话快照为准。
