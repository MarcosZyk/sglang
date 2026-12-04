# 按核数预算分配KDA任务的隔离探索

基准提交：28aab5b196。独立分支：research/amx-kda-adaptive-core-20261204；独立worktree、源码目录、Torch namespace、构建缓存、reports目录。已发布native库与核数扫描证据以SHA核查，实验不覆盖已有路由或库。

主负载固定此前核数扫描的B1/16K、C32、W8，核数32/48/64/80，候选对照是同核数原S3（pv2/privateW8）。

探索三条路径：
1. 每head单worker/RV128，保留窗口化消费；
2. 按P与live head数分配不等大小团队。B1时32/48/64/80分别为1、1或2、2、2或3 worker/head；三worker使用48/48/32行，保持16行对齐；
3. 有界共享准备窗口与动态任务调度。每head两槽W8，消费为四条RV32时间递推链；准备完成才消费，同一value链严格按window顺序推进，所有消费者离开旧槽才重用。worker领取可执行任务，避免全局窗口barrier。扫描开销与跨核state缓存迁移是待验证代价。

先验证非零state、短尾chunk、空/无效slot、ragged、多线程和实捕获输入的数值、别名和任务计数；预热后确认scratch/pool没有扩容。使用固定CPU places、独立进程，同核数A/C/A筛选。探索与独立确认分开；不以参与核数增加代替latency收益，失败结果保留。如果core改善可复现，再以隔离graph入口验证完整graph，并按收益情况验证serving。

所有代码运行、构建、测试、统计均在AMX Docker。主分支及原工作目录中的其他未提交修改保留。按设计、实现、验证与结果分开commit；不合并实验分支到已发表路线。
