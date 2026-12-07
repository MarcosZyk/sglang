# 本次整理记录

2026-12-07 开始，2026-12-08 完成。任务是防止以后无依据地扩测，并清理历史开发版本；性能实验始终保持停止。

## 通用规则

EXPERIMENT_STANDARD_CN.md 在提交 2da5b53006 单独更新。优先级由当前用户任务决定，没有默认 decode/prefill 排序。一次配置只起一次干净模型进程，默认 3 组 A/C/A、每臂一次请求；不自动扩矩阵、增加 block 或重启模型。A/A 如实报告，不触发自动重跑。配置必须写问题、时间预算和停止条件，追加采样需写实际原因。

执行入口缩减为 bench/run_isolated.sh 与 bench/run_once.py。显式配置顺序得到保留，旧 campaign/finish/resume/three-block 入口全部移除。异常或用户停止清理本组服务、IPC 和实验锁，并恢复隔离环境；完成标志在清理后写入。

## 代码收敛

当前工作树删除 32 个日期研究目录及 3 个过时索引文件，共 2221 个文件；保留的代码和数据迁入 native/runtime/bench/inputs/results。旧内容保存在清理前提交，不在当前目录保留开发版本副本。

保留当前 GPU-flow V7、S1/S2/S3/S64/Shared prefill 和 Base/FuseRow1 decode；移除未验证 decode 变体、capped/T8 和旧 graph/cooperative 覆盖链。Torch 算子 ABI 名称中的日期保留，以避免无意义的二进制 ABI 改动；它们不对应多份目录。迁移没有改写 prefill 数学；decode 只删掉未保留模式及入口。

公共 FP32 short-conv、activation pool、MoE workspace 和 affinity 支持都在当前包内。所有构建产物写入唯一的 build/native。已验证且源码未变的库按原 SHA 搬迁，decode 和 affinity 在 Docker 中重新构建；未声称重编了全部未修改内核。

旧的、有已知实验问题的 prefill/decode/core-scaling 主表从当前目录移除。保留 113 份有用途的证据文件，包括 private/shared 原始压缩样本、停止前的原始进度和已验证功能记录。它们的使用范围见 results/README_CN.md。

## 功能核验

Docker 中，以既有捕获输入裁出 T256 prefill 和 B1 decode，在不同进程比较冻结实现与当前包。8 条保留路径的输出、卷积状态和 KDA state 均逐位一致，预热后 workspace 扩容为零。直接 serving hook 能安装且未加载旧 graph；未保留 decode 路由在模型启动前被拒绝。Python/bash 语法、源码依赖和证据哈希检查通过。

检查没有加载完整模型，没有采集性能样本。结论仅覆盖当前声明的同步 TP1、SGLang CPU 0.5.22、A3B H32/D128、BF16/FP32-state 范围及相关历史验证，不声称支持未验证的执行模式。复核记录见 results/cleanup_verification.json、final_source_validation.json 和 current_build_manifest.json。

## 历史与工作区

archive/amx-workspace-before-cleanup-20261207 的 6bfd00a3b1 保存原主工作树未提交研究内容，92836802a4 保存散落的本地代码/记录，f5f1a0c713 保存 AMX 上剩余的旧源码。历史可由 Git 恢复；不留多份物理 archive/checkouts。

AMX 当前代码已同步，旧研究代码、旧 KDA 构建缓存、重复 artifact 和 core dump 已清理。模型与 Docker/venv 环境保留，隔离实验容器无计算服务。清理范围见 results/remote_cleanup.json；该记录的文件/字节统计只统计成功的最终清理轮，不包含此前已移除的部分。

本地主工作树切到 research/amx-kda-clean-20261207，其他研究 worktree 和根目录的旧副本清除。当前论文待办见 PAPER_REQUIREMENTS_CN.md，不会据此自动启动实验。
