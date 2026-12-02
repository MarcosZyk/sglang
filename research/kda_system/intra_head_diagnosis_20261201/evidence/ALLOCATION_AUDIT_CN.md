# 调用级中间缓冲分配审计（2026-12-02）

> 本文记录修正前实现。后续已完成跨调用复用修正并重测，见[最新收益报告](../../intra_head_allocation_fix_20261202/evidence/REPORT_CN.md)；原始代码保存在新目录的 cooperative_head_before.inc。

结论：A1/A8/T8 的项目代码在 chunk/window 循环中复用已经分配的缓冲，但仍有每次算子调用的申请、初始化与释放。现有数据没有单独量化这部分耗时，不能宣称分配开销已被完全排除。A1 与 A8 还存在准备缓冲初始化方式的差异，因此其收益不能全部归因到窗口批处理。

## 源码与实际二进制

检查 [原 cooperative 实现](../../../../sglang/research/kda_system/cooperative_head_20261130/cooperative_head.inc)、[诊断生成器](../build_diagnostic.py) 与 Docker 内实际生成的：
`/workspace/.cache/torch_extensions/kda_head_diagnostic_20261201/kda_head_diagnostic_20261201.cpp`。
另在 Docker 内用 nm/objdump 查看该诊断 .so 的 OpenMP worker 函数。

| 对象 | 生命周期 |
|---|---|
| 每 worker 的 PrepWork | 每次调用进入并行区构造；4 个 vector；退出析构 |
| 每 worker 的 RowWork | 每次调用进入并行区构造；5 个 vector；退出析构 |
| A1 私有 Prepared | 每 worker 每次调用 make_unique；退出释放 |
| A8 私有 Prepared[W] | 每 worker 每次调用 new[]；退出释放 |
| T8 共享双缓冲 | reuse_workspace=true 时跨调用保留，容量增长才重新分配 |
| chunks、CPU/team 映射 vector、TeamBarrier[] | 每次调用构造，返回时释放 |
| 输出 Tensor | 每次调用创建；已有 activation pool，不能与 std::vector/private scratch 的分配混为一谈 |

worker scratch 的创建在原实现 231–234 行；私有 W8 在生成器 42–49 行添加。PrepWork/RowWork 都是局部自动对象，内部 vector 使用动态存储；float vector 构造包含零初始化。reuse_workspace 开关只控制共享 Workspace，不控制这些 worker scratch 或私有窗口。

prepare()/consume() 的项目代码使用已有数组、vector.data()、fill 与 pack 操作，未发现逐 chunk 的显式 new/malloc/resize。栈上的 cumulative[D] 和显式清零也有服务成本，但不是堆缓冲申请释放。此结论不等于对第三方 brgemm 内部资源生命周期的完整分配追踪；每 worker 每次调用仍执行一次 brgemm_release()。

## A1 与 A8 的初始化不同

生成代码：
```cpp
if (prep_mode == 1)
    private_prep = std::make_unique<Prepared>();
if (prep_mode == 2)
    private_window.reset(new Prepared[W]);
```

A1 的 Prepared 采用值初始化，A8 的数组采用默认初始化。Prepared 是固定数组组成的对象，A1 会零初始化整个对象，A8 不做整块零初始化。该差异在实际编译产物中仍然存在：

```text
2edcd: mov $0x7a00,%edi
2edd2: call operator new(size, align_val_t)
2edda: mov $0x7a00,%edx
2eddf: xor %esi,%esi
2ede8: call memset
```

0x7a00 对应 sizeof(Prepared)=31,232 bytes。A8 的 worker 分配路径则调用 aligned operator new[]，随后进入共同流程，未执行对应的整块初始化。

因此 A1→A8 同时改变了窗口执行顺序、缓冲容量和初始化策略。此前将其称为窗口批处理收益应收窄为“整个私有 W8 实现相对私有 W1 的差异”。A8/T8 也仍包含缓冲布局、跨调用复用方式与分配位置等差异。

## 计时覆盖范围与结论限制

诊断 worker 的 cpu_start/loop_start 设置在 PrepWork、RowWork、private_prep/private_window 构造之后；它们的析构也在 loop 计时之后。因此原阶段 preparation/consumption/wait 的数字不含这些构造和析构的直接耗时，正式未插桩的 operator wall time 会包含。

直接调用级分配时间不能被算进已经测得的 consumption CPU 阶段；分配、清零与布局仍可能间接改变后续缓存状态，所以阶段差异不能证明分配策略毫无影响。需要统一缓冲生命周期和初始化后，才能更严格地区分批处理、共享和等待。

若继续做性能归因，应在隔离候选中按 worker 持久复用 PrepWork/RowWork/Prepared，统一 A1/A8/T8 的初始化与容量策略，保留必要的尾部补零，预热容量后做配对对照，并单独记录 setup、loop 与 teardown。从当前代码审计本身，不能给出这些分配占总延迟的比例。
