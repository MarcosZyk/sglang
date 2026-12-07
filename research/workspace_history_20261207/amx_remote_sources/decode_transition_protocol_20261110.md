# KDA 专属小线程团队：确认实验与 team-transition 对照

日期：2026-11-10。本笔记只定义测量方法；未执行新实验，未改变 kernel 或服务。

## 1. 为什么 warm8 不足以代表完整模型

独立循环反复调用 KDA8，会复用相同的小 OpenMP team。完整模型通常是 projection/MoE 等全局 P-thread 工作完成后进入 KDA8，随后再进入 P-thread 工作。team size切换、inactive worker等待和后继唤醒可能改变收益。KDA private workers数可以变化，但 Torch/SGLang全局核心配置应保持不变。

## 2. 最小前驱对照

对每一次计时调用，按以下顺序执行，而不是每个长窗口只执行一次前驱：

```text
已准备固定输入、对应state与metadata
full_region(P)                 // 在KDA计时边界之外
start = monotonic_clock()
KDA(workers=w, rows=r, style=s)
end = monotonic_clock()
```

`full_region(P)` 使用独立OpenMP P-thread region，或保证恰好P个参与线程的ATen region。每个线程写预分配且独占cache-line的marker，避免空工作被省略；记录实际team size与worker CPU，不触碰QKV/state。P64为主要条件，P32/P96用于确认。使用与KDA相同的OpenMP runtime，保持现有等待策略和绑定不变。前驱region本身不进入KDA wall。

必须每次调用都执行前驱：在256次KDA窗口之前只执行一次P-thread region，会使后255次仍然测到warm small-team，不能回答切换成本。

两个控制条件分别为：

- `same-team predecessor`：前驱采用w-thread team，然后计时KDAw；
- `full-team predecessor`：前驱采用P-thread team，然后计时KDAw。

同一个条件下，baseline和candidate采用完全相同前驱。交错A/A与A/B调用顺序，保留逐调用wall；candidate可使用小team，baseline维持约定的完整执行方案。不要用sleep人为等待workers休眠；实际模型前驱调用相邻，这里的直接调用形成最小transition control。

先前region被排除，KDA自身wall仍包括它在入口处付出的team转换、dispatch和同步。若这个条件退化而warm条件加速，说明独立稳态结果无法直接转移到完整模型。

## 3. 如何报告，避免两份噪声medians相减

每个条件分别报告baseline/candidate原始latency分布、同进程交错配对比值与A/A波动。跨独立进程汇总配对结果。不要用`median(full-predecessor)-median(same-predecessor)`宣称测到了精确wake成本，也不要减掉空region的另一份median人为生成kernel收益。

若要评估完整P→w→P周期，可在full predecessor之后，把KDA和下一次P-thread region放在一个连续计时边界：

```text
full_region(P)                 // 前驱不计时
start
KDA(w)
full_region(P)                 // 后继在同一个测量边界
end
```

这是明确的transition-cycle对照，不等同真实projection耗时。只测前驱条件不包含后继恢复P-team成本，因此最终的完整模型小试仍有价值。

## 4. CPU mapping 是测量前提

不能只检查process cpuset。小team可能复用此前被固定到某些CPU的worker，或默认使用binding列表前w项。若binding列表按0–39/40–79/80–119排序，小team前缀可能集中于一个物理域。

每种P/w都应记录实际worker CPU、thread count和affinity，并检查baseline/candidate的映射是否符合冻结条件。若希望小team均匀分布，可在新launch前把相同核心集合的binding顺序按三个物理域交错排列；两边共用该顺序并冻结，不在kernel内部反复修改/恢复worker affinity。已冻结的结果不能悄悄改binding顺序后混合统计。

Torch/SGLang全局线程数保持P；不在每个KDA调用之前执行`torch.set_num_threads(w)`。记录OpenMP runtime、等待策略、完整绑定列表及实际小team映射。

## 5. 从pilot到最小冻结确认

pilot只用于选择候选，不进入最终效果。首先固定candidate的workers/rows/style或一个仅依赖真实active batch/head数的明确policy，随后重新冻结source/hash。

建议确认矩阵：

- P64：B1/B4/B8，单token，warm单层与20层state轮转，各与公平共同修复baseline比较；
- P32/P96：B1/B8、20层轮转，用相同已冻结policy确认；
- 主要B1/P64与B8/P64补full-team predecessor控制，若出现强交互再扩其余单元；
- style0/1需要bitwise output/state；style2应单独记录误差与长期state一致性。

20层轮转控制改变state复用距离，保持每次调用B/H/算术不变。单层重复与轮转应分别报告，不能把“320MiB超过某级cache”直接当成cache-miss测量。输出在两边使用同一个fresh-empty/invalid-zero policy；任何通用short scratch修复也公平共享。

候选在上述transition-aware operator确认中稳定有效之后，再做一组B1和一组B4完整模型小试，验证真实入口、actual batch、output IDs、全局P-thread配置不变及后继model执行。小试用于集成与效果交叉检查，不将一次model run当作稳定端到端结果。若需要正式model比较，应另做独立模型加载的A/A与A/B。
