# Background 架构图阅读说明

论文第 2 页 Figure 1 从设备、核内执行、存储层级三层对比 GPU 和 AMX CPU。配套 kernel design 图是第 3 页 Figure 2。

- 左侧先画多个 SM，再展开一个 SM：warp 调度、thread registers、SIMT 执行 lanes 和 Tensor Core 的矩阵乘加。SIMT lanes 的小格只表示并行执行，实际 warp 包含 32 个线程；图形数量不表示硬件单元数量。
- 右侧先画多个 CPU core，再展开一个 core。Scalar、SIMD、AMX 都在 CPU 核内：标量寄存器/ALU、512-bit ZMM 向量/向量算术、八个 AMX tile registers/矩阵乘加。SIMD 和 AMX 是 CPU 指令与执行设施，不是与 CPU 并列的独立设备。
- 蓝色 store 路径把当前 SIMD 生成的 BF16 packed operands 放入缓存；橙色 tile-load 路径再送入 AMX tile bank。这个可见的软件边界引出 operand production、conversion 和 packing 的成本。它不表示硬件禁止 SIMD 与 AMX 重叠执行，也不表示所有 GPU 内核都没有中间 staging。
- 底部比较 GPU 的 L1/shared、shared L2、device memory 和 CPU 的 L1D、private L2、shared LLC、host memory。箭头表示存储层级联系，框的面积不表示容量、带宽或性能比例。

AMX palette 1 共有八个 tile registers，总容量 8 KiB；每个 tile 最多 16 行、每行最多 64 B。BF16 tile product 累积到 FP32。图中矩阵格子是 operand shape 示意，不是完整物理行列。Intel 手册与 NVIDIA Programming Model 的来源和哈希保存在 reports/kda_system/background_architecture/，Intel 原始材料位于 reports/kda_system/architecture_review/。

结合正文阅读：背景图解释执行设施与软件边界，Figure 2 解释 KDA 具体数据布局，GPU/CPU 数学模型再说明为什么 AMX 需要考虑 operand producer、persistent state 和 task supply。GPU 模型仍为未校准的结构模型；本次图文更新不新增性能测量，不支持 GPU/H20 性能等价结论。

所有生成和编译在 Docker 内执行。图生成入口为 research/kda_system/background_architecture_figure.py；论文持久源为 paper/main.source.tex 和 paper/background_architecture_figure.source.tex。
