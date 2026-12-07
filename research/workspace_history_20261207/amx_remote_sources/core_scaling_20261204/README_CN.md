# 固定负载的 CPU 核数扫描

固定算法与input IDs，32/48/64/80物理核预算。Prefill选择B1/16K、G→S3，报告kernel/layer/model；decode选择B1/128输入64输出、Base→FuseRow1，报告完整融合kernel/layer。依据是此前64核完整layer（prefill同时model）的观测最高收益。

[完整报告](evidence/REPORT_CN.md) · [CSV](evidence/core_scaling.csv) · [收益图](evidence/figures/core_gain.pdf) · [绝对时延](evidence/figures/core_latency.pdf) · [相对32核扩展](evidence/figures/core_scaling.pdf) · [核查](evidence/publication_check.json)。未通过最大A/A≤5%的单元标为诊断。

每档核数三次独立进程加载，共12次主加载；每个replicate block随机排列四档加载顺序。SGLang初始worker按CPU编号排序；OMP_PLACES使用相同顺序、OMP_PROC_BIND=true、OMP_THREAD_LIMIT=核数预算，保证重建worker自动绑核；OMP_WAIT_POLICY保持unset。启动时设置Torch/OpenMP/MKL及CPU集合，首次forward前核查实际worker映射并缓存记录，每次forward断言Torch线程数；不动态更改线程。固定places的team重建检查另行验证，trace中的worker记录不表示每步重新现场探测。每个phase/arm预热两轮，每加载测三组A/C/A。native、C/pv/W、输入、模型权重和算法固定，四档全部新测。

服务器项目目录先在Docker执行prepare.py，再执行 `bash research/kda_system/core_scaling_20261204/run_campaign_host.sh`。host负责pipeline lock与暂停/恢复amx-explore，Docker root编排，模型/验证程序使用1458538:495。四次静态pilot分别核查完整模型路径；真实16K捕获输入及连续64步decode再在四档核数数值回放。

完成后执行postprocess_host.sh：在Docker对最终capture再做数值回放、核对SHA，然后执行analyze.py、render.py并封存交付包。对32核扩展比使用同replicate block的独立加载中位数归一化，不等同于同核数配对收益。失败启动与原因单独保留，见[启动诊断](STARTUP_DIAGNOSIS_CN.md)，聚合仅读取campaign_runs.json中完成的主加载。capture和compiled libraries留服务器，交付包记录SHA和依赖源文件快照。
