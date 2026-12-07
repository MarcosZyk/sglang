# Prefill 固定核数论文实验

[实验口径](EXPERIMENT_PROTOCOL_CN.md)固定64物理核、B1，输入1K/2K/4K/8K/16K/32K，关闭SGLang分段prefill。kernel、layer和model从同一次真实A3B请求取数；TTFT补充列出。

主对照G→S3，消融G→S1→S2→S3，同负载增加G→S64和S64→S1，以分离固定C64的算法/实现替换与C64→C32。原prefill微内核不变，graph.cpp只增加研究namespace与S64入口。

[完整结果](evidence/REPORT_CN.md) · [主表](evidence/prefill_main.csv) · [消融](evidence/ablation.csv) · [数值验证](evidence/capture_validation.json) · [发布核查](evidence/publication_check.json)。

[三层收益图](evidence/figures/prefill_speedup.pdf) · [绝对时延](evidence/figures/prefill_latency.pdf) · [消融图](evidence/figures/prefill_ablation.pdf)。各图另存SVG和300dpi PNG。

[论文主表 LaTeX](evidence/prefill_main_table.tex) · [消融 LaTeX](evidence/prefill_ablation_table.tex) · [模型时间分解](evidence/model_components.csv)。分解直接使用同次请求20个KDA operator的实测累加与其余model时间，不能把它当作另行运行的core-only反事实。campaign_observations.jsonl保存采样进度及容器内存计数；亲和性和输入SHA在publication_check.json中核对。

所有程序、构建、数值、性能、分析、绘图均在AMX Docker执行。依赖已验证的SGLang CPU wheel、模型revision及此前prefill/MoE/allocator native库，见[之前的冻结依赖](../three_step_ablation_20261202/PUBLICATION_CN.md)。Mac checkout仅保存源码与证据。[运行依赖快照](frozen_runtime_inputs/manifest.json)保存本次路由的serving adapter、balanced_affinity.py、affinity probe和native源码/构建输入，共66份文本及16个native库SHA；已安装的SGLang/Torch与模型权重仍是复现前提。快照由snapshot_runtime_inputs.py在Docker内生成，不重建kernel。

在服务器项目目录执行host脚本：先build.py（Docker），再run_pilot_host.sh核查执行几何并捕获六档真实layer输入；run_main_host.sh依次数值验证、三次独立模型加载和完整统计/绘图/发布核查。host持pipeline lock，暂停并恢复amx-explore。

图表依赖独立安装到Docker的 /workspace/.cache/prefill_paper_plot_deps，版本见plot_requirements.txt：

```sh
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench uv pip install --target /workspace/.cache/prefill_paper_plot_deps -r research/kda_system/prefill_paper_20261203/plot_requirements.txt
```

捕获大tensor保存在服务器reports/.../captures，不进Git；原始status、input IDs、layer/model trace、source/native SHA和图表入库。再次测量应使用新的证据目录或清晰的聚合清单，避免混入额外模型加载。未通过最大A/A≤5%的结果按诊断保留；跨算法数值容差及输出ID一致性的边界见实验口径。该路径为显式opt-in研究overlay。
