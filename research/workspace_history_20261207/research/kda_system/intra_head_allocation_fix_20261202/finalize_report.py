"""Attach delivery status and preserve exact measured runner sources."""
from pathlib import Path
import hashlib,json,py_compile
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
OUT=ROOT/"reports/kda_system/intra_head_allocation_fix_20261202"
summary=json.loads((OUT/"summary.json").read_text())
delivery=json.loads((OUT/"delivery.json").read_text())
validation=json.loads((OUT/"delivery_validation.json").read_text())
assert delivery["complete"] and validation["complete"]
# Measured runtime digest remains available after pointing future runs at the immutable legacy copy.
runtime=HERE/"runtime_study_prep.py"
(HERE/"runtime_study_prep_measured.py").write_text(runtime.read_text())
old='    torch.ops.load_library(str(ROOT / ".cache/torch_extensions/kda_head_diagnostic_20261201/kda_head_diagnostic_20261201.so"))'
new='''    legacy=ROOT / "research/kda_system/intra_head_allocation_fix_20261202/legacy_core/kda_head_diagnostic_20261201.so"
    torch.ops.load_library(str(legacy))'''
text=runtime.read_text()
assert text.count(old)==1
runtime.write_text(text.replace(old,new))
py_compile.compile(str(runtime),doraise=True)
summary["delivery"]=delivery
summary["delivery_validation"]=validation|{"rows":[]}
summary["measured_runtime_sha256"]=hashlib.sha256((HERE/"runtime_study_prep_measured.py").read_bytes()).hexdigest()
summary["repro_runtime_sha256"]=hashlib.sha256(runtime.read_bytes()).hexdigest()
(OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
report=(OUT/"REPORT_CN.md").read_text()
metrics=summary["pairs"]
p=lambda key:metrics[key]["prefill_kernel_ms"]
a=p("old_head_value_only->head_value_only")
b=p("old_head_private_window->head_private_window")
t=p("old_head_team->head_team")
a8=p("head_value_only->head_private_window")
t8=p("head_value_only->head_team")
conclusion=f"""本轮 prefill-kernel 的配对 GM：消除调用级申请/初始化/释放后，A1 为 {a['speedup_gm']:.3f}×、A8 为 {b['speedup_gm']:.3f}×、T8 为 {t['speedup_gm']:.3f}×；修正后 A1→A8 为 {a8['speedup_gm']:.3f}×，A1→T8 为 {t8['speedup_gm']:.3f}×。这些对照包含缓冲生命周期、布局与初始化变化，不能进一步拆成单一 allocator 成本。
"""
report=report.replace("## 消除调用级申请释放的直接效果",conclusion+"\n## 消除调用级申请释放的直接效果")
report+=f"""
## 候选落地

已将修正应用到原 cooperative_head_20261130/cooperative_head.inc，并更新 intra_head_diagnosis_20261201/build_diagnostic.py 适配新的 scratch 和 mode=2 私有窗口。实际交付 include 又单独以不带逐 chunk observer 时钟的版本编译；新增 {validation['comparisons']} 次输出/state 逐位比对通过，包括 reuse_workspace=true/false、RV128/64/32、尾 chunk、ragged 和共享窗口。计时使用隔离的未开启逐 chunk observer 时钟的诊断 core；构建源码与实际交付源码分别保留 SHA。

交付候选 SHA256：{delivery['candidate_sha256']}；plain 验证二进制：{delivery['plain_binary_sha256']}。旧 core 的不可变源码/二进制副本保存在源码目录 legacy_core；测量时的 runtime 和 patch builder 分别保留为 runtime_study_prep_measured.py 与 patch_and_build_measured.py。未来 runner 使用同 SHA 的 legacy 副本作为旧实现。原始环境、输入 token IDs 与 payload/plan SHA 在 [environment.json](environment.json)。

A1/A8/T8 在同一加载内切换并完成预热，复用缓存可能保留已见过配置的最大容量；不能将本轮当作固定实现独立模型加载的实验。三种 worker observer 则各使用一个固定实现加载，CPU 阶段仅用于定位。
"""
(OUT/"REPORT_CN.md").write_text(report)
readme="""# Head 内临时缓冲复用修正

cooperative_head_reuse.inc 是已落地候选；cooperative_head_before.inc 保存修正前源码。原 cooperative_head.inc 已更新，旧 diagnostic builder 也已适配。

所有项目代码执行、构建、测试和统计使用 Docker amx-a3b-bench。host 的 run_campaign_host.sh 只负责 flock、暂停/恢复其他实验容器和 docker exec。

入口：
1. patch_and_build.py：从 legacy_core 的冻结输入生成复用诊断 core。
2. build_serving.py：构建普通/observer graph，生成 serving runner。
3. validate.py：跨几何、连续 state 续接、缓存扩容和完整 graph 验证。
4. run_campaign_host.sh：三次独立模型加载的请求级配对，以及三种固定实现 observer。
5. analyze.py：按七指标汇总；保留 A/A、进程范围、逐请求输出与时钟。

实际测量 runtime 版本见 runtime_study_prep_measured.py；当前 runtime 优先加载 legacy_core 中同 SHA 的旧二进制。重建旧 diagnostic builder 会改变旧缓存目录中的实现，因此旧→新对照应使用不可变 legacy 副本。apply_delivery.py 是本次一次性落地脚本，要求原始源码 SHA 尚未变化；不应反复运行。

结果同步到本目录 evidence；远端结果位于 /workspace/reports/kda_system/intra_head_allocation_fix_20261202。
"""
(HERE/"README_CN.md").write_text(readme)
print("REUSE_REPORT_FINALIZED",flush=True)
