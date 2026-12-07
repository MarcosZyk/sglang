"""Explain the frozen A3B prefill layer1 result with a separate targeted profile."""
from pathlib import Path
from collections import defaultdict
import csv
import datetime
import hashlib
import json
import statistics

ROOT = Path("/workspace")
assert Path("/.dockerenv").exists()
BASE = ROOT / "reports/kda_system/serving_layer_ablation_20261126"
MAIN = BASE / "a3b_e2e_v2"
PREVIOUS = BASE / "timing_breakdown_20261126"
OUT = BASE / "layer1_prefill_breakdown_20261126"
DIAG = OUT / "profile_diag_v1"
CATEGORIES = (
    ("input_projection", "fused QKV/FG 输入投影"),
    ("short_conv", "QKV 短卷积"),
    ("core_prepare", "KDA 参数/状态准备"),
    ("core", "KDA recurrence core"),
    ("output_norm", "输出 RMS gate"),
    ("output_projection", "输出投影"),
    ("attention_other", "其余 KDA attention"),
    ("moe", "MoE"),
    ("layer_boundary", "layer 残差/norm 等"),
)
CATEGORY_KEYS = [item[0] for item in CATEGORIES]
INPUT_PROJECTIONS = (
    "fused_qkvbfg_a_proj", "fused_fg_b_proj", "fused_qkvbfg_proj",
    "qkv_proj", "q_proj", "k_proj", "v_proj", "b_proj", "beta_proj",
    "f_a_proj", "f_b_proj", "g_a_proj", "g_b_proj", "f_proj", "g_proj",
)

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def jsonlines(path):
    return [json.loads(raw) for raw in Path(path).read_text().splitlines() if raw.strip()]

def mean(values):
    return statistics.mean(values)

def median(values):
    return statistics.median(values)

def percent(numerator, denominator):
    return 100 * numerator / denominator

main_analysis = read(MAIN / "analysis.json")
main_summary = read(PREVIOUS / "breakdown.json")
diagnosis = read(DIAG / "status.json")
manifest = read(DIAG / "manifest.json")
assert main_analysis["complete"] and main_summary["complete"]
assert diagnosis["complete"] and len(diagnosis["rows"]) == 18
assert main_analysis["complete_pairs"] == 18
assert len(diagnosis["warmups"]) == 2
profile = defaultdict(list)
for item in jsonlines(DIAG / "profile.jsonl"):
    profile[item["measurement"]].append(item)
geometry = defaultdict(list)
for item in jsonlines(DIAG / "geometry.jsonl"):
    geometry[item["measurement"]].append(item)
workspace_setup = []
for line in (DIAG / "server.log").read_text().splitlines():
    if line.startswith("BRIDGE_WORKSPACE_SETUP "):
        workspace_setup.append(json.loads(line.removeprefix("BRIDGE_WORKSPACE_SETUP ")))
m1286_conv = [
    item for item in workspace_setup
    if item["kind"] == "conv_CM" and item["key"][1] == 1286
]
m1286_norm = [
    item for item in workspace_setup
    if item["kind"] == "norm" and item["key"][0][1] == 1286
]
assert m1286_conv and m1286_norm

def aggregate(row):
    measurement = row["measurement"]
    records = profile[measurement]
    geom = [item for item in geometry[measurement] if item["mode"] == 1]
    assert records and len(records) == len(geom), measurement
    assert all(item["mode"] == 1 for item in records)
    assert all(item["layer1_calls"] == 1 and item["layer1_core_calls"] == 1 for item in records)
    assert all(item["layer1_fused_qkvbfg_a_proj_ns"] > 0 for item in records)
    assert all(item["layer1_fused_fg_b_proj_ns"] > 0 for item in records)
    def total(key):
        return sum(item.get("layer1_" + key + "_ns", 0) for item in records) / 1e6
    layer = sum(item["layer1_ns"] for item in records) / 1e6
    attention = total("kda_attention")
    moe = total("moe")
    value = {
        "case": row["case"],
        "label": row["label"],
        "measurement": measurement,
        "prefill_forwards": len(records),
        "tokens": sum(item["tokens"] for item in records),
        "layer_ms": layer,
        "attention_ms": attention,
        "moe_ms": moe,
        "categories_ms": {
            "input_projection": sum(
                item.get("layer1_" + name + "_ns", 0)
                for item in records for name in INPUT_PROJECTIONS
            ) / 1e6,
            "short_conv": total("conv_prefill") + total("conv_decode"),
            "core_prepare": total("prepare"),
            "core": total("core"),
            "output_norm": total("o_norm"),
            "output_projection": total("o_proj"),
            "moe": moe,
        },
        "moe_components_ms": {
            "routed_experts": total("moe_routed"),
            "shared_experts": total("moe_shared"),
            "router": total("moe_router"),
            "topk": total("moe_topk"),
        },
        "input_projection_components_ms": {
            "fused_qkvbfg_a_proj": total("fused_qkvbfg_a_proj"),
            "fused_fg_b_proj": total("fused_fg_b_proj"),
        },
        "output_hashes": {
            req["request"]: req["output_sha256"] for req in row["requests"]
        },
    }
    c = value["categories_ms"]
    c["attention_other"] = attention - sum(
        c[key] for key in (
            "input_projection", "short_conv", "core_prepare", "core",
            "output_norm", "output_projection",
        )
    )
    c["layer_boundary"] = layer - attention - moe
    value["moe_components_ms"]["moe_other"] = moe - sum(value["moe_components_ms"].values())
    assert all(c[key] > -0.01 for key in CATEGORY_KEYS), (measurement, c)
    assert value["moe_components_ms"]["moe_other"] > -0.01, measurement
    assert abs(sum(c.values()) - layer) < 1e-6
    assert abs(layer - sum(item["layer1_ns"] for item in geom) / 1e6) < 1e-6
    assert abs(c["core"] - sum(item["layer1_core_ns"] for item in geom) / 1e6) < 1e-6
    assert abs(c["core_prepare"] - sum(item["layer1_prepare_ns"] for item in geom) / 1e6) < 1e-6
    value["categories_pct"] = {key: percent(c[key], layer) for key in CATEGORY_KEYS}
    return value

arms = [aggregate(row) for row in diagnosis["rows"]]
groups = defaultdict(dict)
for row in arms:
    assert row["label"] not in groups[row["case"]]
    groups[row["case"]][row["label"]] = row
assert len(groups) == 6
diagnostic_cases = []
for case, group in groups.items():
    assert set(group) == {"fixed_A", "fixed_B", "fixed_optimized"}
    A, B, Q = (group[label] for label in ("fixed_A", "fixed_B", "fixed_optimized"))
    assert A["output_hashes"] == B["output_hashes"]
    # The first use of a new prompt geometry can be substantially colder.
    # fixed_B follows A and final on the same geometry; use it for composition.
    baseline = {
        **B,
        "arm": "warmed_fixed_B",
        "aa_layer_relative_difference": abs(A["layer_ms"] - B["layer_ms"]) / mean((A["layer_ms"], B["layer_ms"])),
    }
    candidate = {
        **Q,
        "arm": "final_AMX",
    }
    diagnostic_cases.append({
        "case": case,
        "baseline": baseline,
        "candidate": candidate,
        "raw_A": A,
        "raw_B": B,
    })
index = {item["case"]: item for item in diagnostic_cases}
diagnostic_cases = [index[item["case"]] for item in main_analysis["results"]]
main_index = {item["case"]: item for item in main_summary["serving"]}
main_rows = []
for item in main_analysis["results"]:
    case = item["case"]
    metrics = item["metrics"]
    layer = metrics["prefill_layer1_ms"]
    core = metrics["prefill_layer1_core_ms"]
    pairs = main_index[case]["pairs"]
    core_savings = [
        pair["phases"]["prefill"]["baseline_layer1_core_ms"]
        - pair["phases"]["prefill"]["optimized_layer1_core_ms"]
        for pair in pairs
    ]
    other_changes = [
        (
            pair["phases"]["prefill"]["optimized_layer1_ms"]
            - pair["phases"]["prefill"]["optimized_layer1_core_ms"]
        ) - (
            pair["phases"]["prefill"]["baseline_layer1_ms"]
            - pair["phases"]["prefill"]["baseline_layer1_core_ms"]
        )
        for pair in pairs
    ]
    main_rows.append({
        "case": case,
        "baseline_layer_ms": layer["baseline_ms"],
        "optimized_layer_ms": layer["optimized_ms"],
        "baseline_core_ms": core["baseline_ms"],
        "optimized_core_ms": core["optimized_ms"],
        "baseline_core_share_pct": percent(core["baseline_ms"], layer["baseline_ms"]),
        "median_core_saved_ms": median(core_savings),
        "median_AA_layer_difference_ms": median(layer["AA_differences_ms"]),
        "AA_layer_differences_ms": layer["AA_differences_ms"],
        "noncore_change_ms_by_process": other_changes,
        "predicted_layer_gain_core_only": main_index[case]["layer1"]["prefill"]["core_only_predicted_paired_gm"],
        "observed_layer_gain": layer["paired_GM"],
    })
all_main_pairs = [
    pair for row in main_summary["serving"] for pair in row["pairs"]
]
overall_core_only = statistics.geometric_mean(
    pair["phases"]["prefill"]["core_only_predicted_gain"]
    for pair in all_main_pairs
)
noncore_ratios = [
    (
        pair["phases"]["prefill"]["baseline_layer1_ms"]
        - pair["phases"]["prefill"]["baseline_layer1_core_ms"]
    ) / (
        pair["phases"]["prefill"]["optimized_layer1_ms"]
        - pair["phases"]["prefill"]["optimized_layer1_core_ms"]
    )
    for pair in all_main_pairs
]
noncore_gm = statistics.geometric_mean(noncore_ratios)
core_saved_median = median(
    pair["phases"]["prefill"]["baseline_layer1_core_ms"]
    - pair["phases"]["prefill"]["optimized_layer1_core_ms"]
    for pair in all_main_pairs
)
aa_layer_median = median(
    value
    for result in main_analysis["results"]
    for value in result["metrics"]["prefill_layer1_ms"]["AA_differences_ms"]
)
observed_overall = main_analysis["full_GMs"]["prefill_layer1_ms"]
OUT.mkdir(exist_ok=True)
result = {
    "complete": True,
    "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "scope": "Published unprofiled, geometry-only three-process layer benefit plus one separate layer1-prefill-only instrumented SGLang model load on the same six frozen request geometries and 128-token output budget. Diagnostic composition uses the third, warmed fixed_B arm for each case; first fixed_A is retained as a cold-path control.",
    "sources": {
        "main_analysis_sha256": sha(MAIN / "analysis.json"),
        "main_breakdown_sha256": sha(PREVIOUS / "breakdown.json"),
        "diagnostic_status_sha256": sha(DIAG / "status.json"),
        "diagnostic_manifest_sha256": sha(DIAG / "manifest.json"),
        "diagnostic_profile_sha256": sha(DIAG / "profile.jsonl"),
        "runtime_sha256": manifest["selected_layer_runtime_sha256"],
        "container_image_digest": main_summary["reproducibility"]["benchmark_container_image_digest"],
        "model_revision": main_summary["reproducibility"]["model_revision"],
        "selected_layer": 1,
    },
    "diagnostic_first_M_B1_workspace_setup": {
        "conv_CM_ms": m1286_conv[0]["setup_ms"],
        "output_norm_ms": m1286_norm[0]["setup_ms"],
        "sum_ms": m1286_conv[0]["setup_ms"] + m1286_norm[0]["setup_ms"],
        "fixed_A_layer_ms": index["M_B1"]["raw_A"]["layer_ms"],
        "fixed_B_layer_ms": index["M_B1"]["raw_B"]["layer_ms"],
        "scope": "One-time scratch setup logged during the first 1286-token prefill in this diagnostic process; not a measured stable kernel benefit.",
    },
    "overall": {
        "prefill_core_only_predicted_layer_gain": overall_core_only,
        "observed_prefill_layer_gain": observed_overall,
        "main_prefill_core_gain": main_analysis["full_GMs"]["prefill_layer1_core_ms"],
        "noncore_paired_gm": noncore_gm,
        "noncore_process_ratio_range": [min(noncore_ratios), max(noncore_ratios)],
        "median_core_saved_ms": core_saved_median,
        "median_same_binary_AA_layer_diff_ms": aa_layer_median,
    },
    "category_order": [key for key, _ in CATEGORIES],
    "category_labels": {key: label for key, label in CATEGORIES},
    "main_rows": main_rows,
    "diagnostic_cases": diagnostic_cases,
}
(OUT / "breakdown.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

with (OUT / "category_shares.csv").open("w", newline="") as file:
    fields = ["case", "arm", "layer_ms", "aa_layer_relative_difference"] + [
        key + "_ms" for key in CATEGORY_KEYS
    ] + [key + "_pct" for key in CATEGORY_KEYS]
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    for item in diagnostic_cases:
        for arm in (item["baseline"], item["candidate"]):
            writer.writerow({
                "case": item["case"],
                "arm": arm["arm"],
                "layer_ms": arm["layer_ms"],
                "aa_layer_relative_difference": arm.get("aa_layer_relative_difference"),
                **{key + "_ms": arm["categories_ms"][key] for key in CATEGORY_KEYS},
                **{key + "_pct": arm["categories_pct"][key] for key in CATEGORY_KEYS},
            })

def f(value, decimals=2):
    return f"{value:,.{decimals}f}"

md = [
    "# A3B prefill KDA layer1：core 外围耗时拆解",
    "",
    "完整 layer 收益沿用三次独立 SGLang 模型加载、18 组配对的无阶段 profile 主实验。算子份额来自另一次仅对 prefill layer1 加计时的 Docker 诊断；仍使用原六种输入和 128 token 输出。诊断绝对毫秒及其 arm 间差额不替代主实验收益。",
    "",
    "## 主实验：core 节省为何没有稳定转化为完整层收益",
    "",
    "|负载|基线 layer1 ms|core ms（占层）|core 节省中位 ms|仅 core 变化预测层收益|实测层收益|同实现 A/A 层差中位 ms|",
    "|---|---:|---:|---:|---:|---:|---:|",
]
for row in main_rows:
    md.append(
        f'|{row["case"]}|{f(row["baseline_layer_ms"])}|'
        f'{f(row["baseline_core_ms"])}（{f(row["baseline_core_share_pct"],1)}%）|'
        f'{f(row["median_core_saved_ms"])}|'
        f'{f(row["predicted_layer_gain_core_only"],3)}×|'
        f'{f(row["observed_layer_gain"],3)}×|'
        f'{f(row["median_AA_layer_difference_ms"])}|'
    )
md.extend([
    "",
    f'六负载跨三进程配对 GM：layer1 内 KDA core 为 {f(main_analysis["full_GMs"]["prefill_layer1_core_ms"],3)}×；若其它层内时钟固定，按实测 core 节省量预计完整层 {f(overall_core_only,3)}×，实际完整层为 {f(observed_overall,3)}×。core 仅占原完整层约 4%–10%。',
    "",
    f'从主实验时钟相减得到的非 core 部分，配对 GM 为 {f(noncore_gm,3)}×（进程范围 {f(min(noncore_ratios),3)}–{f(max(noncore_ratios),3)}×）。18 配对 core 节省中位数 {f(core_saved_median)} ms，而相同 baseline A/B 的完整层差中位数 {f(aa_layer_median)} ms。外围耗时变化和测量波动足以盖过 core 的小幅节省；这些数据不能证明某一外围算子存在稳定回退。',
    "",
    "表内毫秒数是每项各自的跨进程中位数，收益是进程内配对比值的几何平均，两种展示口径不要求直接相除相等。主实验的实际执行几何和输出 token 数已审计；AMX 与 baseline 的输出 token 序列部分不同。",
    "",
    "## 定向 prefill profile：完整 layer1 的组成",
    "",
    "下表每行使用同一诊断进程内第三条、同输入形状已执行两次后的 fixed_B baseline；第一条 fixed_A 留作冷路径/A/A 对照。百分比的分母是这条 warmed fixed_B 的完整 prefill layer1 时钟。QKV/FG 输入投影包含 fused_qkvbfg_a_proj 与 fused_fg_b_proj；短卷积含 Q/K/V 预处理；KDA 参数准备包括 gate/beta 和状态索引；其余 KDA attention 包含未单列的张量变形和后端调用。layer 残差/norm 包含 attn/ffn boundary 的准备和收尾。各列相加约为 100%。",
    "",
    "|负载|诊断 layer1 ms|输入投影|短卷积|KDA 准备|KDA core|输出 norm+投影|其余 KDA|MoE|layer 残差/norm|A/A 层差|",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
])
for item in diagnostic_cases:
    b = item["baseline"]
    p = b["categories_pct"]
    md.append(
        f'|{item["case"]}|{f(b["layer_ms"])}|'
        f'{f(p["input_projection"],1)}%|{f(p["short_conv"],1)}%|'
        f'{f(p["core_prepare"],1)}%|{f(p["core"],1)}%|'
        f'{f(p["output_norm"] + p["output_projection"],1)}%|'
        f'{f(p["attention_other"],1)}%|{f(p["moe"],1)}%|'
        f'{f(p["layer_boundary"],1)}%|{f(100*b["aa_layer_relative_difference"],1)}%|'
    )
md.extend([
    "",
    f'首轮形状效应的具体证据：诊断 M_B1 fixed_A 的 prefill layer1 为 {f(index["M_B1"]["raw_A"]["layer_ms"])} ms，第三条同实现 fixed_B 为 {f(index["M_B1"]["raw_B"]["layer_ms"])} ms；第一次 1286-token prefill 时日志记录的卷积 scratch 设置 {f(m1286_conv[0]["setup_ms"])} ms 和输出 norm scratch 设置 {f(m1286_norm[0]["setup_ms"])} ms，合计 {f(m1286_conv[0]["setup_ms"]+m1286_norm[0]["setup_ms"])} ms。该日志解释了这次诊断 A/B 差额的主要部分；不能把全部主实验的 A/A 波动都归因于它。',
    "",
    "代码路径核查：短卷积是共享 CPU 正确性桥接中的 FP32 depthwise grouped convolution。resident_bridge_v3 的 CM scratch 路径只覆盖单序列；多序列 prefill 回退到 fp32_conv.py，逐序列调用 Torch grouped conv 并更新卷积状态。该路径不在 KDA recurrence core 的计时范围内，因而不会直接获得 core 重设计的加速。",
    "",
    "## M_B1 的绝对毫秒：warmed fixed_B 与 final AMX",
    "",
    "|完整 layer1 子项|warmed baseline ms|baseline 占层|final AMX ms|final 占层|",
    "|---|---:|---:|---:|---:|",
])
m = next(item for item in diagnostic_cases if item["case"] == "M_B1")
for key, label in CATEGORIES:
    b, q = m["baseline"], m["candidate"]
    md.append(
        f'|{label}|{f(b["categories_ms"][key],3)}|'
        f'{f(b["categories_pct"][key],1)}%|'
        f'{f(q["categories_ms"][key],3)}|'
        f'{f(q["categories_pct"][key],1)}%|'
    )
md.extend([
    "",
    f'完整 layer1：baseline {f(m["baseline"]["layer_ms"],3)} ms，final {f(m["candidate"]["layer_ms"],3)} ms。'
    + ' 这些是诊断计时；完整层的收益请使用上方主实验配对结果。',
    "",
    "### M_B1 的 MoE 内部",
    "",
    "|MoE 子项|baseline ms|占完整 layer1|",
    "|---|---:|---:|",
])
for key, label in (
    ("routed_experts", "routed experts"),
    ("shared_experts", "shared experts"),
    ("router", "router"),
    ("topk", "top-k"),
    ("moe_other", "其它 MoE 调用开销"),
):
    value = m["baseline"]["moe_components_ms"][key]
    md.append(f'|{label}|{f(value,3)}|{f(percent(value,m["baseline"]["layer_ms"]),1)}%|')
md.extend([
    "",
    "## 解释边界",
    "",
    "- KDA core 加速只直接减少 recurrence core 时钟。融合输入投影、短卷积、参数准备、输出处理、MoE 和 layer boundary 都在完整层的计时范围内，其占比随输入长度和 batch 改变。",
    "- 诊断仅一次模型加载，且每个 case 的首末同实现 fixed_A/fixed_B 可能漂移；主占比取同形状运行后的 fixed_B，A/B 差保留在表中。这些百分比解释构成，不作为新一轮层收益或统计显著性结论.",
    "- 计时项遵循嵌套关系：完整 layer1 = KDA attention + MoE + layer boundary；KDA attention = 输入投影 + 卷积 + KDA 准备 + core + 输出 norm/投影 + 其余 attention。MoE 内部子项又包含在 MoE 中，不与父项重复相加。",
    "- 目前未有直接硬件计数器证明特定模块的 cache miss 或 AMX 利用率；这份报告是耗时归因，不把时间占比自动等同于硬件瓶颈。",
    "",
    "原始诊断：profile_diag_v1/profile.jsonl、geometry.jsonl、status.json；程序与 SHA256 在 profile_diag_v1/manifest.json。完整复算值见 breakdown.json 和 category_shares.csv。",
    "",
])
(OUT / "REPORT.md").write_text("\n".join(md))
print("LAYER1 PREFILL BREAKDOWN COMPLETE", OUT, len(arms), "arms", flush=True)
