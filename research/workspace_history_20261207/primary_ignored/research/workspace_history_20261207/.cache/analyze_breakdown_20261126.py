"""Join frozen unprofiled results to a separate instrumented serving diagnosis."""
from pathlib import Path
from collections import defaultdict
import csv
import datetime
import hashlib
import json
import math
import statistics
import sys

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
CAMPAIGN = ROOT / "reports/kda_system/serving_layer_ablation_20261126"
SERVE = CAMPAIGN / "a3b_e2e_v2"
OUT = CAMPAIGN / "timing_breakdown_20261126"
DIAG = OUT / "profile_diag_v1"
assert json.loads((SERVE / "AUDIT.json").read_text())["complete"]
assert json.loads((DIAG / "status.json").read_text())["complete"]

def read(path):
    return json.loads(Path(path).read_text())

def lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")

def gm(values):
    return statistics.geometric_mean(values)

def mean(values):
    return statistics.mean(values)

def f(value, decimals=1):
    return f"{value:,.{decimals}f}"

def pct(value, decimals=1):
    return f"{value * 100:.{decimals}f}%"

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

kernel_layer = read(CAMPAIGN / "kernel_layer_summary.json")
assert kernel_layer["complete"]
k3 = []
for case, row in kernel_layer["k3_layer"].items():
    m = row["metrics"]
    base = {name: m[name]["baseline_median_ms"] for name in ("layer_ms", "prepare_ms", "core_ms", "finish_ms")}
    opt = {name: m[name]["optimized_median_ms"] for name in base}
    t = base["layer_ms"]
    core_delta = base["core_ms"] - opt["core_ms"]
    k3.append({
        "case": case,
        "baseline_ms": base,
        "optimized_ms": opt,
        "baseline_core_share": base["core_ms"] / t,
        "core_only_predicted_gain": t / (t - core_delta),
        "core_elimination_ceiling": t / (t - base["core_ms"]),
        "observed_layer_paired_gm": m["layer_ms"]["paired_gm"],
        "observed_core_paired_gm": m["core_ms"]["paired_gm"],
        "accepted_reps": row["accepted_reps"],
    })

analysis = read(SERVE / "analysis.json")
status = read(SERVE / "status.json")
assert analysis["complete"] and status["complete"]
geo = defaultdict(list)
for file in sorted(SERVE.glob("geometry_r*.jsonl")):
    for record in lines(file):
        geo[record["measurement"]].append(record)
rows = defaultdict(dict)
for row in status["rows"]:
    key = (row["case"], row["rep"])
    assert row["label"] not in rows[key]
    rows[key][row["label"]] = row
assert len(rows) == 18
gkeys = ("kda_core_ns", "kda_prepare_ns", "layer1_ns", "layer1_core_ns", "layer1_prepare_ns")

def gsum(measurement, key, mode=None):
    found = geo[measurement]
    assert found, measurement
    return sum(r[key] for r in found if mode is None or r["mode"] == mode) / 1e6

def arm_g(group, label, key, mode=None):
    return gsum(group[label]["measurement"], key, mode)

serving_pairs = defaultdict(list)
for (case, rep), group in rows.items():
    assert set(group) == {"fixed_A", "fixed_B", "fixed_optimized"}
    assert all(geo[group[label]["measurement"]] for label in group)
    base_cohort = mean([group[label]["elapsed_ms"] for label in ("fixed_A", "fixed_B")])
    opt_cohort = group["fixed_optimized"]["elapsed_ms"]
    base_core = mean([arm_g(group, label, "kda_core_ns") for label in ("fixed_A", "fixed_B")])
    opt_core = arm_g(group, "fixed_optimized", "kda_core_ns")
    core_saved = base_core - opt_core
    assert base_cohort > base_core > 0 and opt_cohort > opt_core > 0
    phases = {}
    for phase, mode in (("prefill", 1), ("decode", 2)):
        base_layer = mean([arm_g(group, label, "layer1_ns", mode) for label in ("fixed_A", "fixed_B")])
        opt_layer = arm_g(group, "fixed_optimized", "layer1_ns", mode)
        base_layer_core = mean([arm_g(group, label, "layer1_core_ns", mode) for label in ("fixed_A", "fixed_B")])
        opt_layer_core = arm_g(group, "fixed_optimized", "layer1_core_ns", mode)
        assert base_layer >= base_layer_core and opt_layer >= opt_layer_core
        phases[phase] = {
            "baseline_layer1_ms": base_layer,
            "optimized_layer1_ms": opt_layer,
            "baseline_layer1_core_ms": base_layer_core,
            "optimized_layer1_core_ms": opt_layer_core,
            "baseline_layer1_core_share": base_layer_core / base_layer,
            "core_only_predicted_gain": base_layer / (base_layer - base_layer_core + opt_layer_core),
            "observed_layer1_gain": base_layer / opt_layer,
        }
    serving_pairs[case].append({
        "rep": rep,
        "baseline_cohort_ms": base_cohort,
        "optimized_cohort_ms": opt_cohort,
        "baseline_core_ms": base_core,
        "optimized_core_ms": opt_core,
        "baseline_core_share": base_core / base_cohort,
        "core_saved_ms": core_saved,
        "core_only_predicted_gain": base_cohort / (base_cohort - core_saved),
        "core_elimination_ceiling": base_cohort / (base_cohort - base_core),
        "observed_cohort_gain": base_cohort / opt_cohort,
        "phases": phases,
    })
for v in serving_pairs.values():
    v.sort(key=lambda row: row["rep"])

serving = []
for result in analysis["results"]:
    case = result["case"]
    m = result["metrics"]
    pair = serving_pairs[case]
    assert len(pair) == 3
    measured = gm(p["observed_cohort_gain"] for p in pair)
    assert abs(measured - m["cohort_elapsed_ms"]["paired_GM"]) < 1e-8, (case, measured, m["cohort_elapsed_ms"]["paired_GM"])
    serving.append({
        "case": case,
        "input_lengths": result["lengths"],
        "batch_size": result["B"],
        "baseline_cohort_median_ms": m["cohort_elapsed_ms"]["baseline_ms"],
        "optimized_cohort_median_ms": m["cohort_elapsed_ms"]["optimized_ms"],
        "baseline_core_median_ms": m["total_core_ms"]["baseline_ms"],
        "optimized_core_median_ms": m["total_core_ms"]["optimized_ms"],
        "baseline_core_share_median": m["total_core_ms"]["baseline_ms"] / m["cohort_elapsed_ms"]["baseline_ms"],
        "core_only_predicted_paired_gm": gm(p["core_only_predicted_gain"] for p in pair),
        "core_elimination_ceiling_paired_gm": gm(p["core_elimination_ceiling"] for p in pair),
        "observed_cohort_paired_gm": measured,
        "observed_request_e2e_paired_gm": m["e2e_ms"]["paired_GM"],
        "prefill_core_paired_gm": m["prefill_core_ms"]["paired_GM"],
        "decode_core_paired_gm": m["decode_core_ms"]["paired_GM"],
        "total_core_paired_gm": m["total_core_ms"]["paired_GM"],
        "layer1": {
            phase: {
                "baseline_median_ms": m[phase + "_layer1_ms"]["baseline_ms"],
                "baseline_core_median_ms": m[phase + "_layer1_core_ms"]["baseline_ms"],
                "optimized_core_median_ms": m[phase + "_layer1_core_ms"]["optimized_ms"],
                "baseline_core_share_median": m[phase + "_layer1_core_ms"]["baseline_ms"] / m[phase + "_layer1_ms"]["baseline_ms"],
                "core_only_predicted_paired_gm": gm(p["phases"][phase]["core_only_predicted_gain"] for p in pair),
                "observed_layer1_paired_gm": m[phase + "_layer1_ms"]["paired_GM"],
            }
            for phase in ("prefill", "decode")
        },
        "pairs": pair,
    })

paired_serving = [pair for row in serving for pair in row["pairs"]]
profile_status = read(DIAG / "status.json")
diag_plan = read(DIAG / "plan.json")
source_containers = read(SERVE / "service_before.json")
benchmark_container = next(row for row in source_containers if row["name"] == "/amx-a3b-bench")
profiles = defaultdict(list)
for record in lines(DIAG / "profile.jsonl"):
    profiles[record["measurement"]].append(record)
profile_geos = defaultdict(list)
for record in lines(DIAG / "geometry.jsonl"):
    profile_geos[record["measurement"]].append(record)
timers = (
    "model_forward_ns", "model_body_ns", "decoder_layers_ns",
    "moe_ns", "moe_router_ns", "moe_topk_ns", "moe_routed_ns", "moe_shared_ns",
    "kda_attention_ns", "kda_core_ns", "kda_prepare_ns",
    "conv_prefill_ns", "conv_decode_ns", "kda_output_norm_ns",
)
projection_names = (
    "q_proj", "k_proj", "v_proj", "o_proj", "f_proj", "g_proj",
    "b_proj", "beta_proj", "f_a_proj", "f_b_proj", "g_a_proj", "g_b_proj",
)
def summarize_profile(row):
    measurement = row["measurement"]
    records = profiles[measurement]
    assert records, measurement
    out = {
        "case": row["case"],
        "label": row["label"],
        "arm": row["label"],
        "measurement": measurement,
        "cohort_elapsed_ms": row["elapsed_ms"],
        "forward_count": len(records),
    }
    out["mode_counts"] = {str(mode): sum(r["mode"] == mode for r in records) for mode in (1, 2)}
    for key in timers:
        out[key.removesuffix("_ns") + "_ms"] = sum(r.get(key, 0) for r in records) / 1e6
    out["kda_projections_ms"] = sum(
        r.get("kda_" + name + "_ns", 0)
        for r in records for name in projection_names
    ) / 1e6
    out["convolutions_ms"] = out["conv_prefill_ms"] + out["conv_decode_ms"]
    out["outside_model_forward_ms"] = out["cohort_elapsed_ms"] - out["model_forward_ms"]
    out["non_decoder_model_ms"] = out["model_forward_ms"] - out["decoder_layers_ms"]
    out["other_decoder_ms"] = out["decoder_layers_ms"] - out["moe_ms"] - out["kda_attention_ms"]
    out["kda_attention_noncore_ms"] = out["kda_attention_ms"] - out["kda_core_ms"]
    out["kda_attention_other_ms"] = (
        out["kda_attention_noncore_ms"] - out["kda_projections_ms"]
        - out["convolutions_ms"] - out["kda_prepare_ms"]
        - out["kda_output_norm_ms"]
    )
    out["moe_other_ms"] = out["moe_ms"] - sum(
        out[key] for key in ("moe_router_ms", "moe_topk_ms", "moe_routed_ms", "moe_shared_ms")
    )
    assert out["kda_attention_other_ms"] >= -0.01, (measurement, "KDA subcomponents overlap")
    assert out["moe_other_ms"] >= -0.01, (measurement, "MoE subcomponents overlap")
    # All published flat categories are nonoverlapping along the hook call tree.
    flat_keys = (
        "outside_model_forward_ms", "non_decoder_model_ms", "other_decoder_ms",
        "moe_ms", "kda_attention_noncore_ms", "kda_core_ms",
    )
    assert all(out[key] >= -0.01 for key in flat_keys), (measurement, {k: out[k] for k in flat_keys})
    assert abs(sum(out[key] for key in flat_keys) - out["cohort_elapsed_ms"]) < 1e-6
    geometry_core = sum(r["kda_core_ns"] for r in profile_geos[measurement]) / 1e6
    assert abs(geometry_core - out["kda_core_ms"]) < 1e-6
    phases = {}
    for phase, mode in (("prefill", 1), ("decode", 2)):
        selected = [r for r in records if r["mode"] == mode]
        phases[phase] = {
            "forwards": len(selected),
            **{
                key.removesuffix("_ns") + "_ms": sum(r.get(key, 0) for r in selected) / 1e6
                for key in timers
            },
        }
    out["phases"] = phases
    return out

profile_rows = [summarize_profile(row) for row in profile_status["rows"]]
profile_groups = defaultdict(dict)
for row in profile_rows:
    profile_groups[row["case"]][row["label"]] = row
assert set(profile_groups) == {"M_B1", "M_B8_equal"}
flat_timers = (
    "cohort_elapsed_ms", "model_forward_ms", "outside_model_forward_ms",
    "non_decoder_model_ms", "decoder_layers_ms", "other_decoder_ms",
    "moe_ms", "kda_attention_ms", "kda_attention_noncore_ms", "kda_core_ms",
    "kda_prepare_ms", "kda_projections_ms", "convolutions_ms",
    "kda_output_norm_ms", "kda_attention_other_ms",
    "moe_router_ms", "moe_topk_ms", "moe_routed_ms", "moe_shared_ms", "moe_other_ms",
)
profile_summary = []
for case in ("M_B1", "M_B8_equal"):
    group = profile_groups[case]
    assert set(group) == {"fixed_A", "fixed_B", "fixed_optimized"}
    baseline = {"case": case, "arm": "baseline_A_B_mean"}
    candidate = {"case": case, "arm": "final_AMX"}
    for key in flat_timers:
        baseline[key] = mean([group[label][key] for label in ("fixed_A", "fixed_B")])
        candidate[key] = group["fixed_optimized"][key]
    for phase in ("prefill", "decode"):
        baseline[phase] = {
            key: mean([group[label]["phases"][phase][key] for label in ("fixed_A", "fixed_B")])
            for key in group["fixed_A"]["phases"][phase]
        }
        candidate[phase] = group["fixed_optimized"]["phases"][phase]
    baseline["aa_cohort_relative_difference"] = (
        abs(group["fixed_A"]["cohort_elapsed_ms"] - group["fixed_B"]["cohort_elapsed_ms"])
        / baseline["cohort_elapsed_ms"]
    )
    baseline["aa_model_forward_relative_difference"] = (
        abs(group["fixed_A"]["model_forward_ms"] - group["fixed_B"]["model_forward_ms"])
        / baseline["model_forward_ms"]
    )
    assert [r["output_sha256"] for r in next(x for x in profile_status["rows"] if x["measurement"] == group["fixed_A"]["measurement"])["requests"]] == [
        r["output_sha256"] for r in next(x for x in profile_status["rows"] if x["measurement"] == group["fixed_B"]["measurement"])["requests"]
    ]
    profile_summary.extend((baseline, candidate))

result = {
    "complete": True,
    "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "sources": {
        "kernel_layer_summary_sha256": sha(CAMPAIGN / "kernel_layer_summary.json"),
        "serving_analysis_sha256": sha(SERVE / "analysis.json"),
        "serving_status_sha256": sha(SERVE / "status.json"),
        "profile_status_sha256": sha(DIAG / "status.json"),
        "profile_script_sha256": sha(ROOT / "research/kda_system/serving_layer_ablation_20261126/diagnostic_profile.py"),
    },
    "reproducibility": {
        "benchmark_container_image_digest": benchmark_container["image"],
        "benchmark_container_cpuset": benchmark_container["cpus"],
        "sglang_version": profile_status["server"]["model_info"]["version"],
        "sglang_source_sha256": diag_plan["sglang_source_sha256"],
        "model_revision": diag_plan["model_revision"],
        "servegen_source_revision": diag_plan["source_revision"],
        "launch_command": profile_status["server"]["command"],
        "launch_env": profile_status["server"]["env"],
        "affinity": profile_status["server"]["affinity"],
        "validation": {
            "profile_status_complete": profile_status["complete"],
            "profile_forward_records": profile_status["profile_forward_records"],
            "same_baseline_output_hashes_matched": True,
        },
    },
    "method": {
        "k3": "Published per-metric medians and paired process GM; phase medians need not sum exactly.",
        "serving": "All KDA core clocks summed per whole cohort, divided by cohort completion wall time; three process-local baseline A/B averages paired with final AMX, then geometric mean.",
        "core_only_prediction": "T_baseline / (T_baseline - (KDA_core_baseline - KDA_core_final)), holding all other measured time fixed.",
        "profile": "Separate opt-in stage-clock diagnosis. Nested hooks are flattened by subtraction into six disjoint wall-clock categories. Do not use its elapsed time as the unprofiled latency headline.",
    },
    "k3": k3,
    "serving": serving,
    "profile": {
        "source": str(DIAG.relative_to(ROOT)),
        "profile_forward_records": profile_status["profile_forward_records"],
        "raw_arms": profile_rows,
        "baseline_candidate_summary": profile_summary,
    },
}
write(OUT / "breakdown.json", result)

with (OUT / "profile_breakdown.csv").open("w", newline="") as file:
    columns = ("case", "arm") + flat_timers
    writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(profile_rows)

md = [
    "# KDA kernel、decoder layer 与 serving 耗时拆解",
    "",
    "本报告复用 2026-11-26 的 Kimi-K3 layer0 和 Kimi-Linear-48B-A3B serving 主实验；只对原有 M_B1 与 M_B8_equal 做了独立的模块级诊断。主结果来自无阶段 profile 的三次独立进程配对；诊断时钟有插桩开销，不替代主结果。",
    "",
    "## 1. Kimi-K3 完整 decoder layer0",
    "",
    "|负载|基线完整层 ms|prepare ms|KDA core ms（占层）|finish ms|AMX core ms|仅 core 变化预测层收益|实测层收益|",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
]
for x in k3:
    b = x["baseline_ms"]
    q = x["optimized_ms"]
    md.append(
        f'|{x["case"]}|{f(b["layer_ms"])}|{f(b["prepare_ms"])}|'
        f'{f(b["core_ms"],3)}（{pct(x["baseline_core_share"])}）|'
        f'{f(b["finish_ms"])}|{f(q["core_ms"],3)}|'
        f'{f(x["core_only_predicted_gain"],3)}×|{f(x["observed_layer_paired_gm"],3)}×|'
    )
md.extend([
    "",
    "prepare 包含输入 norm、Q/K/V 与门控投影和短卷积；finish 包含 KDA 输出门控/投影、残差及 dense MLP。表内各阶段取各自中位数，因此与完整层中位数可能有轻微不相等。KDA core 只占基线层 1%–3%；即使 core 完全免费，完整层的理论上限也只有约 1.01–1.03×。",
    "",
    "## 2. A3B serving 主实验：whole-cohort 口径",
    "",
    "|负载|基线 cohort ms|基线 KDA core ms（占比）|AMX KDA core ms|仅 core 变化预测 cohort 收益|实测 cohort 收益|实测请求 E2E 收益|",
    "|---|---:|---:|---:|---:|---:|---:|",
])
for x in serving:
    md.append(
        f'|{x["case"]}|{f(x["baseline_cohort_median_ms"])}|'
        f'{f(x["baseline_core_median_ms"])}（{pct(x["baseline_core_share_median"])}）|'
        f'{f(x["optimized_core_median_ms"])}|'
        f'{f(x["core_only_predicted_paired_gm"],3)}×|'
        f'{f(x["observed_cohort_paired_gm"],3)}×|'
        f'{f(x["observed_request_e2e_paired_gm"],3)}×|'
    )
md.extend([
    "",
    "cohort ms 是从一组请求一起提交到最后一条完成的墙钟时间，KDA core ms 是这段期间所有实际 forward 的 KDA core 累计。B8 的“请求 E2E”先取组内请求中位数，约 34.2 s；同组完成墙钟中位数约 46.7 s。计算 core 占比必须使用 cohort 墙钟。预测值按每个进程的 baseline A/B 均值与 AMX 配对后取几何平均。",
    "",
    f'六种负载的基线 core 占比为 {pct(min(x["baseline_core_share_median"] for x in serving))}–{pct(max(x["baseline_core_share_median"] for x in serving))}。所有 18 组配对的 prefill core 几何平均为 {f(analysis["full_GMs"]["prefill_core_ms"],3)}×，decode core 为 {f(analysis["full_GMs"]["decode_core_ms"],3)}×，两阶段累计 core 为 {f(analysis["full_GMs"]["total_core_ms"],3)}×；每条请求生成 128 token，decode 会稀释 prefill 的约 2×收益。',
    "",
    f'按 18 组实际 core 节省量，若其余耗时固定，cohort 几何平均只应达到 {f(gm(p["core_only_predicted_gain"] for p in paired_serving),3)}×；即使全部 KDA core 零耗时，上限约 {f(gm(p["core_elimination_ceiling"] for p in paired_serving),3)}×。实测 cohort 为 {f(analysis["full_GMs"]["cohort_elapsed_ms"],3)}×，请求 E2E 为 {f(analysis["full_GMs"]["e2e_ms"],3)}×。',
    "",
    "仅 core 变化的预测大多低于 2%。B8 的 cohort 实测 1.084×，而删除全部 KDA core 的上限约 1.028×；请求 E2E 为 1.110×，三进程比值 0.999/1.188/1.152。超出 core 上限的部分不能直接归给 core。M_B4_ragged 的 cohort 配对几何平均甚至略慢于 baseline，说明非 core 的时延变化足以盖过几百毫秒的 core 节省。最终 AMX 与 baseline 的输出序列仅 24/57 条完全一致，输出路径及 MoE 路由可能变化；主实验没有直接记录专家选择，不能据此断言具体路由是 B8 收益来源。",
    "",
    "### A3B 的 layer1（第一个 KDA/MoE layer）prefill",
    "",
    "|负载|基线 layer1 ms|layer1 内基线 KDA core ms（占比）|AMX core ms|仅 core 变化预测 layer1 收益|实测 layer1 收益|",
    "|---|---:|---:|---:|---:|---:|",
])
for x in serving:
    p = x["layer1"]["prefill"]
    md.append(
        f'|{x["case"]}|{f(p["baseline_median_ms"])}|'
        f'{f(p["baseline_core_median_ms"],2)}（{pct(p["baseline_core_share_median"])}）|'
        f'{f(p["optimized_core_median_ms"],2)}|'
        f'{f(p["core_only_predicted_paired_gm"],3)}×|'
        f'{f(p["observed_layer1_paired_gm"],3)}×|'
    )
md.extend([
    "",
    "layer1 的子毫秒到数十毫秒 core 节省经常被该层其余算子和跨进程波动盖住；六负载的 prefill layer1 若仅 core 变化预计 "
    + f'{f(gm(p["phases"]["prefill"]["core_only_predicted_gain"] for p in paired_serving),3)}×，实测配对 GM 为 {f(analysis["full_GMs"]["prefill_layer1_ms"],3)}×。layer1 时钟是 serving 内实际 forward 的累计，不等于独立的 K3 dense layer0。',
    "",
    "## 3. 单独的模块级 profile（仅诊断）",
    "",
    "以下时钟都在开启阶段插桩的独立进程内采集。fixed_A/fixed_B 是同一 baseline 实现的前后复测，fixed_optimized 是 AMX；逐行列出以显示诊断漂移。每行六列按调用栈相减形成不重叠的分量，合计为左侧 cohort 墙钟。'服务/其他' 包含调度、采样、HTTP/streaming 与模型调用间隙；'模型非 decoder' 包含 embedding、final norm、LM head 等；'decoder 其他' 包含非 KDA attention、残差、norm 及未单列算子；'KDA 非 core' 包含投影、卷积、参数准备、门控和输出处理。",
    "",
    "|负载|实现|cohort ms|服务/其他 ms|模型非 decoder ms|decoder 其他 ms|MoE ms|KDA 非 core ms|KDA core ms|",
    "|---|---|---:|---:|---:|---:|---:|---:|---:|",
])
for x in profile_rows:
    md.append(
        f'|{x["case"]}|{x["arm"]}|{f(x["cohort_elapsed_ms"])}|'
        f'{f(x["outside_model_forward_ms"])}|{f(x["non_decoder_model_ms"])}|'
        f'{f(x["other_decoder_ms"])}|{f(x["moe_ms"])}|'
        f'{f(x["kda_attention_noncore_ms"])}|{f(x["kda_core_ms"])}|'
    )
md.extend([
    "",
    "### KDA attention 内部（同一诊断进程）",
    "",
    "|负载|实现|KDA attention ms|短卷积 ms|core 前参数准备 ms|输出 RMS gate ms|已计时输出投影 ms|其余 attention ms|KDA core ms|",
    "|---|---|---:|---:|---:|---:|---:|---:|---:|",
])
for x in profile_rows:
    md.append(
        f'|{x["case"]}|{x["arm"]}|{f(x["kda_attention_ms"])}|'
        f'{f(x["convolutions_ms"])}|{f(x["kda_prepare_ms"])}|'
        f'{f(x["kda_output_norm_ms"])}|{f(x["kda_projections_ms"])}|'
        f'{f(x["kda_attention_other_ms"])}|{f(x["kda_core_ms"])}|'
    )
md.extend([
    "",
    "其余 attention 包含当前插桩未单列的 fused QKV/FG 投影、张量变形及其他调用开销；已计时输出投影在当前模型路径上是 o_proj。子项按嵌套调用相减，和总 KDA attention 相等。",
    "",
    "### MoE 内部（同一诊断进程）",
    "",
    "|负载|实现|MoE ms|routed experts ms|shared experts ms|router ms|top-k ms|其余 MoE ms|",
    "|---|---|---:|---:|---:|---:|---:|---:|",
])
for x in profile_rows:
    md.append(
        f'|{x["case"]}|{x["arm"]}|{f(x["moe_ms"])}|'
        f'{f(x["moe_routed_ms"])}|{f(x["moe_shared_ms"])}|'
        f'{f(x["moe_router_ms"])}|{f(x["moe_topk_ms"])}|'
        f'{f(x["moe_other_ms"])}|'
    )
md.extend([
    "",
    "### profile 内的 prefill / decode 拆分",
    "",
    "|负载|实现|阶段|model forward ms|MoE ms|KDA attention ms|其中 KDA core ms|",
    "|---|---|---|---:|---:|---:|---:|",
])
for x in profile_rows:
    for phase in ("prefill", "decode"):
        p = x["phases"][phase]
        md.append(
            f'|{x["case"]}|{x["arm"]}|{phase}|{f(p["model_forward_ms"])}|'
            f'{f(p["moe_ms"])}|{f(p["kda_attention_ms"])}|{f(p["kda_core_ms"])}|'
        )
md.extend([
    "",
    "profile 的模块时钟可用于定位占比，不能与无插桩的主实验绝对时延或收益直接拼接；SGLang 的采样和调度部分在模型 forward 之外，未进一步细分。baseline A/B 的 profile cohort 相对差异分别为 "
    + ", ".join(f'{x["case"]} {pct(x["aa_cohort_relative_difference"])}' for x in profile_summary if x["arm"] == "baseline_A_B_mean")
    + "。B8 首次 baseline 与复测相差很大，profile 的候选/基线绝对差不作收益归因；这组数据仅定位时间分布。该独立诊断只有一次模型加载，不构成新的 serving 性能复验。",
    "",
    f'诊断环境：Docker 镜像 {result["reproducibility"]["benchmark_container_image_digest"]}；SGLang {result["reproducibility"]["sglang_version"]}；A3B 模型 revision {result["reproducibility"]["model_revision"]}；64 个物理核各一个 worker。完整启动命令、环境、源码文件 SHA256 和验证结果在 breakdown.json。',
    "",
    "原始数据及审计：a3b_e2e_v2/analysis.json、a3b_e2e_v2/cohorts.jsonl、a3b_e2e_v2/geometry_r*.jsonl、kernel_layer_summary.json；本诊断原始记录在 timing_breakdown_20261126/profile_diag_v1。逐配对计算见 breakdown.json，profile 六分量见 profile_breakdown.csv。",
    "",
])
(OUT / "BREAKDOWN.md").write_text("\n".join(md))
print("BREAKDOWN COMPLETE", OUT / "BREAKDOWN.md", len(profile_status["rows"]), "profile cohorts", flush=True)
