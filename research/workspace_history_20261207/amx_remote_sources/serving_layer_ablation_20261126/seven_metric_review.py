"""Seven-metric review of the frozen A3B serving campaign.

Derived analysis only. The measured source campaign and its audit are immutable.
Run inside the benchmark Docker container with /workspace mounted.
"""
from pathlib import Path
from collections import defaultdict
import csv
import datetime
import hashlib
import json
import math
import statistics

ROOT = Path("/workspace")
assert Path("/.dockerenv").exists()
SOURCE = ROOT / "reports/kda_system/serving_layer_ablation_20261126/a3b_e2e_v2"
OUT = ROOT / "reports/kda_system/serving_layer_ablation_20261126/seven_metric_review_20261126"
NAMES = (
    "prefill-kernel",
    "prefill-KDA-layer",
    "e2e-prefill",
    "decode-kernel",
    "decode-KDA-layer",
    "e2e-decode",
    "e2e-total",
)
LAYER = 1

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def gm(items):
    values = list(items)
    assert values and all(value > 0 for value in values)
    return math.exp(statistics.mean(math.log(value) for value in values))

plan = read(SOURCE / "plan.json")
status = read(SOURCE / "status.json")
analysis = read(SOURCE / "analysis.json")
audit = read(SOURCE / "AUDIT.json")
assert status["complete"] and analysis["complete"] and audit["complete"]
assert analysis["completed_cohorts"] == 54 and analysis["complete_pairs"] == 18
assert len(status["rows"]) == 54 and len(plan["cases"]) == 6
assert plan["controlled_output_tokens"] == 128
assert plan["labels"] == ["fixed_A", "fixed_B", "fixed_optimized"]
assert plan["selected_layer"].startswith("Kimi-Linear")

geometry = defaultdict(list)
for path in sorted(SOURCE.glob("geometry_r*.jsonl")):
    for raw in path.read_text().splitlines():
        if raw.strip():
            record = json.loads(raw)
            geometry[record["measurement"]].append(record)

def median_e2e_requests(requests):
    ranked = sorted(requests, key=lambda row: (row["e2e_ms"], row["request"]))
    n = len(ranked)
    selected = ranked[(n - 1) // 2:n // 2 + 1]
    assert len(selected) == 1 if n % 2 else len(selected) == 2
    return selected

def collect(row):
    records = geometry[row["measurement"]]
    assert records and all(record["mode"] in (1, 2) for record in records)
    assert all(record["kda_calls"] == 20 for record in records)
    assert all(record["layer1_calls"] == 1 for record in records)
    assert all(record["layer1_core_ns"] <= record["layer1_ns"] for record in records)
    selected = median_e2e_requests(row["requests"])
    e2e_prefill = statistics.mean(request["ttft_ms"] for request in selected)
    e2e_decode = statistics.mean(
        request["e2e_ms"] - request["ttft_ms"] for request in selected
    )
    e2e_total = statistics.mean(request["e2e_ms"] for request in selected)
    assert abs(e2e_prefill + e2e_decode - e2e_total) < 1e-8
    assert abs(e2e_total - statistics.median(request["e2e_ms"] for request in row["requests"])) < 1e-8
    value = {
        "case": row["case"],
        "rep": row["rep"],
        "label": row["label"],
        "measurement": row["measurement"],
        "offered_batch": row["offered_cohort_size"],
        "selected_requests": [request["request"] for request in selected],
        "metrics_ms": {
            "prefill-kernel": sum(record["layer1_core_ns"] for record in records if record["mode"] == 1) / 1e6,
            "prefill-KDA-layer": sum(record["layer1_ns"] for record in records if record["mode"] == 1) / 1e6,
            "e2e-prefill": e2e_prefill,
            "decode-kernel": sum(record["layer1_core_ns"] for record in records if record["mode"] == 2) / 1e6,
            "decode-KDA-layer": sum(record["layer1_ns"] for record in records if record["mode"] == 2) / 1e6,
            "e2e-decode": e2e_decode,
            "e2e-total": e2e_total,
        },
        "supplement_ms": {
            "all_kda_prefill_core": sum(record["kda_core_ns"] for record in records if record["mode"] == 1) / 1e6,
            "all_kda_decode_core": sum(record["kda_core_ns"] for record in records if record["mode"] == 2) / 1e6,
            "cohort_elapsed": row["elapsed_ms"],
            "independent_request_ttft_median": statistics.median(request["ttft_ms"] for request in row["requests"]),
        },
        "output_hashes": {request["request"]: request["output_sha256"] for request in row["requests"]},
    }
    assert all(value["metrics_ms"][name] > 0 for name in NAMES)
    return value

arms = [collect(row) for row in status["rows"]]
cells = defaultdict(dict)
for row in arms:
    key = (row["case"], row["rep"])
    assert row["label"] not in cells[key]
    cells[key][row["label"]] = row
assert len(cells) == 18
pairs = []
for (case, rep), group in sorted(cells.items()):
    assert set(group) == set(plan["labels"])
    A, B, Q = (group[label] for label in plan["labels"])
    assert A["output_hashes"] == B["output_hashes"]
    pair = {
        "case": case,
        "rep": rep,
        "A_B_output_identical": True,
        "metric_rows": {},
    }
    for name in NAMES:
        baseline = statistics.mean((A["metrics_ms"][name], B["metrics_ms"][name]))
        optimized = Q["metrics_ms"][name]
        pair["metric_rows"][name] = {
            "baseline_A_ms": A["metrics_ms"][name],
            "baseline_B_ms": B["metrics_ms"][name],
            "baseline_mean_ms": baseline,
            "optimized_ms": optimized,
            "gain": baseline / optimized,
            "AA_absolute_difference_ms": abs(A["metrics_ms"][name] - B["metrics_ms"][name]),
        }
    pairs.append(pair)

# Match the three previously published inclusive stage clocks and legacy E2E.
reference = {
    "prefill-kernel": "prefill_layer1_core_ms",
    "prefill-KDA-layer": "prefill_layer1_ms",
    "decode-kernel": "decode_layer1_core_ms",
    "decode-KDA-layer": "decode_layer1_ms",
    "e2e-total": "e2e_ms",
}
for new_name, old_name in reference.items():
    measured = gm(pair["metric_rows"][new_name]["gain"] for pair in pairs)
    assert abs(measured - analysis["full_GMs"][old_name]) < 1e-12, (new_name, old_name)

cases = []
flat = []
for case in plan["cases"]:
    case_id = case["case_id"]
    matched = [pair for pair in pairs if pair["case"] == case_id]
    assert len(matched) == 3
    metric_rows = []
    for name in NAMES:
        samples = [pair["metric_rows"][name] for pair in matched]
        item = {
            "case": case_id,
            "batch_size": case["batch_size"],
            "lengths": case["lengths"],
            "metric": name,
            "processes": len(samples),
            "baseline_median_ms": statistics.median(sample["baseline_mean_ms"] for sample in samples),
            "optimized_median_ms": statistics.median(sample["optimized_ms"] for sample in samples),
            "paired_gm": gm(sample["gain"] for sample in samples),
            "process_gain_min": min(sample["gain"] for sample in samples),
            "process_gain_max": max(sample["gain"] for sample in samples),
            "baseline_AA_abs_diff_median_ms": statistics.median(
                sample["AA_absolute_difference_ms"] for sample in samples
            ),
        }
        metric_rows.append(item)
        flat.append(item)
    cases.append({
        "case": case_id,
        "batch_size": case["batch_size"],
        "lengths": case["lengths"],
        "metric_rows": metric_rows,
    })
overall = {
    name: gm(pair["metric_rows"][name]["gain"] for pair in pairs)
    for name in NAMES
}
assert abs(overall["e2e-total"] - analysis["full_GMs"]["e2e_ms"]) < 1e-12

OUT.mkdir(parents=True, exist_ok=False)
source_containers = read(SOURCE / "service_before.json")
bench = next(row for row in source_containers if row["name"] == "/amx-a3b-bench")
result = {
    "complete": True,
    "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "metric_order": NAMES,
    "source": {
        "source_directory": str(SOURCE.relative_to(ROOT)),
        "plan_sha256": sha(SOURCE / "plan.json"),
        "status_sha256": sha(SOURCE / "status.json"),
        "analysis_sha256": sha(SOURCE / "analysis.json"),
        "audit_sha256": sha(SOURCE / "AUDIT.json"),
        "script_sha256": sha(__file__),
        "container_image_digest": bench["image"],
        "model_revision": plan["model_revision"],
        "selected_layer": plan["selected_layer"],
        "source_complete_pairs": 18,
        "source_cohorts": 54,
    },
    "definitions": {
        "prefill-kernel": "Sum of KDA recurrence core time in selected decoder layer1 for actual mode=1 forward calls in one offered cohort.",
        "prefill-KDA-layer": "Sum of complete inclusive decoder layer1 time for actual mode=1 forward calls in one offered cohort.",
        "e2e-prefill": "Submission-to-first-token TTFT for the same request(s) selected by median request E2E within the cohort; middle two requests are averaged for even batch sizes.",
        "decode-kernel": "Sum of KDA recurrence core time in selected decoder layer1 for actual mode=2 forward calls in one offered cohort.",
        "decode-KDA-layer": "Sum of complete inclusive decoder layer1 time for actual mode=2 forward calls in one offered cohort.",
        "e2e-decode": "First-token-to-completion latency of the same median-E2E request(s), including serving overhead.",
        "e2e-total": "Median request completion latency in the offered cohort; equals e2e-prefill + e2e-decode before cross-process aggregation.",
        "gain": "For each case and independent process, average fixed_A/fixed_B baseline ms, divide by fixed_optimized ms; geometric mean of ratios across processes.",
        "reported_ms": "Cross-process medians of paired baseline mean and optimized; independently taken medians need not sum.",
        "batch_scope": "Kernel and selected layer values are cumulative time across the offered batch. E2E values are median-request latency. Use cohort elapsed and all-KDA core for an Amdahl-style batch wall-clock attribution.",
    },
    "overall_paired_gm": overall,
    "cases": cases,
    "pairs": pairs,
    "arms": arms,
    "original_reference": {
        "legacy_TTFT_GM": analysis["full_GMs"]["ttft_ms"],
        "legacy_TPOT_GM": analysis["full_GMs"]["tpot_ms"],
        "legacy_e2e_total_GM": analysis["full_GMs"]["e2e_ms"],
        "all_KDA_prefill_core_GM": analysis["full_GMs"]["prefill_core_ms"],
        "all_KDA_decode_core_GM": analysis["full_GMs"]["decode_core_ms"],
    },
}
(OUT / "seven_metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
with (OUT / "seven_metrics.csv").open("w", newline="") as file:
    fields = (
        "case", "batch_size", "lengths", "metric", "processes",
        "baseline_median_ms", "optimized_median_ms", "paired_gm",
        "process_gain_min", "process_gain_max", "baseline_AA_abs_diff_median_ms",
    )
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    for item in flat:
        writer.writerow({**item, "lengths": json.dumps(item["lengths"])})

md = [
    "# KDA 七指标收益基线表",
    "",
    "数据来自已审计的 A3B serving 54 个 cohort / 18 个三臂配对 / 3 次独立模型加载；本文件只重新组织已有时钟，没有启动新性能实验。两臂共享模型、CPU 桥接和环境修复，仅 KDA core 版本不同。",
    "",
    "## 固定指标顺序与口径",
    "",
    "|顺序|指标|计时边界|",
    "|---:|---|---|",
    "|1|prefill-kernel|实际 prefill forward 中，选定的 A3B decoder layer1 的 KDA core 累计。|",
    "|2|prefill-KDA-layer|同一 layer1 的完整 inclusive prefill forward 累计，含 KDA attention、MoE 等。|",
    "|3|e2e-prefill|cohort 内按请求 E2E 排序取中位请求，从提交到其首 token 的时间；偶数 batch 取中间两条的均值。|",
    "|4|decode-kernel|实际 decode forward 中，同一 layer1 的 KDA core 累计。|",
    "|5|decode-KDA-layer|同一 layer1 的完整 inclusive decode forward 累计。|",
    "|6|e2e-decode|同一中位 E2E 请求从首 token 到完成的时间。|",
    "|7|e2e-total|该 cohort 请求 E2E 中位数；每个原始 cohort 内等于 e2e-prefill + e2e-decode。|",
    "",
    "e2e-prefill 含请求提交、调度、模型 prefill 与首 token 返回；e2e-decode 含后续模型 forward、采样和传输。它们是服务端到端的事件区间，不等于纯算子时间。B>1 时 kernel/layer 是批次累计时钟，E2E 是请求中位时延；跨边界做 Amdahl 归因需使用另存的 cohort 墙钟和所有 KDA core 累计。独立取跨进程中位数后，两阶段展示值可能不再严格相加。",
    "",
    "## 18 个配对的七指标几何平均收益",
    "",
    "|指标|baseline / AMX|",
    "|---|---:|",
]
for name in NAMES:
    md.append(f'|{name}|{overall[name]:.4f}×|')
md.extend([
    "",
    "每一项的 baseline 是同一模型加载中的 fixed_A/fixed_B 毫秒均值，再除以 fixed_optimized；先在进程内配对，再跨 18 组取几何平均。layer1 core 是七指标的 kernel 口径；先前全模型 20 个 KDA core 累计的 prefill/decode GM 分别是 "
    + f'{analysis["full_GMs"]["prefill_core_ms"]:.4f}× / {analysis["full_GMs"]["decode_core_ms"]:.4f}×，作为补充指标保留。',
    "",
    "## 各负载明细",
    "",
])
for case in cases:
    md.extend([
        f'### {case["case"]}（B={case["batch_size"]}，输入 tokens={case["lengths"]}）',
        "",
        "|指标|baseline 中位 ms|AMX 中位 ms|配对收益|三进程收益范围|",
        "|---|---:|---:|---:|---:|",
    ])
    for item in case["metric_rows"]:
        md.append(
            f'|{item["metric"]}|{item["baseline_median_ms"]:.3f}|'
            f'{item["optimized_median_ms"]:.3f}|{item["paired_gm"]:.4f}×|'
            f'{item["process_gain_min"]:.3f}–{item["process_gain_max"]:.3f}×|'
        )
    md.append("")
md.extend([
    "## 校验与使用限制",
    "",
    "- e2e-total 的每一组配对及 18 组 GM 与已发布的请求 E2E 完全一致；四项 layer1 的 core/layer 指标也与原分析对应值一致。",
    "- 所有原始 54 个 cohort、18 个配对和实际执行 batch 几何通过原 AUDIT；baseline A/B 的输出相同。AMX 与 baseline 的输出序列有不一致，额外的 E2E 变化不能自动归因于 core。",
    "- 先前 TTFT 是独立计算的请求 TTFT 中位数；这里的 e2e-prefill 选取 E2E 中位的同一请求，保证它与 e2e-decode、e2e-total 使用一致的请求边界。TPOT 继续作为辅助吞吐指标。",
    "- K3 单层实验只具备 kernel 与完整 layer 时钟；没有 K3 全模型 E2E 测量，七指标表中对应 E2E 项应记为 N/A。",
    "",
    "原始审计：reports/kda_system/serving_layer_ablation_20261126/a3b_e2e_v2/AUDIT.json。逐臂原始时钟与配对结果：seven_metrics.json；扁平结果：seven_metrics.csv。",
    "",
])
(OUT / "REPORT.md").write_text("\n".join(md))
print("SEVEN METRIC REVIEW COMPLETE", OUT, len(arms), len(pairs), flush=True)
