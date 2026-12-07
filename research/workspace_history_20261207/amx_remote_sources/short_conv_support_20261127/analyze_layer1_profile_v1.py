"""Analyze one A3B KDA layer profile into disjoint stage clocks."""
from pathlib import Path
from collections import defaultdict
import csv
import datetime
import hashlib
import json
import statistics

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
DEST = ROOT / "reports/kda_system/short_conv_support_20261127/a3b_layer1_profile_v1"
SOURCE = ROOT / "reports/kda_system/short_conv_support_20261127/a3b_common_conv_warm_v4"
status = json.loads((DEST / "status.json").read_text())
manifest = json.loads((DEST / "profile_manifest.json").read_text())
assert status["complete"] and manifest["complete"]
assert len(status["rows"]) == 9
assert len(status["validation"]["checks"]) == 3


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def ns_sum(records, name):
    return sum(row.get(name + "_ns", 0) for row in records) / 1e6


def summarize(records):
    x = dict(
        forwards=len(records),
        tokens=sum(row["tokens"] for row in records),
        layer=ns_sum(records, "layer1"),
        attn_boundary_prepare=ns_sum(records, "attn_boundary_prepare"),
        self_attn=ns_sum(records, "self_attn"),
        attn_boundary_finish=ns_sum(records, "attn_boundary_finish"),
        ffn_boundary_prepare=ns_sum(records, "ffn_boundary_prepare"),
        mlp=ns_sum(records, "mlp"),
        ffn_boundary_finish=ns_sum(records, "ffn_boundary_finish"),
        qkvbfg=ns_sum(records, "qkvbfg"),
        radix_attention=ns_sum(records, "radix_attention"),
        conv=ns_sum(records, "conv_prefill") + ns_sum(records, "conv_decode"),
        kda_prepare=ns_sum(records, "layer1_prepare"),
        kda_core=ns_sum(records, "layer1_core"),
        output_norm=ns_sum(records, "output_norm"),
        output_proj=ns_sum(records, "output_proj"),
        moe_shared=ns_sum(records, "moe_shared"),
        moe_gate=ns_sum(records, "moe_gate"),
        moe_topk=ns_sum(records, "moe_topk"),
        moe_routed=ns_sum(records, "moe_routed"),
        fused_proj_a=ns_sum(records, "proj_fused_qkvbfg_a_proj"),
        fused_proj_b=ns_sum(records, "proj_fused_fg_b_proj"),
    )
    x["other_radix"] = x["radix_attention"] - x["conv"] - x["kda_prepare"] - x["kda_core"]
    x["other_self_attn"] = (
        x["self_attn"] - x["qkvbfg"] - x["radix_attention"]
        - x["output_norm"] - x["output_proj"]
    )
    x["other_mlp"] = (
        x["mlp"] - x["moe_shared"] - x["moe_gate"] - x["moe_topk"] - x["moe_routed"]
    )
    x["other_layer"] = (
        x["layer"] - x["attn_boundary_prepare"] - x["self_attn"]
        - x["attn_boundary_finish"] - x["ffn_boundary_prepare"]
        - x["mlp"] - x["ffn_boundary_finish"]
    )
    x["qkvbfg_glue"] = x["qkvbfg"] - x["fused_proj_a"] - x["fused_proj_b"]
    flat = dict(
        attn_boundary_prepare=x["attn_boundary_prepare"],
        qkvbfg=x["qkvbfg"],
        short_conv=x["conv"],
        kda_prepare=x["kda_prepare"],
        kda_core=x["kda_core"],
        other_radix=x["other_radix"],
        output_norm=x["output_norm"],
        output_proj=x["output_proj"],
        other_self_attn=x["other_self_attn"],
        attn_boundary_finish=x["attn_boundary_finish"],
        ffn_boundary_prepare=x["ffn_boundary_prepare"],
        moe_shared=x["moe_shared"],
        moe_gate=x["moe_gate"],
        moe_topk=x["moe_topk"],
        moe_routed=x["moe_routed"],
        other_mlp=x["other_mlp"],
        ffn_boundary_finish=x["ffn_boundary_finish"],
        other_layer=x["other_layer"],
    )
    for key, value in flat.items():
        assert value >= -0.25, (key, value)
    assert abs(sum(flat.values()) - x["layer"]) < 1e-5
    assert x["layer"] > x["self_attn"] > x["radix_attention"] > 0
    assert x["qkvbfg"] >= x["fused_proj_a"] + x["fused_proj_b"] - 0.25
    x["flat"] = flat
    return x


profiles = defaultdict(list)
geometries = defaultdict(list)
for record in read_lines(DEST / "profile.jsonl"):
    profiles[record["measurement"]].append(record)
for record in read_lines(DEST / "geometry.jsonl"):
    geometries[record["measurement"]].append(record)
rows = {(row["rep"], row["label"]): row for row in status["rows"]}
assert len(rows) == 9
by_arm = {}
for (rep, label), row in rows.items():
    records = profiles[row["measurement"]]
    geometry = geometries[row["measurement"]]
    assert len(records) == len(geometry)
    assert all(item["layer1_calls"] == 1 for item in records)
    assert all(item["layer1_core_calls"] == 1 for item in records)
    assert all(item["torch_threads"] == 64 for item in records)
    phases = {}
    for phase, mode in (("prefill", 1), ("decode", 2)):
        selected = [item for item in records if item["mode"] == mode]
        assert selected, (row["measurement"], phase)
        phases[phase] = summarize(selected)
    by_arm[(rep, label)] = dict(
        rep=rep, label=label, measurement=row["measurement"],
        profile_forwards=len(records), phases=phases,
        outputs={item["request"]: item["output_sha256"] for item in row["requests"]},
    )

checks = status["validation"]["checks"]
valid = [
    row["rep"] for row in checks
    if row["baseline_geometry_match"] and row["candidate_geometry_match"]
]
assert valid, "No fully geometry-matched repetition for paired comparison"
flat_names = tuple(by_arm[(valid[0], "reference_A")]["phases"]["prefill"]["flat"])
summary = {}
for phase in ("prefill", "decode"):
    reps = []
    for rep in valid:
        a = by_arm[(rep, "reference_A")]["phases"][phase]
        b = by_arm[(rep, "reference_B")]["phases"][phase]
        c = by_arm[(rep, "core_only")]["phases"][phase]
        assert a["forwards"] == b["forwards"] == c["forwards"]
        baseline = {key: (a["flat"][key] + b["flat"][key]) / 2 for key in flat_names}
        baseline_layer = (a["layer"] + b["layer"]) / 2
        candidate_layer = c["layer"]
        baseline_core = (a["kda_core"] + b["kda_core"]) / 2
        core_prediction = baseline_layer / (
            baseline_layer - baseline_core + c["kda_core"]
        )
        reps.append(dict(
            rep=rep, forwards=a["forwards"],
            baseline_layer_ms=baseline_layer,
            candidate_layer_ms=candidate_layer,
            observed_layer_ratio=baseline_layer / candidate_layer,
            baseline_core_ms=baseline_core,
            candidate_core_ms=c["kda_core"],
            core_only_amdahl_ratio=core_prediction,
            baseline_flat_ms=baseline,
            candidate_flat_ms=c["flat"],
            baseline_A_B_layer_relative_difference=(
                abs(a["layer"] - b["layer"]) / baseline_layer
            ),
        ))
    base_layer = statistics.mean(row["baseline_layer_ms"] for row in reps)
    cand_layer = statistics.mean(row["candidate_layer_ms"] for row in reps)
    base_flat = {
        key: statistics.mean(row["baseline_flat_ms"][key] for row in reps)
        for key in flat_names
    }
    cand_flat = {
        key: statistics.mean(row["candidate_flat_ms"][key] for row in reps)
        for key in flat_names
    }
    assert abs(sum(base_flat.values()) - base_layer) < 1e-5
    assert abs(sum(cand_flat.values()) - cand_layer) < 1e-5
    summary[phase] = dict(
        valid_reps=valid, rep_count=len(valid),
        forwards_per_cohort=reps[0]["forwards"],
        baseline_layer_mean_ms=base_layer,
        candidate_layer_mean_ms=cand_layer,
        instrumented_layer_paired_gm=statistics.geometric_mean(
            row["observed_layer_ratio"] for row in reps
        ),
        core_only_amdahl_paired_gm=statistics.geometric_mean(
            row["core_only_amdahl_ratio"] for row in reps
        ),
        baseline_A_B_layer_relative_difference_range=[
            min(row["baseline_A_B_layer_relative_difference"] for row in reps),
            max(row["baseline_A_B_layer_relative_difference"] for row in reps),
        ],
        baseline_flat_ms=base_flat, candidate_flat_ms=cand_flat,
        baseline_flat_share={key: value / base_layer for key, value in base_flat.items()},
        candidate_flat_share={key: value / cand_layer for key, value in cand_flat.items()},
        reps=reps,
    )

candidate_output_matches = sum(
    by_arm[(rep, "reference_A")]["outputs"]
    == by_arm[(rep, "core_only")]["outputs"]
    for rep in range(3)
)
candidate_request_matches = sum(
    by_arm[(rep, "reference_A")]["outputs"][name]
    == by_arm[(rep, "core_only")]["outputs"][name]
    for rep in range(3)
    for name in by_arm[(rep, "reference_A")]["outputs"]
)
result = dict(
    complete=True,
    utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    method=(
        "One-server, three-order-repetition opt-in layer1 wall-clock diagnosis "
        "for frozen A3B M_B4_equal. Nested Python timers are flattened by "
        "subtraction into disjoint categories. Profiled times are not the "
        "unprofiled seven-metric latency headline."
    ),
    source=dict(
        source_campaign=str(SOURCE.relative_to(ROOT)),
        source_plan_sha256=manifest["source_plan_sha256"],
        source_manifest_sha256=manifest["source_manifest_sha256"],
        source_payload_sha256=manifest["source_payload_sha256"],
        runner_sha256=manifest["runner_sha256"],
        runtime_sha256=manifest["runtime_sha256"],
        analyzer_sha256=sha(__file__),
        status_sha256=sha(DEST / "status.json"),
        profile_sha256=sha(DEST / "profile.jsonl"),
        geometry_sha256=sha(DEST / "geometry.jsonl"),
    ),
    validation=dict(
        checks=checks, geometry_matched_reps=valid,
        baseline_output_matched_requests=12,
        candidate_complete_sequence_match_reps=candidate_output_matches,
        candidate_matching_requests=candidate_request_matches,
        profile_forward_records=status["validation"]["profile_forward_records"],
        actual_convolution_backend="direct W4 prefill + interleaved v5 decode",
    ),
    phases=summary,
    arms=list(by_arm.values()),
)
(DEST / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")

labels = {
    "attn_boundary_prepare": "Attention boundary prepare / input norm",
    "qkvbfg": "QKV, beta, forget/output-gate input projection",
    "short_conv": "Short convolution (FP32 W4)",
    "kda_prepare": "KDA recurrence input preparation",
    "kda_core": "KDA recurrence core",
    "other_radix": "Radix attention other (state/output glue)",
    "output_norm": "KDA output norm and gate",
    "output_proj": "KDA output projection",
    "other_self_attn": "Other KDA attention",
    "attn_boundary_finish": "Attention boundary finish / residual",
    "ffn_boundary_prepare": "FFN boundary prepare / norm",
    "moe_shared": "MoE shared experts",
    "moe_gate": "MoE router projection",
    "moe_topk": "MoE top-k",
    "moe_routed": "MoE routed experts",
    "other_mlp": "MoE other / combine",
    "ffn_boundary_finish": "FFN boundary finish / residual",
    "other_layer": "Other layer overhead",
}
with (DEST / "breakdown.csv").open("w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "phase", "component", "baseline_ms", "baseline_share_pct",
        "candidate_ms", "candidate_share_pct",
    ])
    for phase, data in summary.items():
        for key in flat_names:
            writer.writerow([
                phase, key, data["baseline_flat_ms"][key],
                100 * data["baseline_flat_share"][key],
                data["candidate_flat_ms"][key],
                100 * data["candidate_flat_share"][key],
            ])

md = [
    "# A3B KDA layer 1 profile with the common final short convolution",
    "",
    "Workload: M_B4_equal (4 × 1,286 input tokens, 128 generated tokens/request). "
    "The tuned GPU-flow CPU port and final AMX KDA core share direct FP32-weight "
    "W4 prefill convolution and interleaved-state v5 decode convolution. "
    "One Docker server ran three alternating A/core/B repetitions after generic "
    "and same-shape warmups. This is an opt-in wall-clock diagnosis; use the "
    "unprofiled v4 campaign for headline speedups.",
    "",
    f"Geometry-matched repetitions: {valid}/3. Baseline A/B generated sequences: "
    "12/12 requests identical. "
    f"Candidate matched complete baseline sequences in {candidate_output_matches}/3 "
    f"four-request repetitions, or {candidate_request_matches}/12 individual requests.",
    "",
]
prefill = summary["prefill"]
decode = summary["decode"]
decode_saved = decode["baseline_layer_mean_ms"] - decode["candidate_layer_mean_ms"]
decode_moe_saved = (
    decode["baseline_flat_ms"]["moe_routed"]
    - decode["candidate_flat_ms"]["moe_routed"]
)
decode_core_saved = (
    decode["baseline_flat_ms"]["kda_core"]
    - decode["candidate_flat_ms"]["kda_core"]
)
md.extend([
    "## Findings",
    "",
    f"Prefill uses {prefill['forwards_per_cohort']} model forwards because 5,144 "
    "offered tokens exceed the 4,096-token prefill cap. The baseline layer "
    f"spends {100*prefill['baseline_flat_share']['short_conv']:.1f}% in the "
    f"common short convolution and {100*prefill['baseline_flat_share']['kda_core']:.1f}% "
    "in the recurrence core. Replacing only the core predicts "
    f"{prefill['core_only_amdahl_paired_gm']:.3f}× layer speedup; the "
    f"instrumented paired observation is {prefill['instrumented_layer_paired_gm']:.3f}×. "
    "The 0.8%–3.9% baseline A/B layer separation limits precision.",
    "",
    f"Decode spans {decode['forwards_per_cohort']} forwards. The baseline layer "
    f"spends {100*decode['baseline_flat_share']['short_conv']:.1f}% in convolution, "
    f"{100*decode['baseline_flat_share']['kda_core']:.1f}% in core, and "
    f"{100*sum(decode['baseline_flat_share'][key] for key in ('moe_shared','moe_gate','moe_topk','moe_routed','other_mlp')):.1f}% "
    "in MoE. The observed layer saving is "
    f"{decode_saved:.2f} ms; routed experts account for a {decode_moe_saved:.2f} ms "
    f"clock difference, while the core saves {decode_core_saved:.2f} ms. "
    f"The core-only Amdahl prediction is {decode['core_only_amdahl_paired_gm']:.3f}×, "
    f"versus {decode['instrumented_layer_paired_gm']:.3f}× instrumented layer ratio. "
    "Candidate generated sequences differ, so the MoE clock difference is "
    "an observed surrounding-path effect, not a core-only gain.",
    "",
    "The unprofiled v4 M_B4_equal cohort records 1.028× prefill-layer and "
    "1.089× decode-layer. Those are the latency results to quote; stage clocks "
    "here explain composition and are subject to instrumentation overhead.",
    "",
])
for phase, data in summary.items():
    md.extend([
        f"## {phase.capitalize()}",
        "",
        f"Layer 1 cumulative time: baseline {data['baseline_layer_mean_ms']:.2f} ms, "
        f"final core {data['candidate_layer_mean_ms']:.2f} ms; "
        f"instrumented paired GM {data['instrumented_layer_paired_gm']:.3f}×. "
        f"Core-only Amdahl prediction {data['core_only_amdahl_paired_gm']:.3f}×. "
        f"Forward calls per cohort: {data['forwards_per_cohort']}. "
        "Time is cumulative over those calls.",
        "",
        "| Disjoint stage | Baseline ms | Baseline share | Final ms | Final share |",
        "|---|---:|---:|---:|---:|",
    ])
    for key in flat_names:
        md.append(
            f"| {labels[key]} | {data['baseline_flat_ms'][key]:.2f} | "
            f"{100*data['baseline_flat_share'][key]:.1f}% | "
            f"{data['candidate_flat_ms'][key]:.2f} | "
            f"{100*data['candidate_flat_share'][key]:.1f}% |"
        )
    md.extend([
        f"| **Layer 1 total** | **{data['baseline_layer_mean_ms']:.2f}** | **100%** | "
        f"**{data['candidate_layer_mean_ms']:.2f}** | **100%** |",
        "",
        f"Baseline A/B layer-clock separation across accepted repetitions: "
        f"{100*data['baseline_A_B_layer_relative_difference_range'][0]:.1f}%–"
        f"{100*data['baseline_A_B_layer_relative_difference_range'][1]:.1f}%.",
        "",
    ])
md.extend([
    "## Interpretation limits",
    "",
    "- Each line is exclusive within the layer: nested timers are flattened by subtraction. "
    "Residual categories include Python timing overhead and unwrapped operations.",
    "- Baseline and final core use the same convolution; its measured time is a "
    "shared layer cost, not a KDA-core gain.",
    "- Instrumentation changes wall time. The formal A3B seven metrics remain "
    "those of the unprofiled a3b_common_conv_warm_v4 campaign.",
    "- Decode is a complete 128-token serving replay using real interleaved "
    "[slots,C,3] state; it is distinct from the K3 single-token layer replay.",
    "",
    "Raw evidence: profile.jsonl, geometry.jsonl, analysis.json, breakdown.csv, "
    "profile_manifest.json, status.json.",
    "",
])
(DEST / "SUMMARY.md").write_text("\n".join(md))
print("LAYER1_PROFILE_ANALYSIS_COMPLETE", len(valid), "geometry-matched repetitions")
