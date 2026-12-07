"""Opt-in post-main B4 decode operand capture; import has no model or filesystem effects.

This interface does not install hooks, select a kernel, start a server, or change
frozen runtimes. A future diagnostic hook must call it explicitly after main
measurement rounds. Capturing affects execution and supplies no timing evidence.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import copy
import hashlib
import json
from typing import Any
import torch

PROJECT_ROOT = Path("/workspace")
FORWARD_KEYS = ("mode", "tokens", "batch_size", "seq_lens_cpu",
                "extend_seq_lens_cpu", "extend_prefix_lens_cpu")
HASH_KEYS = ("model_artifact_manifest_sha256", "loaded_kda_library_sha256",
             "runtime_source_sha256", "hook_source_sha256",
             "main_plan_sha256", "main_analysis_sha256")


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def _tensor_hash(value: torch.Tensor) -> str:
    # uint8 view supports BF16 without unsupported BF16-to-NumPy conversion.
    value = value.detach().contiguous()
    return hashlib.sha256(memoryview(value.view(torch.uint8).numpy()).cast("B")).hexdigest()


def canonical_cohort_geometry(lines: list[dict], offered: int = 4) -> tuple[list, dict]:
    """Use the frozen v3 audit's one first-seen slot bijection for an entire cohort."""
    mapping, signature, trajectory = {}, [], []
    for ordinal, line in enumerate(lines):
        cores = line["kda_geometries"]
        if len(cores) != line["kda_calls"] or len(cores) != 20:
            raise ValueError("Every full model forward must contain 20 KDA calls")
        if any(core != cores[0] for core in cores):
            raise ValueError("KDA layers disagree on forward geometry/raw slots")
        canonical = []
        for tokens, heads, count, active, lengths, slots in cores:
            if tokens != sum(lengths) or count != len(lengths) or count != len(slots):
                raise ValueError("Invalid packed sequence geometry")
            if not all(isinstance(slot, int) for slot in slots):
                raise ValueError("Raw slot IDs must be integers")
            live = [slot for length, slot in zip(lengths, slots) if length > 0 and slot >= 0]
            if len(live) != len(set(live)) or active != len(live):
                raise ValueError("Independent live requests alias or active count differs")
            labels = []
            for slot in slots:
                if slot < 0:
                    labels.append(slot)  # Keep invalid sentinels intact.
                else:
                    if slot not in mapping:
                        mapping[slot] = len(mapping)
                    labels.append(mapping[slot])
            canonical.append([tokens, heads, count, active, lengths, labels])
        if len(mapping) > offered:
            raise ValueError("Request slot trajectory changes its stable cohort identity")
        signature.append([line.get(key) for key in FORWARD_KEYS] + [canonical])
        trajectory.append(dict(forward=ordinal, mode=line["mode"],
                               raw_slots=list(cores[0][5]),
                               canonical_slots=list(canonical[0][5])))
    if len(mapping) != offered:
        raise ValueError("Not every offered request has a distinct slot identity")
    return signature, dict(raw_to_canonical=mapping, forwards=trajectory,
                          one_mapping_for_entire_cohort=True,
                          independent_live_slots=True, invalid_sentinels_preserved=True)


@dataclass(frozen=True)
class CaptureShape:
    heads: int = 32
    key_dim: int = 128
    value_dim: int = 128


class B4DecodeCapture:
    """Capture the first pure B4 decode forward of one separately labeled cohort.

    begin_forward runs for every forward of that diagnostic cohort; before_core
    receives the exact prepared core operands BEFORE state mutation; end_forward
    runs after all core calls. finalize runs only after generated IDs and the
    complete chronological model geometry are available. No supplied tensors
    remain aliased after before_core returns.
    """

    def __init__(self, output_dir: str | Path, *, cohort: dict, provenance: dict,
                 main_receipt: dict, shape: CaptureShape = CaptureShape(),
                 validation_kind: str = "actual_model_post_main"):
        if main_receipt.get("complete") is not True:
            raise ValueError("Capture cannot be armed before main rounds complete")
        if cohort.get("stage") != "post_main_diagnostic":
            raise ValueError("A separately labeled post-main diagnostic cohort is required")
        if validation_kind not in ("actual_model_post_main", "synthetic_interface_validation"):
            raise ValueError("Unknown capture kind")
        if validation_kind == "actual_model_post_main" and shape != CaptureShape():
            raise ValueError("Actual A3B capture requires H32/Dk128/Dv128")
        required = ("measurement", "baseline_measurement", "requests")
        if any(key not in cohort for key in required):
            raise ValueError("Cohort/baseline identity and request budgets are required")
        requests = cohort["requests"]
        if len(requests) != 4 or len({r["request"] for r in requests}) != 4:
            raise ValueError("Exactly four independent request identities are required")
        if any(r["output_tokens"] != 32 or r["input_tokens"] <= 0 or
               "source_id" not in r for r in requests):
            raise ValueError("Source IDs, positive input budgets and output32 are required")
        if not provenance.get("model_id") or not provenance.get("model_revision"):
            raise ValueError("Explicit model ID/revision provenance is required")
        for key in HASH_KEYS:
            value = provenance.get(key, "")
            if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError("Missing/invalid SHA-256 provenance: " + key)
        output = Path(output_dir).resolve()
        if not output.is_relative_to(PROJECT_ROOT.resolve()):
            raise ValueError("Capture artifact must be under the project mount")
        if output.exists():
            raise FileExistsError(output)
        self.output_dir, self.shape, self.kind = output, shape, validation_kind
        self.cohort, self.provenance = copy.deepcopy(cohort), copy.deepcopy(provenance)
        self.main_receipt = copy.deepcopy(main_receipt)
        self._forward = -1
        self._open_forward = False
        self._selected_forward = None
        self._selected_metadata = None
        self._selected_complete = False
        self._capturing = False
        self._raw_slots = None
        self._calls: list[dict] = []
        self._finalized = False

    def begin_forward(self, metadata: dict) -> bool:
        if self._open_forward:
            raise RuntimeError("end_forward must close the previous forward")
        if self._finalized:
            raise RuntimeError("Capture already finalized")
        if metadata.get("measurement") != self.cohort["measurement"]:
            raise ValueError("Forward belongs to a different diagnostic cohort")
        self._forward += 1
        self._open_forward = True
        self._capturing = (self._selected_forward is None and
                           metadata.get("mode") == 2 and
                           metadata.get("tokens") == 4 and
                           metadata.get("batch_size") == 4)
        if self._capturing:
            self._selected_forward = self._forward
            self._selected_metadata = copy.deepcopy(metadata)
        return self._capturing

    def before_core(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                    g: torch.Tensor, beta: torch.Tensor, *, states: torch.Tensor,
                    indices: torch.Tensor, cu: torch.Tensor,
                    layer_id: int | str | None = None) -> bool:
        if not self._open_forward:
            raise RuntimeError("before_core requires begin_forward")
        if not self._capturing:
            return False
        if len(self._calls) >= 20:
            raise ValueError("Selected forward has more than 20 KDA calls")
        h, dk, dv = self.shape.heads, self.shape.key_dim, self.shape.value_dim
        expected = ((q, (4, h, dk), torch.bfloat16),
                    (k, (4, h, dk), torch.bfloat16),
                    (v, (4, h, dv), torch.bfloat16),
                    (g, (4, h, dk), torch.float32),
                    (beta, (4, h), torch.float32),
                    (indices, (4,), torch.int32), (cu, (5,), torch.int32))
        for tensor, shape, dtype in expected:
            if tensor.device.type != "cpu" or tuple(tensor.shape) != shape or tensor.dtype != dtype:
                raise ValueError(f"Prepared operand shape/dtype/device mismatch: {shape}/{dtype}")
        if states.device.type != "cpu" or states.dtype != torch.float32 or states.ndim != 4:
            raise ValueError("CPU FP32 [slots,H,Dv,Dk] state pool required")
        if tuple(states.shape[1:]) != (h, dv, dk):
            raise ValueError("State key/value axis order differs")
        slots = indices.tolist()
        if len(set(slots)) != 4 or min(slots) < 0 or max(slots) >= states.shape[0]:
            raise ValueError("Pure B4 decode requires four valid independent state slots")
        if cu.tolist() != [0, 1, 2, 3, 4]:
            raise ValueError("Pure B4 decode requires append length1 for each request")
        if self._raw_slots is None:
            self._raw_slots = list(slots)
        elif slots != self._raw_slots:
            raise ValueError("Layer raw-slot mapping changed within the selected forward")
        def snapshot(tensor):
            return tensor.detach().clone(memory_format=torch.contiguous_format)
        self._calls.append(dict(
            core_ordinal=len(self._calls), layer_id=layer_id,
            q=snapshot(q), k=snapshot(k), v=snapshot(v), g=snapshot(g), beta=snapshot(beta),
            # index_select creates independent storage, then contiguous FP32 is retained.
            state=states.detach().index_select(0, indices.long()).contiguous(),
            idx=torch.arange(4, dtype=torch.int32), cu=snapshot(cu),
            raw_idx=snapshot(indices),
            raw_state_pool_shape=list(states.shape), raw_state_pool_stride=list(states.stride()),
            raw_state_pool_data_ptr=states.data_ptr(), raw_state_pool_storage_offset=states.storage_offset(),
            raw_operand_strides={name: list(t.stride()) for name, t in
                                 (("q", q), ("k", k), ("v", v), ("g", g), ("beta", beta))},
            qk_l2_normalized=False, gate_is_activated_log_decay=True, beta_is_activated=True,
            state_axes="request,head,value,key", state_is_pre_call=True))
        return True

    def end_forward(self, completed_metadata: dict) -> None:
        if not self._open_forward:
            raise RuntimeError("No forward to close")
        if self._capturing:
            if len(self._calls) != 20 or completed_metadata.get("kda_calls") != 20:
                raise ValueError("Selected model forward did not complete exactly 20 KDA calls")
            expected = [4, self.shape.heads, 4, 4, [1, 1, 1, 1], self._raw_slots]
            if completed_metadata.get("kda_geometries") != [expected] * 20:
                raise ValueError("Completed forward and captured raw core geometry differ")
            for key in FORWARD_KEYS:
                if completed_metadata.get(key) != self._selected_metadata.get(key):
                    raise ValueError("Forward metadata changed: " + key)
            self._selected_metadata = copy.deepcopy(completed_metadata)
            self._selected_complete = True
        self._capturing = False
        self._open_forward = False

    def export_pending(self, pending_path: str | Path) -> dict:
        """Seal scheduler-owned operands after the complete diagnostic trajectory.

        Generated-token receipt is completed by the controller after HTTP ends.
        The pending file itself is explicitly incomplete and supports no claim.
        """
        if self._open_forward or not self._selected_complete or self._finalized:
            raise RuntimeError("Only a completed diagnostic capture can be handed off")
        pending_path = Path(pending_path).resolve()
        if not pending_path.is_relative_to(PROJECT_ROOT.resolve()) or pending_path.exists():
            raise ValueError("A new project-local pending path is required")
        pending_path.parent.mkdir(parents=True, exist_ok=True)
        record = dict(format="kda_b4_pending_v1", complete=False, timing_claims=False,
                      output_dir=str(self.output_dir), cohort=self.cohort,
                      provenance=self.provenance, main_receipt=self.main_receipt,
                      shape=dict(heads=self.shape.heads, key_dim=self.shape.key_dim,
                                 value_dim=self.shape.value_dim), validation_kind=self.kind,
                      forward_count=self._forward + 1, selected_forward=self._selected_forward,
                      selected_metadata=self._selected_metadata, raw_slots=self._raw_slots,
                      calls=self._calls, interface_source_sha256=_sha_file(Path(__file__)))
        with pending_path.open("xb") as handle:
            torch.save(record, handle)
        return dict(complete=False, pending_file=str(pending_path),
                    pending_sha256=_sha_file(pending_path),
                    ordered_kda_calls=20, timing_claims=False)

    @classmethod
    def from_pending(cls, pending_path: str | Path, *, expected_sha256: str):
        pending_path = Path(pending_path).resolve()
        if not pending_path.is_relative_to(PROJECT_ROOT.resolve()):
            raise ValueError("Pending capture must be project-local")
        if _sha_file(pending_path) != expected_sha256:
            raise ValueError("Pending operand-bundle hash differs")
        value = torch.load(pending_path, weights_only=True)
        if value.get("format") != "kda_b4_pending_v1" or value.get("complete") is not False:
            raise ValueError("Unknown or already-claimed pending capture format")
        if value["interface_source_sha256"] != _sha_file(Path(__file__)):
            raise ValueError("Pending writer and finalizer use different interface sources")
        if len(value["calls"]) != 20:
            raise ValueError("Pending capture must contain exactly20 ordered calls")
        result = cls(value["output_dir"], cohort=value["cohort"], provenance=value["provenance"],
                     main_receipt=value["main_receipt"], shape=CaptureShape(**value["shape"]),
                     validation_kind=value["validation_kind"])
        result._calls = value["calls"]
        result._selected_forward = value["selected_forward"]
        result._selected_metadata = value["selected_metadata"]
        result._raw_slots = value["raw_slots"]
        result._selected_complete = True
        result._forward = value["forward_count"] - 1
        result.pending_receipt = dict(pending_file=str(pending_path),
                                      pending_sha256=expected_sha256, timing_claims=False)
        return result

    def finalize(self, *, generated_ids: dict[str, list[int]],
                 baseline_generated_ids: dict[str, list[int]],
                 geometry: list[dict], baseline_geometry: list[dict]) -> dict:
        if self._open_forward or not self._selected_complete or self._finalized:
            raise RuntimeError("Exactly one completed capture must precede finalization")
        request_ids = {r["request"] for r in self.cohort["requests"]}
        if set(generated_ids) != request_ids or set(baseline_generated_ids) != request_ids:
            raise ValueError("Full-model generated outputs must cover the exact four requests")
        if any(len(generated_ids[key]) != 32 or
               generated_ids[key] != baseline_generated_ids[key] or
               not all(isinstance(token, int) for token in generated_ids[key])
               for key in request_ids):
            raise ValueError("Full32 generated token IDs must equal the matching baseline")
        if any(line.get("measurement") != self.cohort["measurement"] for line in geometry):
            raise ValueError("Captured cohort geometry contains another measurement")
        if any(line.get("measurement") != self.cohort["baseline_measurement"] for line in baseline_geometry):
            raise ValueError("Baseline cohort geometry contains another measurement")
        if len(geometry) != self._forward + 1:
            raise ValueError("begin/end hooks did not cover the complete diagnostic trajectory")
        input_budget = sum(r["input_tokens"] for r in self.cohort["requests"])
        for lines in (geometry, baseline_geometry):
            for line in lines:
                if line.get("mode") not in (1, 2):
                    raise ValueError("Only pure PREFILL/DECODE forwards support phase attribution")
                expected_tokens = (sum(line["extend_seq_lens_cpu"])
                                   if line["mode"] == 1 else line["batch_size"])
                if line["tokens"] != expected_tokens:
                    raise ValueError("Actual token count differs from mode/batch geometry")
            if sum(x["tokens"] for x in lines if x["mode"] == 1) != input_budget:
                raise ValueError("Complete prefill trajectory does not consume all input budgets")
            if sum(x["tokens"] for x in lines if x["mode"] == 2) != 4 * 31:
                raise ValueError("Complete decode trajectory must contain 31 tokens per request")
        signature, raw_receipt = canonical_cohort_geometry(geometry)
        base_signature, base_raw = canonical_cohort_geometry(baseline_geometry)
        if signature != base_signature:
            raise ValueError("Full model cohort geometry differs modulo a stable slot bijection")
        selected = geometry[self._selected_forward]
        if any(selected.get(key) != self._selected_metadata.get(key)
               for key in FORWARD_KEYS + ("kda_calls", "kda_geometries")):
            raise ValueError("Selected forward differs from the complete model trajectory")
        tensor_receipts = []
        for call in self._calls:
            items = {}
            for key in ("q", "k", "v", "g", "beta", "state", "idx", "cu", "raw_idx"):
                tensor = call[key]
                if not torch.isfinite(tensor).all().item():
                    raise ValueError("Non-finite captured tensor: " + key)
                items[key] = dict(shape=list(tensor.shape), dtype=str(tensor.dtype),
                                  sha256=_tensor_hash(tensor))
            if (call["g"] > 0).any().item() or ((call["beta"] < 0) | (call["beta"] > 1)).any().item():
                raise ValueError("Activated decay/beta values are outside their domains")
            tensor_receipts.append(dict(core_ordinal=call["core_ordinal"],
                                        layer_id=call["layer_id"], tensors=items))
        bundle = dict(format="kda_b4_pre_call_capture_v1", validation_kind=self.kind,
                      cohort=self.cohort, provenance=self.provenance,
                      selected_forward=self._selected_forward,
                      selected_forward_metadata=self._selected_metadata,
                      calls=self._calls, generated_ids=copy.deepcopy(generated_ids),
                      canonical_cohort_geometry=signature, raw_slot_trajectory=raw_receipt)
        self.output_dir.mkdir(parents=True, exist_ok=False)
        bundle_path = self.output_dir / "operands.pt"
        torch.save(bundle, bundle_path)
        receipt = dict(complete=True, validation_kind=self.kind,
                       stage="post_main_diagnostic", timing_claims=False,
                       selected_forward=self._selected_forward, ordered_kda_calls=20,
                       batch=4, heads=self.shape.heads, key_dim=self.shape.key_dim,
                       value_dim=self.shape.value_dim,
                       active_state_bytes=sum(c["state"].numel() * 4 for c in self._calls),
                       cohort=self.cohort, provenance=self.provenance, main_receipt=self.main_receipt,
                       full_generated_token_ids_equal=True, outputs32_per_request=True,
                       generated_ids_sha256=_json_hash(generated_ids),
                       full_canonical_cohort_geometry_equal=True,
                       canonical_geometry_sha256=_json_hash(signature),
                       capture_raw_slot_trajectory=raw_receipt, baseline_raw_slot_trajectory=base_raw,
                       qk_l2_normalized=False, gate_is_activated_log_decay=True,
                       beta_is_activated=True, states_are_pre_call_fp32=True,
                       pending_receipt=getattr(self, "pending_receipt", None),
                       tensor_receipts=tensor_receipts, bundle_file="operands.pt",
                       bundle_sha256=_sha_file(bundle_path),
                       interface_source_sha256=_sha_file(Path(__file__)),
                       scope="Diagnostic replay operands; cloning and serialization perturb execution. "
                             "No latency, speedup, serving capacity or SLO claim.")
        with (self.output_dir / "receipt.json").open("x") as handle:
            json.dump(receipt, handle, indent=2)
            handle.write("\n")
        self._finalized = True
        return receipt
