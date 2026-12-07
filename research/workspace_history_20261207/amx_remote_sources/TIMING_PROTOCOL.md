# Timing protocol after the CPU8 interference diagnosis

Run all benchmark, build and analysis programs in Docker. Host commands are environment checks or Docker orchestration. Keep host CPU/kernel settings unchanged.

Before each performance campaign, inventory active project containers, their CPU masks and actual scheduler/worker affinities. CPU masks are not reservations. The old amx-kimi-linear scheduler occupies CPU8; amx-sglang also overlaps low-numbered worker CPUs. Keep only the active benchmark server running on its worker cores during timing. Temporarily pause conflicting **project standby** containers, excluding the container under test; record their initial state and restore them in an EXIT/finally handler. Do not stop unrelated host processes.

Serialize campaigns using reports/servegen_evaluation/.pipeline.lock. A standby server outside this lock can still interfere, so lock ownership alone is insufficient. Validate actual worker binding before accepted measurements. Explicitly clear LD_PRELOAD at both Docker exec/campaign and every subprocess launch; record actual loaded OpenMP libraries. Configure affinity before importing Torch, then verify again in the loaded model scheduler. Use the user's balanced physical domains and32/48/64/80/96 core budgets.

Freeze source, executable, model/trace revisions, workload shapes and timing boundaries before measurements. State reset and warmup remain outside timing; real operator allocation/packing remain inside. Diagnostic stats allocations and observer clocks must be identified separately.

Retain same-path A/A alongside baseline/candidate A/B in randomized or rotated windows. At representative lengths, collect wall time, same-thread CPU time, main schedstat runqueue waits and context switches. A wall-time tail with large off-CPU wait cannot be assigned to the arithmetic phase it overlaps. Repeat contaminated performance cells after quiescing the competing project services.

Report kernel, attention call, complete layer and full-model effects at their actual boundaries. Interference-removal ratios are environment controls, never kernel-design gains. Keep original receipts and failed starts; gate architectural speedup claims on new matched, quiesced A/B results. Verify restoration of paused services after every campaign.
