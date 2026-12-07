# KDA execution costs on GPUs and AMX CPUs

KDA offers the same recurrent computation on both architectures, but the cost of realizing its dependencies differs. A GPU serving thread submits work to separate accelerator resources. On an AMX CPU, the submitting thread already occupies a core that can execute the operator's SIMD and AMX instructions. The design question is therefore which core owns each recurrent state, which work enters its critical path, and which execution boundaries are worth introducing. Our design balances state owners during prefill and reuses the submitting core during decode, while preserving the thread team used by the surrounding model.

## Operator dependencies and useful parallelism

For one request/head, let \(S_t\in\mathbb R^{D_v\times D_k}\) denote the recurrent state, let \(q_t,k_t\in\mathbb R^{D_k}\) be the normalized operands, and let \(v_t\in\mathbb R^{D_v}\). With channelwise decay \(\alpha_t\) and scalar update strength \(\beta_t\), KDA computes

\[
 R_t=S_{t-1}\operatorname{diag}(\alpha_t),\qquad
 \delta_t=\beta_t(v_t-R_tk_t),\qquad
 S_t=R_t+\delta_t k_t^{\mathsf T},\qquad
 o_t=S_tq_t .
\tag{1}
\]

Different requests, heads and value rows have independent state updates. Within one value row, the key reduction determines the correction before the update/readout completes. Successive tokens using that state follow the recurrence. For one-token decode, the arithmetic is \(\Theta(BH D_kD_v)\), independent of the historical prompt length. The active FP32 state occupies

\[
 S_{\mathrm{bytes}}=4BH D_kD_v .
\tag{2}
\]

At H32/D128, this is 2MiB for B1 and 8MiB for B4. One architectural state read and write correspond to at least twice this volume; physical traffic at DRAM or another cache level depends on residency and writeback.

Chunking reorganizes Eq.(1) into state-independent preparation, incoming-state projections, a causal triangular solve, readout and outgoing-state update. Schematically, for a chunk of C tokens,

\[
 L_c\Delta_c=\mathcal B_c(S_{c-1}),\qquad
 O_c=O_{\mathrm{old},c}(S_{c-1})+F_c\Delta_c,\qquad
 S_c=S_{c-1}\Gamma_c+\Delta_c^{\mathsf T}W_c ,
\tag{3}
\]

where the gates/update strengths are incorporated into \(L_c,\mathcal B_c,F_c,\Gamma_c,W_c\). Normalization, gate scans and local causal coefficients can be prepared before the incoming state is available. The solve depends on the incoming prediction. Once Delta and the old-state readout exist, readout and outgoing-state update are mathematically independent; only the latter feeds the next chunk.

These dependencies identify the required values, rather than prescribing their storage. A one-token recurrence can retain a state row in SIMD registers through decay, prediction, update and readout. It requires neither a whole-state FP32 transpose nor chunk coefficients, inverse matrices or state snapshots. A prefill implementation can prepare multiple chunks or split value rows, but doing so introduces producer/consumer lifetimes, additional operand traffic and scheduling boundaries. Our current streaming implementation retains each whole head on one worker, uses direct packing of the canonical state for AMX products, and releases chunk-local intermediates after consumption.

## GPU and CPU execution models

For a staged GPU implementation, a useful architectural model is

\[
 T_{\mathrm{GPU}}\approx
 T_{\mathrm{host\ submit}}+
 \sum_s\left[
   \ell_s+
   \max\!\left(
      \frac{F_s}{\Pi_{\mathrm{GPU},s}(\mathcal O_s)},
      \frac{Q_s}{\mathrm{BW}_{\mathrm{GPU},s}}
   \right)
 \right]+T_{\mathrm{dependency}},
\tag{4}
\]

where \(s\) denotes a kernel phase, \(\ell_s\) its launch/synchronization cost, and \(\mathcal O_s\) its occupancy and tile geometry. Broad chunk/head/value grids amortize launches and expose parallel work. Device threads are scheduled by GPU hardware; a CPU thread does not execute a GPU block's arithmetic. Fused or overlapping implementations replace the serial phase sum by the corresponding execution-DAG critical path.

For an AMX CPU, matrix products, SIMD normalization/gating, packing and substitution execute on the resources of the same core. Let \(E\) denote placement, predecessor activity, data locality, runtime state and contention. A head/chunk's local cost is the sum of its required stages,

\[
 \tau_j(C,E)=\sum_s \tau_{j,s}(C,E),\qquad
 \tau_{j,s}\gtrsim
 \max\!\left(
   \frac{F^{\mathrm{AMX}}_{j,s}}{\pi^{\mathrm{AMX}}_{s}(E)},
   \frac{F^{\mathrm{SIMD}}_{j,s}}{\pi^{\mathrm{SIMD}}_{s}(E)},
   \frac{Q^{(h)}_{j,s}}{\mathrm{BW}^{(h)}_{s}(E)}
 \right).
\tag{5}
\]

The maximum is a resource lower-bound approximation, while the stage sum follows the actual local dependencies. It does not assume that SIMD preparation automatically overlaps an AMX call. Effective rates and traffic describe the relevant hierarchy and measured geometry, rather than peak FLOPs or reserved-buffer capacity.

Let \(A_p\) contain the heads assigned to worker p, \(L_j\) their current append lengths, and \(c_j=\lceil L_j/C\rceil\). Streaming prefill then has the approximate cost

\[
 T_{\mathrm{prefill,core}}\approx
 T_{\mathrm{entry/output}}+
 T_{\mathrm{plan}}+
 T_{\mathrm{dispatch}}(P,E)+
 \max_p\sum_{j\in A_p}
 \big[c_j\tau(C,E)+\varepsilon_j(C,E)\big]+
 T_{\mathrm{join}} .
\tag{6}
\]

The tail/locality term \(\varepsilon_j\) captures deviations from equal chunk costs. The scheduling approximation directs optimization toward the largest owner load: assign heavier heads first to the least-loaded worker, retaining their causal chunk sequence. It introduces metadata of \(O(J+P)\) and planning work \(O(J\log J+J\log P)\), rather than a global prepared-tensor pipeline. More fine-grained parallelism is useful when its critical-path reduction exceeds its preparation, publication and synchronization costs.

The model applies to each actual scheduler forward. In the retained ragged request group, the offered lengths [326,624,1286,2908] become a first 4096-token call with appends [326,624,1286,1860], then a 1048-token continuation initialized by the 1860-token prefix state. Its prefill core time is the sum of those calls; the prefix is represented by state rather than replayed as new input.

## A conditional exact prefill bound

Under fixed C32, P64, H32, constant cost per chunk and unsplit whole-head ownership, the first call above has 32 jobs of each weight 11,20,41 and 59. Its total load is 4192 chunk units, giving an elementary average lower bound 66, while contiguous head assignment reaches 118. The exact optimum of this restricted assignment problem is 70.

To prove the lower bound, assume a makespan below 70. Each 59-weight job must occupy a distinct worker alone, because even the smallest additional job has weight 11. These 32 jobs consume 32 workers. The remaining 32 workers must process \(32(11+20+41)=2304\) units, whose average is 72, contradicting the assumed makespan. Pairing 59+11 on 32 workers and 41+20 on 32 workers attains 70, establishing the optimum.

This statement is conditional on the explicitly defined assignment model. Partial-tail costs, cache/placement effects, another chunk size, phase/value-row splitting, algebraic reorganization and a different serving prefill budget change the problem. The bound guides the current owner assignment; it does not establish globally optimal KDA execution.

## Decode: an existing caller is a compute participant

Let W be the logical width selected from the model's existing CPU allocation, and let \(x_w\) be the computation of its fixed static range. In an all-background private pool, the caller publishes work and waits while W dedicated threads execute the ranges. With wake/arrival delay \(d_w(E)\), its cost is approximately

\[
 T_{\mathrm{all}}\approx
 a_{\mathrm{all}}+
 \max_{0\le w<W}\{d_w(E)+x_w(E)\}+
 j_{\mathrm{all}}(E).
\tag{7}
\]

The terms \(a\) and \(j\) include entry/publication and completion/caller-resumption respectively. In the observed placement, dedicated worker 0 and the caller are distinct threads on CPU 8. The caller therefore delegates range 0 to a second thread sharing the very core on which it could compute.

A caller-participating pool creates W−1 background workers and executes the unchanged range 0 on the caller:

\[
 T_{\mathrm{caller}}\approx
 a_{\mathrm{caller}}+
 \max\!\left\{
    x_0(E),
    \max_{1\le w<W}\big[d_w(E)+x_w(E)\big]
 \right\}+
 j_{\mathrm{caller}}(E).
\tag{8}
\]

It removes the background arrival path for range 0, reduces background notification count and overlaps caller computation with other workers' arrival. Logical width, static task ranges and state arithmetic stay unchanged. The caller still joins/resumes if another range finishes later, so Eq.(8) does not remove all synchronization. Eligibility requires that the caller already owns the first selected CPU; the implementation validates that condition without rebinding it.

This is a resource-ownership difference from host/device submission. Assigning all GPU arithmetic to device workers uses separate accelerator resources. On the CPU, a submitter-only role can create an avoidable execution boundary on an already allocated compute core. The private pool does not add CPU capacity or reserve cores beyond the model's existing budget.

Normal OpenMP already allows its submitting thread to participate. The additional requirement in serving is to preserve the large team used by projections, MoE and adjacent ATen operations while choosing a smaller active executor for short KDA work. In the measured 64→8→64 direct-team control, 56 original workers retired and were rebuilt, making the successor cycle expensive. A private caller-aware pool keeps the model's 64-thread team and its singleton placements intact. Its cold construction is recorded separately from warm execution.

For a rough width comparison, Eqs.(7–8) reduce to

\[
 T_{\mathrm{decode}}(e,W,E)\approx
 a_e(W,E)+
 \max\!\left(
    \frac{F_{\mathrm{decode}}}{W\pi_{\mathrm{SIMD}}(W,E)},
    \frac{Q_{\mathrm{decode}}^{(h)}}{\mathrm{BW}_{\mathrm{eff}}^{(h)}(W,E)}
 \right)+
 j_e(W,E)+T_{\mathrm{team\ transition}} .
\tag{9}
\]

The precise max over ranges remains important, particularly for caller participation. Historical input length does not enter the one-token arithmetic size, but the environment E can change through other model stages and state reuse distance. Consequently the preferred executor/width can change between consecutive warm calls and complete-model execution. The tiny-marker control demonstrates idle-dependent executor cost with a 2KiB output footprint; it supplies a mechanism control rather than a substitutable fraction of KDA latency.

## Complete operator and wrapper accounting

The core is only one part of a serving call. Raw gates, beta and metadata may first undergo dtype conversion, activation, layout materialization and allocation, followed by output wrapping, bookkeeping and release of temporary storage. The complete boundary is

\[
 T_{\mathrm{wrapper}}=
 T_{\mathrm{input\ preparation/materialization}}+
 T_{\mathrm{core}}+
 T_{\mathrm{return/lifetime}} .
\tag{10}
\]

These terms must be timed at consistent boundaries. An intermediate whose lifetime ends after the core clock can move cost into the return path; a core-only saving does not remove that work. A fused raw-input entry can generate required gate/normalization values directly for their consumer and avoid whole activated-gate materialization, provided it preserves FP32 intermediate rounding, BF16 input/output rounding and state semantics.

Adjacent predecessor/core/successor cycles are directly measured execution boundaries, not sums reconstructed from separate medians. Per-worker CPU time measures aggregate work and cannot replace their wall critical path. The architecture model therefore motivates three connected choices: balance prefill state owners, include the existing caller in short recurrent computation while preserving the model team, and evaluate input/intermediate lifetime at the full wrapper boundary. These choices retain the operator's semantics while adapting its execution to the resources and costs of AMX CPUs.
