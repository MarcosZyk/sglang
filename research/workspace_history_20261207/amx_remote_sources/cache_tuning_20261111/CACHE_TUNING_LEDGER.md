# Cache tuning ledger

Measured architectural changes and hypotheses are recorded here, preserving the earlier issue ledger and frozen campaigns.

| Item | Evidence | Disposition |
|---|---|---|
| Current correction row repeatedly loaded/stored during feedback | C64 row-only medium solve profile 0.361→0.189ms; complete call 2.599→2.335ms; same-chunk state/output bitwise | Eight ZMM registers, ordered feedback, one final store |
| Repeated current query/key retrieval during coefficients | Coefficient-only medium phase 0.706→0.536ms; complete call 2.599→2.403ms | Keep normalized vectors live across scan |
| FP32 weighted incoming rows followed by BF16 conversion | Eliminates64KiB scratch/128KiB logical write-read at C64; medium producer 0.074→0.049ms; small isolated full-call gain | Emit incoming BF16 directly; retain normalized FP32 coefficient inputs |
| Smaller panels selected from capacity alone | Same-pointer dense width32 is about18–24% slower than128; width64 usually5–9% slower; bitwise arithmetic | Use width128; model independent FMA chains and repeated coefficients as well as capacity |
| Power-of-two row stride concentrates L1 lines | Dense stride512bytes has8-set period; C128 needs16 row lines/set vs12 ways. Same-pointer width64 solve0.02969→0.02720ms with stride576bytes; all ratios1.081–1.093 | Verified larger-chunk option; padding disabled at selected C32 |
| Compiler live-range barriers remove spills without stable gain | C32 screen gives mixed0.990/1.019 ratios | Exclude from default |
| Untouched output pages expose first-touch contention | Long zero/pre-touch about22ms/13,687 minor faults; empty154–159ms/about200,000 faults; worker CPU/emission time rises | Keep shared zero-init; add length-dependent output term, no architectural gain credited |
| Long-input gain diluted by shared call/output work | Accepted profiles: outside-owner7.1–7.9ms despite lower coefficient/solve time | Compare phase and complete-call timing, not logical bytes alone |
| C32 is not each batch's fastest tuned arm | B4 retains competitive C64; C32 improves singleton search and transfers positively | One globally frozen C32 policy; C64 reported separately |
| Identical-path GPU control failed | One B4/equal original rep exceeds5%; current controls pass | Preserve rejected raw cohort; use entire accepted three-process repeat |

Primary complete-prefill CPU-port comparison:1.69–3.06x, GM2.37x. Incremental diagnostic GM versus earlier AMX C64:1.17x. No historical ratios are multiplied.

Passed:208 same-chunk arms,72 same-pointer checks,6 independent FP64 phase checks,10 integration/API checks. H96 here repeats trained A3B heads as synthetic shape validation. All timing campaigns restored project services; CPU/kernel settings stayed unchanged.
