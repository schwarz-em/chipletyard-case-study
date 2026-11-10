# M6 gate 2: target code paths on Spike (2026-11-09)

`llm-bm/test/run_m6_gate2.sh`. Setup:
- Spike with VME, KERNELS=vme, real 20B layer images (layer 13 full, layer 12 sliding), 3 steps.
- Each run is one sweep-mode ELF.
- The unstaged run covers routing {model, fixed, uniform} × B {1, 4} × windows (pos0 128 and 2048; L12: 2048).
- The staged run (STAGE=memcpy, hart 1 copies, dynamic expert queue, copy-engine restarts between capacities) covers the same points at C ∈ {0, 700000, 16 MiB}.
- Also the `-o 1` (attention only) and `-o 2` (router + one expert) paths at C = 700000.

Result: every staged point prints ROUTE/RECX lines identical to the unstaged point (summary.txt), 1,080 line comparisons in total. GATE2 PASS.

Also checked:
- S1 split along n: test/test_split.c gives 0 mismatches. VME (B = 1, 2, 4), the RVV GEMV and the reference, split vs unsplit, at n = 2880 and 4096.
- The M4 staged regression (test/run_m4_spike.sh; tiny-B3, 15M-B4 at all capacities) is identical to before the S1 changes, and stories v2 blobs repack byte-identically.

Note: the plan's gate 2 said "bit-exact against the ref" (hosted). The RVV/VME kernels use fused multiply-adds and vector reductions, so they aren't bit-identical to the scalar reference (as in M3-M5). So:
- gate 1 checks the reference against HF;
- this gate checks the target paths for internal consistency;
- gates 3-4 check Spike against the hardware bit for bit.
On L13 the VME build's routing matches the host reference.
