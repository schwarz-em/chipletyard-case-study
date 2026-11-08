# M4 gate 4: HBM metasim (2026-11-07)

IrisStudy4MBFireSimConfig + FASED HBM2 (llm-bm/build/m4/metasim/run.sh), tiny, B=1,
prompt `short`, 3 steps, STAGE=mempress, SPAD_MIB=4.

## vfmv.f.s hang (found here)
The first gate-4 runs, built before the workaround, hung on hart 0 before the first
matmul. The unstaged M3 binary (ref-unstaged.log) hung the same way. Narrowing down:
- tiny-sd-C0.log: stage markers. Hart 0 never reached the first staged matmul.
  Hart 1's commit trace showed it waiting on `consumed` after publishing 2 chunks.
- fs_probe2.log: bench/fs_probe.c, one call per forward-pass kernel. The pre-fix
  build hung in k_rmsnorm, after embed passed; the log here is the fixed build.
- fs_micro<n>.log: bench/fs_micro.c. Tests 1 and 6 (the only ones with vfmv.f.s)
  hang. vmv.x.s, vfredusum/osum/max and vredsum pass.
The VCS RTL sim (IrisStudyRTLConfig) runs vfmv.f.s fine. Workaround in
src/kernels_rvv.c: vfirst_f32 (vmv.x.s + fmv.w.x), same bits. The RTL fix is deferred.

## Results (with the workaround)
| | C = 0 (all spilled) | C = all (resident, KV in spad) | RTL gate 3, C = 0 |
|---|---|---|---|
| FWD step 1 / 2 | 53011 / 51006 | 48535 / 48349 | 49647 / 49228 |
| DMA busy per step | 26781 / 26576 | 7241 / 7255 | 21397 / 21258 |
| bytes per step, spad / HBM | 0 / 156672 | 156672 / 0 | 0 / 156672 |
| WAIT (3 steps) | w13 3993, cls 2619 | 0 | w13 only |
| RECB (md5 of all lines) | 3248ae34ec06 | 3248ae34ec06 | 3248ae34ec06 (= unstaged ref) |
| K1 (check.py) | PASS, 1.1e-7 | PASS, 1.1e-7 | PASS |

HBM→TCM copy rate: 156672 B / ~26.7K cycles = 5.9 B/cycle with 13.5 KiB chunks.

## M1 model (pipelined, small_first, KV direct), same configuration, positions 1-2
| | model | measured FWD | error |
|---|---|---|---|
| C = 0 | 50156 / 50468 | 53011 / 51006 | -5% / -1% |
| C = all | 34462 / 34774 | 48535 / 48349 | -29% / -28% |

The model underestimates the all-resident tiny step by about 29%. RTL shows the same
48–50K at every capacity, so the gap is in the model's compute estimate for tiny's
small shapes (per-op overheads), not the memory system. At C = 0 two errors cancel:
- the model makes the step HBM-bound at 4.4 B/cycle;
- measured, the copies run at 5.9 B/cycle and stay mostly hidden (WAIT 6.6K over 3 steps).
Tiny is overhead-dominated; gate 5 (stories15M on FPGA) is the real test of the model.
