# M4 gate 5, F2 attempt 1 (invalid hardware)

AGFI agfi-0c69c7419aaa547df (4 MiB, chipyard study/iris-m2-f2pcim @ 158010b7), with
+d2d_latency=3072 and +fesvr-step-size=3072. Binaries: build-fpga/m4 (study 99dce05).
Every VME result is corrupt because the OPU clock gate violates hold timing
(post-route WHS -2.7 ns). Details are in plans/M4.md (Results log, "Gate 5, F2 attempt 1").

| log | what it shows |
|---|---|
| 4mb-ref-15M-B1-n32, 4mb-s4-15M-B1-n32-Cmax | check.py FAIL with logits ~1e6; RECB differs between the two runs |
| *.HUNG | the other four VME runs, hung partway through |
| 4mb-dbg-*, spike-dbg-ref-B1.txt | FWD_DEBUG: first divergence is the layer-0 wq matmul |
| 4mb-fs_mm, fs_mm.spike.txt, fs_mm7-gated-metasim.log | bench/fs_mm.c: VME fails on F2 at every shape with varying output; the gated metasim and Spike pass |
| 4mb-vme-directed, 4mb-vme-i8-gemm | study-2's VME tests: fail on F2, pass in RTL |
