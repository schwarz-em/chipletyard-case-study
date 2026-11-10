# M6 gate 0b: loading a 64 MiB data image on F2 (plans/M6.md D2)

Run by firesim-aws on 2026-11-10. **Result: path B (`+loadmem-bin`) is chosen.** Both paths load at
about 9.2-9.3 MB/s, and the data checks clean (`LOADCHK ok bad 0`). claude-study-M6 accepted
9.2 MB/s as "minutes per GB".

## Setup

- **Image:** f2_iris_study_16mb_m6fix (agfi-060c71d03f44d5770), `hbm2-FRFCFS-2000-OP-REFSB-1ch-q32.conf`.
- **Instance:** f2.12xlarge, single node, D2D links in loopback.
- **Args:** `+d2d_latency=3072 +fesvr-step-size=3072`.
- **Binaries:** `llm-bm/build-fpga/m6-load/` (MANIFEST.txt):
  - `loadtest-tsi64.riscv` carries the image as a second PT_LOAD at 0x9000_0000.
  - `loadtest.riscv` carries no data.
  - `img64.img` is the raw image: a 4 KiB header plus 64 MiB.
- **Target-to-host DRAM mapping:** the FASED region offset is -0x8000_0000, so target 0x9000_0000 is host
  offset 0x1000_0000. It is the same for TSI and LoadMem (`mem_host_offset` in the generated header).
- **LoadMem widget:** `mem` AXI4Config {id 16, addr 36, data 64}, so 8-B beats and `mem_data_chunk` = 2
  (32-bit words per beat).

## Results

| Path | What | Load | LOADCHK | Wall (whole run) |
|---|---|---|---|---|
| A stock | ELF segment, fesvr TSI → loadmem bypass (GMP) | 67,159,584 B in 7.280 s = **9.23 MB/s** | ok, bad 0, 118,218,870 cycles | 18.5 s |
| A optimized | same, raw words (no GMP) | 67,159,584 B in 7.280 s = **9.23 MB/s** | ok, bad 0, 118,218,870 cycles | 18.5 s |
| B | `+loadmem-bin=*-img64.img@0x10000000` | 67,112,960 B in 7.212 s = **9.31 MB/s** | ok, bad 0, 118,218,870 cycles | 11.1 s |

Logs: `A-stock-loadtest-tsi64.uartlog`, `A-opt-loadtest-tsi64.uartlog`, `B-loadbin.uartlog`.

## Findings

- **On this config, path A is not TSI-bound.** `tsibridge` is built with `has_mem=true`, so fesvr's ELF
  writes become `loadmem_write_reqs`. `tsi_bypass_via_loadmem()` sends them as LoadMem
  `write_mem_chunk` bursts of 4 KiB, and they drain all at once (a single 67 MB drain). Per-tick MMIO
  polling of the TSI link plays no part.
- **Both paths are bound by the 32-bit OCL MMIO write.** Removing GMP changed nothing: 7.280 s both
  times. Each 8-B beat takes two `W_DATA` pokes, so 16.8M `fpga_pci_poke` calls in 7.28 s works out to
  about 433 ns per poke on BAR0. Going faster would need a PCIS (BAR4) burst or DMA path into FASED host
  DRAM, which is new RTL. That is not needed, since 9.2 MB/s is accepted.
- **Path B advantages:**
  - It loads in `init_dram`, before the target starts, so it costs no target cycles and leaves the ELF small.
  - It takes per-node images through a glob.
  - In multi-node runs, a node that finishes loading early blocks in its D2D link's first tick until
    its peers start. Load skew therefore never becomes target-time skew.

## Projected load times at 9.3 MB/s

| Image | Time |
|---|---|
| 326 MB (gate 8 TP shard) | about 35 s |
| 964 MB (one 20B layer) | about 104 s |
| 4.3 GB (worst case) | about 7.7 min |

## How to use path B (driver changes)

The driver changes are local branches on the F2 manager, not yet pushed:

| Repo | Branch | Commit | Change |
|---|---|---|---|
| firesim | `study/hbm-f2pcim-m6-load` | 9b602c06 | loadmem.cc prints time and MB/s |
| firesim | `study/hbm-f2pcim-m6-load` | 957b57e7 | `write_mem_chunk_raw` + `+loadmem-bin=<file>@<host offset>` (4 KiB raw bursts, from `simulation_t::init_dram`) |
| firesim | `study/hbm-f2pcim-m6-load` | 5d24e8e4 | `+loadmem-bin` may be a glob that matches exactly one file in the slot's sim dir |
| chipyard-iris-cg | `study/iris-m6-load` | 5fcb7b47 | tsibridge times the loadmem-bypass drain |
| chipyard-iris-cg | `study/iris-m6-load` | aa546e5c | tsibridge uses `write_mem_chunk_raw` |
| chipyard-iris-cg | `study/iris-m6-load` | b778d91f | firesim bump |

`study/iris-m6-load` sits on top of `study/iris-m6-d1` and `study/iris-m6-fasedfix`.

**Workload JSON.** Ship the image as a per-job `simulation_inputs` entry with `"rootfs": null`. Do not
use it as the rootfs: FireSim `mount -o loop`s the rootfs at copy-back and aborts on a raw image.
FireSim copies each `simulation_inputs` file into the slot as `<job>-<file>`. Example:

```json
{"name": "loadbin", "bootbinary": "../bins/loadtest.riscv", "rootfs": null, "simulation_inputs": ["img64.img"]}
```

**Plusarg.** Use the target address minus 0x8000_0000 as the host offset. Example:

```
+loadmem-bin=*-img64.img@0x10000000
```

**Per-node images** (one shared plusarg string): give each job its own `simulation_inputs` file and
use a glob that matches each job's file, e.g. `+loadmem-bin=*-20b-L13-tp?-r?.img@0x04000000`.
