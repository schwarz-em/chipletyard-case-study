# Hardware: RTL, bitstreams and how each experiment's image was built

All experiments ran on AWS F2 with FireSim. Three FPGA images back every number in the paper:

| Image | AGFI | HWDB entry | Target config | Used by |
|---|---|---|---|---|
| **N8P3** | `agfi-05fc7570d267529a7` | `f2_iris_study_16mb_m7n8p3_q8` | `IrisStudy16MBWideMemMP128Dram6GN8P3FireSimConfig` | `gptoss-e2e/` |
| **N8P3 fix** | `agfi-0f2093c132824f011` | `f2_iris_study_16mb_m7n8p3_fix_q8` (8-entry HBM queue) and `_fix` (32-entry) | the same config | `moe-balance/`, `dlrm-hetero/` (accelerator chiplet), `eval/sim-speed`, `eval/rtt`, `eval/d2d-pull` |
| **Hetero MegaBOOM** | `agfi-00f9eb667361e8f5d` | `f2_hetero_megaboom_d2d` | `HeteroMegaBoomD2DFireSimConfig` | `dlrm-hetero/` (server chiplet) |

Platform config:
- Iris images: `WithFuncModelLimits128_WithHBMQueue32_HBM2FRFCFS16GBDualPC_BaseF2PCIMConfig`.
- MegaBOOM: `FRFCFS16GBQuadRank_BaseF2PCIMConfig`.

All images run at a 35 MHz FPGA clock with the `TIMING` build strategy. Target clocks are 1 GHz. The UCIe link uses the PHY-less link model (`phy = false`) by design, calibrated against the full controller in RTL simulation (`eval/ucie-link-model/`).

## Source of each image

| Image | Chipyard | Submodule changes | FireSim (`sims/firesim`) |
|---|---|---|---|
| N8P3 | `a9c51f6b` (branch `study/iris-m7-n8`) | none: saturn `536774b`, shuttle `a536ed1`, ucie `ac77ccf` | `8c002111` (`study/hbm-f2pcim-m6-load`) |
| N8P3 fix | `a9c51f6b` | saturn + [`patches/saturn-vps-stale-vat-acc-done.patch`](patches/saturn-vps-stale-vat-acc-done.patch), shuttle + [`patches/shuttle-vector-fp-writeback.patch`](patches/shuttle-vector-fp-writeback.patch) | `3c481f483` (`study/hbm-f2pcim`) |
| Hetero MegaBOOM | `a9c51f6b` + the hetero-BOOM config patch (`dlrm-hetero/hw-patches/`) | built in the same tree as N8P3 fix | as N8P3 fix |

Notes on the sources:
- **FireSim fork.** FireSim is the `schwarz-em/firesim` fork. It sits on top of the FASED HBM2 model branch (`tamzidrazzaque/firesim`, `investigation/hbm2-fixed-work`) and adds per-slot `simulation_inputs` and the `+loadmem-bin` preload.
- **F2 builds** need [`patches/aws-fpga-f2-read-synthesis-xdc.patch`](patches/aws-fpga-f2-read-synthesis-xdc.patch) in `platforms/f2/aws-fpga-firesim-f2`. Without it, F2 synthesis ignores FireSim's XDC.
- **ClockGates.** The Iris configs replace Saturn's OPU ClockGate with a pass-through gate (`PassthroughClockGate`, in `a9c51f6b`). Without that, F2 has hold violations.
- **The D2D link bridge driver** (`d2d_link.cc`) is host software. It runs at `a9c51f6b`, except in `dlrm-hetero/`, which adds the `+d2d_latency_switch` and `+d2d_closed_grace` hunks (`dlrm-hetero/hw-patches/`).

Copies of the config files at `a9c51f6b` are in [`configs/`](configs). The Iris chiplet's parameters are in `IrisStudyConfigs.scala` (built on `IrisConfigs.scala`). The FireSim target configs are in `TargetConfigs.scala`.

## Availability (2026-11-18)

| Commit | Where it is |
|---|---|
| chipyard `4d1f2a9e` (parent of `a9c51f6b`) | `schwarz-em/chipyard`, branches `study/iris-m6-load` and `study/iris-d2d-latency-switch` |
| chipyard `a9c51f6b` | **not pushed** (local branch `study/iris-m7-n8`, plus a git bundle) |
| chipyard `da070952` (latency switch, on `4d1f2a9e`) | `schwarz-em/chipyard` `study/iris-d2d-latency-switch` |
| hetero-BOOM config | **uncommitted patch** |
| FireSim `8c002111` | `schwarz-em/firesim` `study/hbm-f2pcim-m6-load` |
| FireSim `3c481f483` | **not pushed** (git bundle only) |
| saturn / shuttle patches | patch files here only |
| `ucb-bar/ucie` `ac77ccf` | public repository |
| AGFIs | private to the AWS account that built them |

## Planned single release tag (T3)

So that one Chipyard commit rebuilds every image:
1. On top of `a9c51f6b`, commit three changes: the hetero-BOOM config, the D2D driver hunks, and submodule bumps to saturn and shuttle commits carrying the two patches.
2. Point `sims/firesim` at `3c481f483`.
3. Push the result as one tag on the Chipyard fork. The saturn, shuttle and FireSim commits go to their forks.
4. Make the three AGFIs public (`aws ec2 modify-fpga-image-attribute --load-permission`), or document a rebuild.

The GPT-OSS run used the pre-fix N8P3 image. Two options:
- Rerun it on the fix image so a single bitstream backs the whole paper (about 3 h on one f2.48xlarge).
- Keep `a9c51f6b` without the patches as a second, documented configuration.
