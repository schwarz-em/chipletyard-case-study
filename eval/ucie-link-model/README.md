# UCIe link model vs RTL

FireSim simulates the D2D link without the UCIe controller and PHY (they cannot be emulated on the FPGA): the
TileLink packetizer with credits stays in the design, a token bucket limits frames to 0.5 per cycle at 1 GHz, a
32-entry TX queue stands in for the controller's queue, and the bridge adds a fixed latency (`+d2d_latency`).
This directory measures that latency on the full UCIe controller + PHY model and compares the model against it, in
two-chip Chipyard VCS RTL simulations at 1 GHz, 16 GT/s.

| Config (`chipyard-chiplet`, branch `ucie-bridge`, not in this repo) | Role |
|---|---|
| `DualUcie1GHzConfig` | reference: two Rocket chips, controller + PHY model |
| `DualUcieNoPhyModel1GHzConfig` | model, Rocket |
| `DualUcieNoPhy1GHzConfig` | no PHY, no model (zero latency) |
| `DualUcieSaturn1GHzConfig` | reference with a Saturn DMA vector unit per core |
| `DualUcieNoPhyModelQueueSaturn1GHzConfig` | model + 32-entry TX queue, Saturn (the FireSim build's model) |

- `src/`: test programs (`ucie-latency.c`, `ucie-traffic.c`, `ucie-dma.c`) and the original per-log parsers.
- `raw/`: logs. `*-mon.log` carry the latency monitor (`ucie-lat` lines); `traffic-*.log` the Rocket traffic test.
  `NOTES.md` is the full study (sections 1–9, including the unexplained ~8-cycle far-SoC service gap behind the
  concurrent-copy error), `PLAN.md` the model's design.
- `scripts/parse_link_model.py` → `results/link-model.csv`, `results/eval.linkmodel.table.txt`, `results/claims.tsv`.
  One-way latency = mean over 98 isolated A and D beats on the reference = 83.01 cycles.

The Saturn DMA rows are transcribed from `NOTES.md` §7 (`raw/dma-transcribed.csv`): their logs were not kept.
Rerunning needs the `ucie-bridge` Chipyard branch and VCS (T2 for this directory); see `../PROVENANCE.md`.
