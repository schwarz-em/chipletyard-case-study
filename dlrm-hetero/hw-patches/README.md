# Hardware and bridge-driver patch for the DLRM study

`hetero-boom-config-on-a9c51f6b.v3.patch` applies to Chipyard `study/iris-m7-n8` @ `a9c51f6b`
(`git apply` from the Chipyard root). It contains:

- `generators/firechip/chip/src/main/scala/TargetConfigs.scala`: `HeteroMegaBoomD2DFireSimConfig` (MegaBoomV3,
  4 GiB DDR3, UART + BlockDev, one PHY-less UCIe D2D port with the accelerator chiplet's `UcieTLParams`, 32-B SBUS,
  the N = 8 off-chip address map, chip ID 1, all clocks 1 GHz) and the LargeBoomV3 variant
  `HeteroBoomD2DFireSimConfig` (not used for the paper).
- `generators/firechip/bridgestubs/src/main/cc/bridges/d2d_link.{cc,h}`: the D2D bridge driver's
  `+d2d_latency_switch=<cycle>:<latency>` (cycle-exact runtime change of the link latency; every link transaction
  must finish before `<cycle>`) and `+d2d_closed_grace=<cycles>` (how long a node keeps running after its peer
  closes the link). The latency switch alone is also on `schwarz-em/chipyard` branch
  `study/iris-d2d-latency-switch` @ `da070952`, which is based on `4d1f2a9e`, not `a9c51f6b`.

The MegaBOOM bitstream (`agfi-00f9eb667361e8f5d`) was built with this patch applied in the same FireSim manager
build tree as the accelerator's fix image (`agfi-0f2093c132824f011`): `a9c51f6b` plus uncommitted changes, including the
pass-through clock gates. The exact contents of that tree are still to be recorded in `hw/`. The FireSim runs need the patched driver on the run host
(`het-D4r3.sh` checks its md5).
