package chipyard

import scala.collection.immutable.ListMap

import org.chipsalliance.cde.config.{Config, Field, Parameters}
import freechips.rocketchip.diplomacy.{AddressSet}
import org.chipsalliance.diplomacy.lazymodule.{LazyModule}
import freechips.rocketchip.subsystem.{SBUS}
import testchipip.soc.{SubsystemInjector, SubsystemInjectorKey}
import freechips.rocketchip.tilelink.{TLRAM, TLFragmenter, TLBuffer, TLXbar}
import freechips.rocketchip.resources.{MemoryDevice}
import freechips.rocketchip.prci.{ClockSinkDomain, ClockSinkParameters}
import freechips.rocketchip.util.{ECCParams}
import testchipip.soc.{ChipletRoutingParams, OffchipRouterParams}
import edu.berkeley.cs.uciedigital.tilelink.{UcieTLParams}
import saturn.common.{VectorParams}

// ============================================================================
// SRAM-vs-BW study chiplet (sram-vs-bw-study/plans/M2.md, W2)
//
// Iris (iris 0d5ab69 parameters) for FireSim, with the changes the study needs:
//   * 32-B SBUS (WithIrisBusTweaks; commented out in IrisConfig)
//   * main memory on an AXI4 ExtMem port (FASED + HBM model in FireSim)
//     instead of the serial-TL manager port, with an incoherent L2-bypass
//     alias for weight/KV streams (M1 decision D5)
//   * an SBUS scratchpad sized by the study (8 MB / 16 MB builds)
//   * two PHY-less UCIe ports on the chiplet router (M5), as UCIeFireSimConfig
//   * 1 GHz tiles, buses and d2d
//   * no Tacit
//   * a crossbar SBUS instead of Iris's Constellation NoC (sbusNoC = false):
//     the NoC caps DMA copies at ~3.5-5.5 B/cycle (iris docs/NOC_BANDWIDTH.md)
//   * 32-B Shuttle tile port (iris 0d5ab69: 16 B), so a TCM fills at up to
//     32 B/cycle instead of ~15
//   * the mempress memcopy engine (RoCC, on the Rocket tile) for weight/KV
//     streams; Saturn's DMA unit on the Rocket tile is removed (rocketVector)
//   * one Shuttle tile with an int8-only OPU (VectorParams.opuParams), not two
//     with the MX/FP8 OPU: two MX Shuttles (655K LUTs of vector unit each) didn't
//     fit an F2 VU47P (user decision 2026-11-06). Rocket is then hart nShuttles. trace
// Everything else (tiles, Saturn/OPU, TCMs, L2, NoC topology) is IrisConfig's.
// ============================================================================

object IrisStudy {
  val spadBase   = BigInt("580000000", 16)
  val dramBase   = BigInt("80000000", 16)       // rocket-chip ExtMem default base
  val dramBytes  = BigInt(1) << 30               // 1 GiB: the 42M blob is 47 MB
  // L2-bypass alias of ExtMem: the alias spans [bypassBase, 2 * bypassBase).
  // Not rocket-chip's default 0x10_0000_0000 (it overlaps
  // WithOffchipAddressRange(0x8_0000_0000, 0x20_0000_0000)), and not above the
  // off-chip range either: [0x40_0000_0000, 0x80_0000_0000) needs 39 paddr
  // bits, and Sv39 requires vaddrBits (39) > paddrBits. [8 GiB, 16 GiB) is free
  // (scratchpad 0x5_8000_0000, off-chip from 0x8_0000_0000) and keeps paddr at
  // 38 bits. DRAM 0x8000_0000 is reached uncached at 0x2_8000_0000.
  val bypassBase = BigInt("200000000", 16)
  val ucieBases  = Seq(BigInt(0x200000), BigInt(0x208000)) // as iris 0d5ab69

  // Substring that names the ExtMem path's SBUS edges in the NoC: the four L2
  // bank edges and the L2-bypass edge all carry the memory port's slave name,
  // told apart only by Constellation's "[k]|" suffix, so one key maps all five
  // to the L2 node. Elaboration names them "system[0]|".."system[3]|" (L2
  // banks) and "system[4]|" (bypass). iris-cy used "serdesser" when memory sat
  // behind the serial-TL manager port.
  val memEdgeKey = "system["
}

/** Main memory on AXI4 ExtMem plus the L2-bypass alias. Replaces the serial-TL
  * manager port (WithIrisStudyUncore drops WithNoMemPort and that port).
  */
class WithIrisStudyMemory(nChannels: Int = 1) extends Config(
  new freechips.rocketchip.subsystem.WithExtMemSbusBypass(IrisStudy.bypassBase) ++
  new freechips.rocketchip.subsystem.WithExtMemSize(IrisStudy.dramBytes) ++
  new freechips.rocketchip.subsystem.WithNMemoryChannels(nChannels)
)

/** Two PHY-less UCIe ports on the chiplet router, timed in FireSim by
  * WithD2DLinkBridge's UcieLinkModel (0.5 frames/cycle, 83 cycles one way at
  * 1 GHz). The off-chip address range is already set by WithIrisUncore.
  */
class WithIrisStudyUcie extends Config(
  new testchipip.soc.WithChipletRouting(ChipletRoutingParams(
    routerParams = OffchipRouterParams(tableEntries = 4),
    ports = IrisStudy.ucieBases.map { a =>
      UcieTLParams(address = a, managerWhere = SBUS, phy = false, noPhyTxQueueDepth = 32)
    }))
)

/** SBUS scratchpad whose storage is one beat-wide memory per bank.
  *
  * testchipip's BankedScratchpad builds TLRAM with byte-granular writes, which
  * emits 32 separate 8-bit-wide arrays per bank (one per byte lane). On an
  * FPGA those can't use URAM efficiently (a 128K x 8 lane takes 32 URAM288,
  * 8 of 72 bits used), so an 8 MiB scratchpad needs ~2,048 RAMB36 or ~2,048
  * URAM -- more than an F2 has. Here TLRAM gets ECC granularity = beatBytes
  * with the identity code, so each bank is ONE (beatBytes*8)-bit-wide array
  * (mem_0): 4 MiB per bank = 128K x 256 bits = 128 URAM288 (4 wide x 32
  * deep). Sub-beat writes become read-modify-write inside TLRAM; weight/KV
  * streams write and read full beats.
  * Same layout as testchipip WithScratchpad(banks = n, subBanks = 1): banks
  * interleaved at cache-block stride, instance names bank / bank_N / ram.
  */
case class IrisStudySpadParams(base: BigInt, size: BigInt, banks: Int)
case object IrisStudySpadKey extends Field[Option[IrisStudySpadParams]](None)

class IrisStudySpadBank(address: AddressSet, beatBytes: Int, devOverride: MemoryDevice)(implicit p: Parameters)
    extends ClockSinkDomain(ClockSinkParameters())(p) {
  val xbar = TLXbar()
  val ram = LazyModule(new TLRAM(
    address = address,
    beatBytes = beatBytes,
    ecc = ECCParams(bytes = beatBytes),       // identity code: one beat-wide word, no ECC bits
    devOverride = Some(devOverride)) {
    override lazy val desiredName = "TLRAM_IrisStudySpad"
  })
  ram.node := TLFragmenter(beatBytes, p(freechips.rocketchip.subsystem.CacheBlockBytes), nameSuffix = Some("IrisStudySpad")) := TLBuffer() := xbar
  override lazy val desiredName = "IrisStudySpadBank"
}

case object IrisStudySpadInjector extends SubsystemInjector((p, baseSubsystem) => {
  p(IrisStudySpadKey).foreach { params =>
    implicit val q: Parameters = p
    val bus = baseSubsystem.locateTLBusWrapper(SBUS)
    val stripe = p(freechips.rocketchip.subsystem.CacheBlockBytes)
    val mask = (params.banks - 1) * stripe
    val device = new MemoryDevice
    (0 until params.banks).foreach { b =>
      val bank = LazyModule(new IrisStudySpadBank(
        AddressSet(params.base + stripe * b, params.size - 1 - mask), bus.beatBytes, device))
      bank.clockNode := bus.fixedClockNode
      bus.coupleTo(s"iris-study-spad-$b") { bank.xbar := bus { TLBuffer() } := _ }
    }
  }
})

class WithIrisStudyWideScratchpad(base: BigInt, size: BigInt, banks: Int = 2) extends Config((site, here, up) => {
  case IrisStudySpadKey => Some(IrisStudySpadParams(base, size, banks))
  case SubsystemInjectorKey => up(SubsystemInjectorKey) + IrisStudySpadInjector
})

/** WithIrisUncore (iris-cy) minus WithNoMemPort and the serial-TL manager port,
  * with the scratchpad sized by the study. The serial-TL client port (TSI
  * loading, HTIF) comes from AbstractConfig: 32-bit, external clock.
  */
class WithIrisStudyUncore(spadBytes: BigInt, l2KB: Int = 512, l2Banks: Int = 4, wideSpad: Boolean = true) extends Config(
  new freechips.rocketchip.subsystem.WithoutTLMonitors ++
  new testchipip.soc.WithOffchipAddressRange(AddressSet.misaligned(0x800000000L, 0x2000000000L)) ++

  // L2, as Iris
  new chipyard.config.WithInclusiveCacheInteriorBuffer ++
  new chipyard.config.WithInclusiveCacheExteriorBuffer ++
  new freechips.rocketchip.subsystem.WithInclusiveCache(nWays = 4, capacityKB = l2KB, outerLatencyCycles = 4) ++
  new freechips.rocketchip.subsystem.WithNBanks(l2Banks) ++

  // SBUS scratchpad: Iris's 2 banks at 0x5_8000_0000, study-sized. wideSpad:
  // one beat-wide memory per bank (FPGA URAM-friendly); otherwise testchipip's.
  (if (wideSpad) new WithIrisStudyWideScratchpad(IrisStudy.spadBase, spadBytes, banks = 2)
   else new Config(
     new testchipip.soc.WithNoScratchpadMonitors ++
     new testchipip.soc.WithScratchpad(base = IrisStudy.spadBase, size = spadBytes, banks = 2, partitions = 1))) ++

  new testchipip.soc.WithNoScratchpads ++   // drops AbstractConfig's MBUS scratchpad
  new chipyard.config.AbstractConfig
)

/** The mempress memcopy engine (mempress `dma` branch, RoCC custom2) on Rocket
  * hart 2 only: separate read and write L2 helpers, 32-B beats, 32 outstanding
  * requests each. Shuttle tiles also read BuildRoCC, so WithMultiRoCC scopes
  * it. Driver: sram-vs-bw-study/llm-bm/bench/dma_compare.c (mempress_copy).
  */
class WithIrisStudyMempress(rocketHart: Int) extends Config(
  new chipyard.config.WithMultiRoCC ++
  new chipyard.config.WithMultiRoCCFromBuildRoCC(rocketHart) ++
  new mempress.WithMemPress(maxStreams = 1, beatBytes = 32, useMemLoader = true)
)

/** The study chiplet (no harness/FireSim specifics). */
class IrisStudyConfig(
  spadBytes: BigInt = BigInt(8) << 20,
  memChannels: Int = 1,
  sbusNoC: Boolean = false,      // true: Iris's Constellation NoC (for the NoC findings)
  mempressDMA: Boolean = true,
  tilePortBytes: Int = 32,       // Shuttle tile (TCM) port; iris 0d5ab69 uses 16
  nShuttles: Int = 1,            // Iris has 2; the study FPGA build fits 1
  int8OPU: Boolean = true,       // VectorParams.opuParams (int8 VME) instead of opuMxParams (+MX/FP8)
  rocketVector: Boolean = false, // Saturn DMA vector unit on the Rocket tile (Iris has it)
  l2KB: Int = 512,               // FPGA-fit fallbacks may shrink the L2 (Iris: 512 KiB, 4 banks)
  l2Banks: Int = 4,
  wideSpad: Boolean = true       // beat-wide scratchpad memory (URAM-friendly); false = testchipip's
) extends Config(
  new chipyard.harness.WithAbsoluteFreqHarnessClockInstantiator ++

  // 1 GHz everywhere (tiles, buses, d2d), as the UCIe bridge configs
  new chipyard.WithUcieChipletFrequency(1000.0) ++

  new WithIrisStudyUcie ++
  new WithIrisStudyMemory(memChannels) ++
  (if (mempressDMA) new WithIrisStudyMempress(rocketHart = nShuttles) else Parameters.empty) ++

  // ==================================
  // Buses: IrisConfig's SBUS NoC, plus the study's new edges
  // ==================================
  (if (!sbusNoC) Parameters.empty else new constellation.soc.WithSbusNoC(
    IrisNoCParams(
      constellation.protocol.DiplomaticNetworkNodeMapping(
        inNodeMapping = ListMap(
          "Core 0 ICache" -> 0,      // Shuttle 0 (left)
          "Core 1 ICache" -> 2,      // Shuttle 1 (right)
          "serial_tl_0_0[0]" -> 6,   // Front BUS
          "Core 2 DCache" -> 4,      // RocketTile (Saturn DMA)
          "stream[" -> 4,            // mempress memcopy read/write helpers on hart 2 (IrisStudyMempressRTLConfig only)
          "ucie-client" -> 5         // both UCIe client edges ("[0]|", "[1]|")
        ),
        outNodeMapping = ListMap(
          "Core 0 TCM" -> 0,         // Shuttle 0 TCM (left)
          "Core 1 TCM" -> 2,         // Shuttle 1 TCM (right)
          "ctrls[0]" -> 6,           // PBUS
          IrisStudy.memEdgeKey -> 3, // L2 banks 0-3 and the L2 bypass (MBUS side)
          "ucie[0]" -> 5,            // both UCIe ports: the chiplet router presents one manager edge
          "ram[0]|" -> 1,            // SBUS scratchpad bank 0
          "ram[1]|" -> 1             // SBUS scratchpad bank 1
        )
      )
    ),
    inlineNoC = true
  )) ++
  new WithIrisBusTweaks ++           // 32-B SBUS

  // ==================================
  // Rocket + Saturn DMA (hart 2)
  // ==================================
  (if (rocketVector) new saturn.rocket.WithRocketVectorUnit(256, 256, VectorParams.dmaParams) else Parameters.empty) ++
  new WithIrisRocketCore ++

  // ==================================
  // Shuttle tiles + Saturn/OPU (harts 0-1)
  // ==================================
  new saturn.shuttle.WithShuttleVectorUnit(256, 128, if (int8OPU) VectorParams.opuParams else VectorParams.opuMxParams) ++
  new shuttle.common.WithShuttleTileBeatBytes(tilePortBytes) ++   // iris 0d5ab69: 16, iris-cy: 32
  new shuttle.common.WithTCM(size = 128L << 10, banks = 2) ++
  new shuttle.common.WithShuttleTileBoundaryBuffers() ++
  new shuttle.common.WithL1ICacheWays(2) ++
  new shuttle.common.WithL1ICacheSets(64) ++
  new shuttle.common.WithL1DCacheWays(2) ++
  new shuttle.common.WithL1DCacheBanks(1) ++
  new shuttle.common.WithL1DCacheTagBanks(1) ++
  new shuttle.common.WithNShuttleCores(nShuttles) ++

  new WithIrisStudyUncore(spadBytes, l2KB, l2Banks, wideSpad)
)

/** Chipyard RTL sim (sims/vcs) of the study chiplet (crossbar SBUS, mempress),
  * both D2D ports tied off, memory on the harness's SimDRAM.
  */
class IrisStudyRTLConfig extends Config(
  new chipyard.harness.WithD2DTiedOff ++
  new IrisStudyConfig
)

/** IrisStudyRTLConfig with every ClockGate replaced by a pass-through, as in the
  * FireSim configs. Checks that ungating Saturn's OPU doesn't change behavior.
  */
class IrisStudyNoGateRTLConfig extends Config(
  new chipyard.clocking.WithPassthroughClockGates ++
  new IrisStudyRTLConfig
)

/** Iris's interconnect as taped out (iris 0d5ab69): Constellation SBUS NoC and
  * 16-B Shuttle tile ports. Reproduces the NoC copy-bandwidth findings (iris
  * docs/NOC_BANDWIDTH.md).
  */
class IrisStudyNoCRTLConfig extends Config(
  new chipyard.harness.WithD2DTiedOff ++
  new IrisStudyConfig(sbusNoC = true, tilePortBytes = 16, nShuttles = 2, int8OPU = false, rocketVector = true, wideSpad = false)
)

/** IrisStudyNoCRTLConfig with a crossbar SBUS: same 16-B tile ports, so the
  * difference from IrisStudyNoCRTLConfig is the NoC alone.
  */
class IrisStudyXbar16RTLConfig extends Config(
  new chipyard.harness.WithD2DTiedOff ++
  new IrisStudyConfig(tilePortBytes = 16, nShuttles = 2, int8OPU = false, rocketVector = true, wideSpad = false)
)

// ============================================================================
// M7 W3: eight chiplets (sram-vs-bw-study/plans/M7.md)
//
// Constraints that fix the map:
//   * Shuttle hard-codes Sv39 (pgLevels = 3, useVM = true), so vaddrBits = 39 and
//     rocket-chip requires vaddrBits > paddrBits: every address must be below
//     2^38 = 0x40_0000_0000. (M7's suggested base 0x10_0000_0000 would put chip 8
//     at 0x80_0000_0000-0x90_0000_0000: 40 bits.)
//   * testchipip's OffchipRouter takes the chip ID from addr[37 : log2(base)] and
//     the D2D translator strips that tag only when it equals the local chip ID, so
//     every locally addressable byte that a peer must reach (the TP receive buffer
//     is in the scratchpad) has to sit below the off-chip base.
//   * Chip IDs 1..8 at base B occupy [B, 9B) < 2^38, so B <= 2^34.
// Map (local view; peer r sees local address a at a + 0x4_0000_0000 * r):
//   0x4000_0000  +16 MiB   SBUS scratchpad (moved from 0x5_8000_0000)
//   0x7000_0000  +128 KiB  Shuttle TCM (unchanged)
//   0x8000_0000  +6 GiB    DRAM (unchanged, D1)
//   0x2_8000_0000-0x4_0000_0000  L2-bypass alias of DRAM (unchanged)
//   0x4_0000_0000-0x24_0000_0000 off-chip, chip IDs 1..8 (4-bit tag addr[37:34])
// Router: 8 table entries -> 4-bit chip IDs (idWidth = log2(entries) + 1), enough
// for 7 peers routed over two ports with pass-through: an incoming D2D request
// whose tag isn't ours keeps its address, crosses the SBUS and leaves through
// the router again. Table registers: entry i at 0x4000 + 32 i; chip-ID register
// at 0x4000 + 8 * 32 = 0x4100 (was 0x4080 with 4 entries).
// ============================================================================
object IrisStudyN8 {
  val offchipBase  = BigInt("400000000", 16)
  val nChipIds     = 8
  val spadBase     = BigInt("40000000", 16)
  val routerEntries = 8
  // UCIe port n's (unused without a PHY) register base: Iris's two, then 0x8000 apart
  def ucieBases(n: Int): Seq[BigInt] = Seq.tabulate(n)(i => BigInt(0x200000) + 0x8000 * i)
}

/** `nPorts` PHY-less UCIe ports on the study chiplet's router (WithIrisStudyUcie has 2). */
class WithIrisStudyUciePorts(nPorts: Int) extends Config((site, here, up) => {
  case testchipip.soc.ChipletRoutingKey => up(testchipip.soc.ChipletRoutingKey).map { r =>
    require(r.ports.nonEmpty)
    val proto = r.ports.head.asInstanceOf[UcieTLParams]
    r.copy(ports = IrisStudyN8.ucieBases(nPorts).map(a => proto.copy(address = a)))
  }
})

/** Off-chip window for chip IDs 1..nChipIds at `base` and a router with `entries` table entries. */
class WithIrisStudyOffchipMap(base: BigInt = IrisStudyN8.offchipBase, nChipIds: Int = IrisStudyN8.nChipIds,
                              entries: Int = IrisStudyN8.routerEntries) extends Config(
  new testchipip.soc.WithOffchipAddressRange(AddressSet.misaligned(base, base * nChipIds)) ++
  new Config((site, here, up) => {
    case testchipip.soc.ChipletRoutingKey => up(testchipip.soc.ChipletRoutingKey).map(r =>
      r.copy(routerParams = r.routerParams.copy(tableEntries = entries)))
  })
)

/** Move the study's (wide) SBUS scratchpad. */
class WithIrisStudySpadBase(base: BigInt) extends Config((site, here, up) => {
  case IrisStudySpadKey => up(IrisStudySpadKey).map(_.copy(base = base))
})

/** The M7 eight-chiplet address map on top of any IrisStudyConfig. */
class WithIrisStudyN8Map extends Config(
  new WithIrisStudySpadBase(IrisStudyN8.spadBase) ++
  new WithIrisStudyOffchipMap
)

class IrisStudyN8RTLConfig extends Config(
  new WithIrisStudyN8Map ++
  new IrisStudyRTLConfig
)

/** RTL check of the M7 eight-chiplet map (tests/ring8-test.c): small Rocket
  * chiplets with Iris's D2D side under the N8 map -- two PHY-less UCIe ports on
  * an 8-entry router, off-chip IDs 1..8 at 0x4_0000_0000 * id, and a (64 KiB)
  * SBUS scratchpad at Iris N8's 0x4000_0000 -- wired as a ring of
  * `nChips`: chip i's port 1 to chip i+1's port 0. Tests the router, the
  * translator and multi-hop pass-through without eight Shuttle/Saturn cores.
  */
class IrisStudyN8RingChipletConfig(nPorts: Int = 2) extends Config(
  new chipyard.harness.WithD2DLoopback ++   // overridden by the multi-chip binders, as DualUcieNoPhyConfig
  new chipyard.iobinders.WithD2DPunchthrough ++
  new chipyard.iobinders.WithSerialTLPunchthrough ++
  new WithIrisStudyOffchipMap ++
  new testchipip.soc.WithChipletRouting(ChipletRoutingParams(
    ports = IrisStudyN8.ucieBases(nPorts).map { a =>
      UcieTLParams(address = a, managerWhere = SBUS, phy = false, noPhyTxQueueDepth = 32)
    })) ++
  new testchipip.soc.WithScratchpad(base = IrisStudyN8.spadBase, size = BigInt(64) << 10, busWhere = SBUS) ++
  new chipyard.RocketConfig
)

class WithD2DRing(nChips: Int) extends Config(
  (0 until nChips).map { i =>
    new chipyard.harness.WithMultiChipD2D(chip0 = i, chip1 = (i + 1) % nChips, chip0portId = 1, chip1portId = 0): Parameters
  }.reduce(_ ++ _)
)

class IrisStudyRingRTLConfig(nChips: Int) extends Config(
  new chipyard.harness.WithAbsoluteFreqHarnessClockInstantiator ++
  new chipyard.harness.WithANDSuccessFn ++
  new WithD2DRing(nChips) ++
  new chipyard.harness.WithHomogeneousMultiChip(nChips, new IrisStudyN8RingChipletConfig)
)
class IrisStudyN8RingRTLConfig extends IrisStudyRingRTLConfig(8)

/** 3-cube (= 2x4 torus): chip i's port d to chip i ^ (1 << d)'s port d. Needs log2(nChips) ports. */
class WithD2DHypercube(nChips: Int) extends Config({
  val dims = Integer.numberOfTrailingZeros(nChips)
  require(nChips == (1 << dims), "hypercube needs a power-of-2 chip count")
  (for (d <- 0 until dims; i <- 0 until nChips if (i & (1 << d)) == 0) yield
    new chipyard.harness.WithMultiChipD2D(chip0 = i, chip1 = i | (1 << d), chip0portId = d, chip1portId = d): Parameters
  ).reduce(_ ++ _)
})

class IrisStudyCubeRTLConfig(nChips: Int) extends Config(
  new chipyard.harness.WithAbsoluteFreqHarnessClockInstantiator ++
  new chipyard.harness.WithANDSuccessFn ++
  new WithD2DHypercube(nChips) ++
  new chipyard.harness.WithHomogeneousMultiChip(nChips, new IrisStudyN8RingChipletConfig(nPorts = Integer.numberOfTrailingZeros(nChips)))
)
class IrisStudyN8CubeRTLConfig extends IrisStudyCubeRTLConfig(8)

/** The Iris study chiplet under the N8 map with three UCIe ports (mesh / 3-cube). */
class IrisStudyN8P3RTLConfig extends Config(
  new WithIrisStudyUciePorts(3) ++
  new WithIrisStudyN8Map ++
  new IrisStudyRTLConfig
)

/** Flat 2 x (n/2) mesh, chips numbered as a snake (top row left to right, bottom
  * row right to left) so ports 0/1 form the ring (WithD2DRing: every ring link is
  * between physical neighbours) and port 2 adds the inner rungs, rank c <-> rank
  * n-1-c for columns c = 1 .. n/2-2. The four corner chips leave port 2 unused
  * (looped back, as +d2d_peer_<n>_2=loopback in FireSim).
  */
class WithD2DLadder(nChips: Int) extends Config(
  new WithD2DRing(nChips) ++
  (1 to nChips / 2 - 2).map { c =>
    new chipyard.harness.WithMultiChipD2D(chip0 = c, chip1 = nChips - 1 - c, chip0portId = 2, chip1portId = 2): Parameters
  }.foldLeft(Parameters.empty)(_ ++ _)
)

class IrisStudyMeshRTLConfig(nChips: Int) extends Config(
  new chipyard.harness.WithAbsoluteFreqHarnessClockInstantiator ++
  new chipyard.harness.WithANDSuccessFn ++
  new WithD2DLadder(nChips) ++
  new chipyard.harness.WithHomogeneousMultiChip(nChips, new IrisStudyN8RingChipletConfig(nPorts = 3))
)
class IrisStudyN8MeshRTLConfig extends IrisStudyMeshRTLConfig(8)
