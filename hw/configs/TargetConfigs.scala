// See LICENSE for license details.

package firechip.chip

import java.io.File

import chisel3._
import chisel3.util.{log2Up}

import org.chipsalliance.cde.config.{Config}
import freechips.rocketchip.tile._
import freechips.rocketchip.tilelink._
import freechips.rocketchip.subsystem._
import freechips.rocketchip.devices.tilelink.{BootROMLocated}
import freechips.rocketchip.devices.debug.{DebugModuleKey}
import freechips.rocketchip.diplomacy.{AddressSet}
import freechips.rocketchip.prci.{AsynchronousCrossing}
import testchipip.cosim.{TracePortKey}
import icenet._

import chipyard.clocking.{ChipyardPRCIControlKey}
import chipyard.harness.{HarnessClockInstantiatorKey}

import scala.collection.immutable.ListMap

// Disables clock-gating; doesn't play nice with our FAME-1 pass
class WithoutClockGating extends Config((site, here, up) => {
  case DebugModuleKey => up(DebugModuleKey).map(_.copy(clockGate = false))
  case ChipyardPRCIControlKey => up(ChipyardPRCIControlKey).copy(enableTileClockGating = false)
})

// Use the firesim clock bridge instantiator. this is required
class WithFireSimHarnessClockBridgeInstantiator extends Config((site, here, up) => {
  case HarnessClockInstantiatorKey => () => new FireSimClockBridgeInstantiator
})

// Testing configurations
// This enables printfs used in testing
class WithScalaTestFeatures extends Config((site, here, up) => {
  case TracePortKey => up(TracePortKey).map(_.copy(print = true))
})

// Multi-cycle regfile for rocket+boom
class WithFireSimMultiCycleRegfile extends Config((site, here, up) => {
  case FireSimMultiCycleRegFile => true
})

// Model multithreading optimization
class WithFireSimFAME5 extends Config((site, here, up) => {
  case FireSimFAME5 => true
})

class WithNIC extends icenet.WithIceNIC(inBufFlits = 8192, ctrlQueueDepth = 64)

// Adds a small/large NVDLA to the system
class WithNVDLALarge extends nvidia.blocks.dla.WithNVDLA("large")
class WithNVDLASmall extends nvidia.blocks.dla.WithNVDLA("small")

// Minimal set of FireSim-related design tweaks - notably discludes FASED, TraceIO, and the BlockDevice
class WithMinimalFireSimDesignTweaks extends Config(
  // Required*: Punch all clocks to FireSim's harness clock instantiator
  new WithFireSimHarnessClockBridgeInstantiator ++
  new chipyard.harness.WithHarnessBinderClockFreqMHz(1000.0) ++
  new chipyard.harness.WithClockFromHarness ++
  new chipyard.harness.WithResetFromHarness ++
  new chipyard.config.WithNoClockTap ++
  new chipyard.clocking.WithPassthroughClockGenerator ++
  // Required: Existing FAME-1 transform cannot handle black-box clock gates
  new WithoutClockGating ++
  // Optional: Do not support debug module w. JTAG until FIRRTL stops emitting @(posedge ~clock)
  new chipyard.config.WithNoDebug ++
  // Required*: Removes thousands of assertions that would be synthesized (* pending PriorityMux bugfix)
  new WithoutTLMonitors
)

// Non-frequency tweaks that are generally applied to all firesim configs
class WithFireSimDesignTweaks extends Config(
  new WithMinimalFireSimDesignTweaks ++
  // Required: Remove the debug clock tap, this breaks compilation of target-level sim in FireSim
  new chipyard.config.WithNoClockTap ++
  // Optional: reduce the width of the Serial TL interface
  new testchipip.serdes.WithSerialTLWidth(4) ++
  // Required*: Scale default baud rate with periphery bus frequency
  new chipyard.config.WithUART(
    baudrate=BigInt(3686400L),
    txEntries=256, rxEntries=256) ++        // FireSim requires a larger UART FIFO buffer,
  new chipyard.config.WithNoUART() ++       // so we overwrite the default one
  // Optional: Adds IO to attach tracerV bridges
  new chipyard.config.WithTraceIO ++
  // Optional: Request 16 GiB of target-DRAM by default (can safely request up to 64 GiB on F1)
  new freechips.rocketchip.subsystem.WithExtMemSize((1 << 30) * 16L) ++
  // Optional: Removing this will require using an initramfs under linux
  new testchipip.iceblk.WithBlockDevice
)

// Tweaks to modify target clock frequencies / crossings to legacy firesim defaults
class WithFireSimHighPerfClocking extends Config(
  // Create clock group for uncore that does not include mbus
  new chipyard.clocking.WithClockGroupsCombinedByName(("uncore", Seq("sbus", "pbus", "fbus", "cbus", "implicit"), Nil)) ++
  // Optional: This sets the default frequency for all buses in the system to 3.2 GHz
  // (since unspecified bus frequencies will use the pbus frequency)
  // This frequency selection matches FireSim's legacy selection and is required
  // to support 200Gb NIC performance. You may select a smaller value.
  new chipyard.config.WithPeripheryBusFrequency(3200.0) ++
  new chipyard.config.WithControlBusFrequency(3200.0) ++
  new chipyard.config.WithSystemBusFrequency(3200.0) ++
  new chipyard.config.WithFrontBusFrequency(3200.0) ++
  new chipyard.config.WithControlBusFrequency(3200.0) ++
  // Optional: These three configs put the DRAM memory system in it's own clock domain.
  // Removing the first config will result in the FASED timing model running
  // at the pbus freq (above, 3.2 GHz), which is outside the range of valid DDR3 speedgrades.
  // 1 GHz matches the FASED default, using some other frequency will require
  // runnings the FASED runtime configuration generator to generate faithful DDR3 timing values.
  new chipyard.config.WithMemoryBusFrequency(1000.0) ++
  new chipyard.config.WithAsynchrousMemoryBusCrossing
)

// Tweaks that are generally applied to all firesim configs setting a single clock domain at 1000 MHz
class WithFireSimConfigTweaks extends Config(
  // 1 GHz matches the FASED default (DRAM modeli realistically configured for that frequency)
  // Using some other frequency will require runnings the FASED runtime configuration generator
  // to generate faithful DDR3 timing values.
  new chipyard.config.WithSystemBusFrequency(1000.0) ++
  new chipyard.config.WithControlBusFrequency(1000.0) ++
  new chipyard.config.WithPeripheryBusFrequency(1000.0) ++
  new chipyard.config.WithControlBusFrequency(1000.0) ++
  new chipyard.config.WithMemoryBusFrequency(1000.0) ++
  new chipyard.config.WithFrontBusFrequency(1000.0) ++
  new WithFireSimDesignTweaks
)

// Tweaks to use minimal design tweaks
// Need to use initramfs to use linux (no block device)
class WithMinimalFireSimHighPerfConfigTweaks extends Config(
  new WithFireSimHighPerfClocking ++
  new freechips.rocketchip.subsystem.WithNoMemPort ++
  new testchipip.soc.WithMbusScratchpad ++
  new WithMinimalFireSimDesignTweaks
)

/**
  * Adds BlockDevice to WithMinimalFireSimHighPerfConfigTweaks
  */
class WithMinimalAndBlockDeviceFireSimHighPerfConfigTweaks extends Config(
  new WithFireSimHighPerfClocking ++
  new freechips.rocketchip.subsystem.WithNoMemPort ++ // removes mem port for FASEDBridge to match against
  new testchipip.soc.WithMbusScratchpad ++ // adds backing scratchpad for memory to replace FASED model
  new testchipip.iceblk.WithBlockDevice(true) ++ // add in block device
  new WithMinimalFireSimDesignTweaks
)

/**
  *  Adds Block device to WithMinimalFireSimHighPerfConfigTweaks
  */
class WithMinimalAndFASEDFireSimHighPerfConfigTweaks extends Config(
  new WithFireSimHighPerfClocking ++
  new WithMinimalFireSimDesignTweaks
)

// Tweaks for legacy FireSim configs.
class WithFireSimHighPerfConfigTweaks extends Config(
  new WithFireSimHighPerfClocking ++
  new WithFireSimDesignTweaks
)

// Tweak more representative of testchip configs
class WithFireSimTestChipConfigTweaks extends Config(
  // Frequency specifications
  new chipyard.config.WithTileFrequency(1000.0) ++       // Realistic tile frequency for a test chip
  new chipyard.config.WithSystemBusFrequency(500.0) ++   // Realistic system bus frequency
  new chipyard.config.WithMemoryBusFrequency(1000.0) ++  // Needs to be 1000 MHz to model DDR performance accurately
  new chipyard.config.WithPeripheryBusFrequency(500.0) ++  // Match the sbus and pbus frequency
  new chipyard.config.WithFrontBusFrequency(500.0) ++      // Match the sbus and fbus frequency
  new chipyard.config.WithControlBusFrequency(500.0) ++    // Match the sbus and cbus frequency
  new chipyard.clocking.WithClockGroupsCombinedByName(("uncore", Seq("sbus", "pbus", "fbus", "cbus", "implicit"), Seq("tile"))) ++
  //  Crossing specifications
  new chipyard.config.WithCbusToPbusCrossingType(AsynchronousCrossing()) ++ // Add Async crossing between PBUS and CBUS
  new chipyard.config.WithSbusToMbusCrossingType(AsynchronousCrossing()) ++ // Add Async crossings between backside of L2 and MBUS
  new freechips.rocketchip.rocket.WithRationalCDCs ++   // Add rational crossings between RocketTile and uncore
  new boom.v3.common.WithRationalBoomTiles ++ // Add rational crossings between BoomTile and uncore
  new WithFireSimDesignTweaks
)

/*******************************************************************************
* Full TARGET_CONFIG configurations. These set parameters of the target being
* simulated.
*
* In general, if you're adding or removing features from any of these, you
* should CREATE A NEW ONE, WITH A NEW NAME. This is because the manager
* will store this name as part of the tags for the AGFI, so that later you can
* reconstruct what is in a particular AGFI. These tags are also used to
* determine which driver to build.
 *******************************************************************************/

//*****************************************************************
// Rocket configs, base off chipyard's RocketConfig
//*****************************************************************
// DOC include start: firesimconfig
class FireSimRocketConfig extends Config(
  new WithDefaultFireSimBridges ++
  new WithFireSimConfigTweaks ++
  new chipyard.RocketConfig)
// DOC include end: firesimconfig

class FireSimRocket1GiBDRAMConfig extends Config(
  new freechips.rocketchip.subsystem.WithExtMemSize((1 << 30) * 1L) ++
  new FireSimRocketConfig)

class FireSimRocketMMIOOnly1GiBDRAMConfig extends Config(
  new freechips.rocketchip.subsystem.WithExtMemSize((1 << 30) * 1L) ++
  new FireSimRocketMMIOOnlyConfig)

class FireSimRocket4GiBDRAMConfig extends Config(
  new freechips.rocketchip.subsystem.WithExtMemSize((1 << 30) * 4L) ++
  new FireSimRocketConfig)

class FireSimRocketMMIOOnly4GiBDRAMConfig extends Config(
  new freechips.rocketchip.subsystem.WithExtMemSize((1 << 30) * 4L) ++
  new FireSimRocketMMIOOnlyConfig)

class FireSimQuadRocketConfig extends Config(
  new WithDefaultFireSimBridges ++
  new WithFireSimConfigTweaks ++
  new chipyard.QuadRocketConfig)

// A stripped down configuration that should fit on all supported hosts.
// Flat to avoid having to reorganize the config class hierarchy to remove certain features
class FireSimSmallSystemConfig extends Config(
  new WithDefaultFireSimBridges ++
  new chipyard.config.WithPeripheryBusFrequency(3200.0) ++
  new chipyard.config.WithControlBusFrequency(3200.0) ++
  new chipyard.config.WithSystemBusFrequency(3200.0) ++
  new chipyard.config.WithFrontBusFrequency(3200.0) ++
  new chipyard.config.WithMemoryBusFrequency(3200.0) ++
  new WithoutClockGating ++
  new WithoutTLMonitors ++
  new freechips.rocketchip.subsystem.WithExtMemSize(1 << 28) ++
  new testchipip.serdes.WithSerialTL(Seq(testchipip.serdes.SerialTLParams(
    client = Some(testchipip.serdes.SerialTLClientParams(totalIdBits = 4)),
    phyParams = testchipip.serdes.DecoupledExternalSyncSerialPhyParams(phitWidth=32, flitWidth=32)
  ))) ++
  new testchipip.iceblk.WithBlockDevice ++
  new chipyard.config.WithUARTInitBaudRate(BigInt(3686400L)) ++
  new freechips.rocketchip.subsystem.WithInclusiveCache(nWays = 2, capacityKB = 64) ++
  new chipyard.RocketConfig)

class FireSimDmiRocketConfig extends Config(
  new chipyard.harness.WithSerialTLTiedOff ++ // (must be at top) tieoff any bridges that connect to serialTL so only DMI port is connected
  new WithDefaultFireSimBridges ++
  new WithFireSimConfigTweaks ++
  new chipyard.dmiRocketConfig)

//*****************************************************************
// Boom config, base off chipyard's LargeBoomV3Config
//*****************************************************************
class FireSimLargeBoomConfig extends Config(
  new WithDefaultFireSimBridges ++
  new WithFireSimConfigTweaks ++
  new chipyard.LargeBoomV3Config)

//*****************************************************************
// Saturn configs, base off chipyard's SaturnConfigs
//*****************************************************************
class FireSimREFV256D128RocketConfig extends Config(
  new WithDefaultFireSimBridges ++
  new WithFireSimConfigTweaks ++
  new chipyard.REFV256D128RocketConfig)

class FireSimGENV256D128ShuttleConfig extends Config(
  new WithDefaultFireSimBridges ++
  new WithFireSimConfigTweaks ++
  new chipyard.GENV256D128ShuttleConfig)

//********************************************************************
// Heterogeneous config, base off chipyard's LargeBoomAndRocketConfig
//********************************************************************
class FireSimLargeBoomAndRocketConfig extends Config(
  new WithDefaultFireSimBridges ++
  new WithFireSimConfigTweaks ++
  new chipyard.LargeBoomAndRocketConfig)

//******************************************************************
// Gemmini NN accel config, base off chipyard's GemminiRocketConfig
//******************************************************************
class FireSimGemminiRocketConfig extends Config(
  new WithDefaultFireSimBridges ++
  new WithFireSimConfigTweaks ++
  new chipyard.GemminiRocketConfig)

class FireSimLeanGemminiRocketConfig extends Config(
  new WithDefaultFireSimBridges ++
  new WithFireSimConfigTweaks ++
  new chipyard.LeanGemminiRocketConfig)

class FireSimLeanGemminiPrintfRocketConfig extends Config(
  new WithDefaultFireSimBridges ++
  new WithFireSimConfigTweaks ++
  new chipyard.LeanGemminiPrintfRocketConfig)

//**********************************************************************************
// Supernode Configurations, base off chipyard's RocketConfig
//**********************************************************************************
class SupernodeFireSimRocketConfig extends Config(
  new WithFireSimHarnessClockBridgeInstantiator ++
  new chipyard.harness.WithHomogeneousMultiChip(n=4, new Config(
    new freechips.rocketchip.subsystem.WithExtMemSize((1 << 30) * 8L) ++ // 8GB DRAM per node
    new FireSimRocketConfig)))

//**********************************************************************************
//* CVA6 Configurations
//*********************************************************************************/
class FireSimCVA6Config extends Config(
  new WithDefaultFireSimBridges ++
  new WithFireSimConfigTweaks ++
  new chipyard.CVA6Config)

//**********************************************************************************
// System with 16 LargeBOOMs that can be simulated with Golden Gate optimizations
// - Requires MTModels and MCRams mixins as prefixes to the platform config
// - May require larger build instances or JVM memory footprints
//*********************************************************************************/
class FireSim16LargeBoomV3Config extends Config(
  new WithDefaultFireSimBridges ++
  new WithFireSimConfigTweaks ++
  new boom.v3.common.WithNLargeBooms(16) ++
  new chipyard.config.AbstractConfig)

class FireSimNoMemPortConfig extends Config(
  new WithDefaultFireSimBridges ++
  new freechips.rocketchip.subsystem.WithNoMemPort ++
  new testchipip.soc.WithMbusScratchpad ++
  new WithFireSimConfigTweaks ++
  new chipyard.RocketConfig)

class FireSimRocketMMIOOnlyConfig extends Config(
  new WithDefaultMMIOOnlyFireSimBridges ++
  new WithFireSimConfigTweaks ++
  new chipyard.RocketConfig)

class FireSimLeanGemminiRocketMMIOOnlyConfig extends Config(
  new WithDefaultMMIOOnlyFireSimBridges ++
  new WithFireSimConfigTweaks ++
  new chipyard.LeanGemminiRocketConfig)

class FireSimRadianceClusterSynConfig extends Config(
  new chipyard.harness.WithHarnessBinderClockFreqMHz(500.0) ++
  new chipyard.config.WithNoTraceIO ++
  new WithDefaultFireSimBridges ++
  new chipyard.config.WithRadBootROM ++
  new WithFireSimConfigTweaks ++
  new chipyard.RadianceClusterSynConfig)

class FireSimLargeBoomCospikeConfig extends Config(
  new WithCospikeBridge ++
  new WithDefaultFireSimBridges ++
  new WithFireSimConfigTweaks++
  new chipyard.LargeBoomV3Config)

class FireSimQuadRocketSbusRingNoCConfig extends Config(
  new chipyard.config.WithNoTraceIO ++
  new WithDefaultFireSimBridges ++
  new WithFireSimConfigTweaks++
  new chipyard.QuadRocketSbusRingNoCConfig)

class FireSimLargeBoomSV39CospikeConfig extends Config(
  new WithCospikeBridge ++
  new WithDefaultFireSimBridges ++
  new WithFireSimConfigTweaks++
  new freechips.rocketchip.rocket.WithSV39 ++
  new chipyard.LargeBoomV3Config)

class CTCFireSimConfig extends Config(
  new WithCTCBridge ++
  new testchipip.ctc.WithCTC(Seq(new testchipip.ctc.CTCParams(
    translationParams = Some(testchipip.soc.OutwardAddressTranslatorParams(
      // Outward CTC: accesses from this chip to offchipAddr+x are interpreted as going off chip via CTC/accesses are routed to CTC.
      // The translator strips that local off-chip base value before forwarding, so
      // the other chip receives onchipAddr+x in its normal Chipyard address map.
      onchipAddr = 0x0L,
      offchipAddr = 0x1000000000L,
      size = ((1L << 32) - 1))),
    phyParams = None))) ++
  new chipyard.iobinders.WithCTCPunchthrough ++
  new FireSimRocketConfig
)

// CTC (no PHY) on the chiplet router's D2D port, through the generic D2D link
// bridge. Off-chip addresses are chipID * 0x800000000 + local address, which
// clears FireSim's 16 GiB of DRAM; see tests/d2d-ctc-test.c.
class D2DCTCFireSimConfig extends Config(
  new WithD2DLinkBridge ++
  new chipyard.iobinders.WithD2DPunchthrough ++
  new testchipip.soc.WithOffchipAddressRange(
    freechips.rocketchip.diplomacy.AddressSet.misaligned(0x800000000L, 0x2000000000L)) ++
  new testchipip.soc.WithChipletRouting(testchipip.soc.ChipletRoutingParams(
    routerParams = testchipip.soc.OffchipRouterParams(tableEntries = 4),
    ports = Seq(new testchipip.ctc.CTCParams(phyParams = None)))) ++
  new FireSimRocketConfig
)

// The Corigine MimicTurbo GT has 8 GiB of host DRAM
class D2DCTCFireSim4GiBDRAMConfig extends Config(
  new freechips.rocketchip.subsystem.WithExtMemSize((1 << 30) * 4L) ++
  new D2DCTCFireSimConfig
)

// UCIe without the PHY (`UciePacketIO`: TL frames with in-band credits) on the
// chiplet router's D2D port, through the generic D2D link bridge. Same address
// layout as D2DCTCFireSimConfig; see tests/d2d-test.c. The link runs on the
// system bus clock, so it adds no clock domain. It is timed like the
// controller + PHY link at 16 GT/s (`UcieLinkModelParams` defaults: 0.5 frames
// per cycle at 1 GHz, 83 cycles one way, which the runtime config's
// `+d2d_latency` must match), with a 32-frame TX queue like the controller's
// `txAQ` (see UCIE_LINK_MODEL_RESULTS.md).
class UCIeFireSimConfig extends Config(
  new WithD2DLinkBridge ++
  new chipyard.iobinders.WithD2DPunchthrough ++
  new testchipip.soc.WithOffchipAddressRange(
    freechips.rocketchip.diplomacy.AddressSet.misaligned(0x800000000L, 0x2000000000L)) ++
  new testchipip.soc.WithChipletRouting(testchipip.soc.ChipletRoutingParams(
    routerParams = testchipip.soc.OffchipRouterParams(tableEntries = 4),
    ports = Seq(edu.berkeley.cs.uciedigital.tilelink.UcieTLParams(
      managerWhere = freechips.rocketchip.subsystem.SBUS,
      phy = false,
      noPhyTxQueueDepth = 32)))) ++
  new FireSimRocketConfig
)

class UCIeFireSim4GiBDRAMConfig extends Config(
  new freechips.rocketchip.subsystem.WithExtMemSize((1 << 30) * 4L) ++
  new UCIeFireSimConfig
)


class IrisFiresimConfig extends Config(
  new firechip.chip.WithDefaultFireSimBridges ++
  new WithFireSimHarnessClockBridgeInstantiator ++
  // new chipyard.harness.WithHarnessBinderClockFreqMHz(1000.0) ++
  new chipyard.harness.WithClockFromHarness ++
  new chipyard.harness.WithResetFromHarness ++
  new chipyard.config.WithNoClockTap ++
  new chipyard.clocking.WithPassthroughClockGenerator ++
  // Required: Existing FAME-1 transform cannot handle black-box clock gates
  new WithoutClockGating ++
  // Optional: Do not support debug module w. JTAG until FIRRTL stops emitting @(posedge ~clock)
  new chipyard.config.WithNoDebug ++

  new testchipip.serdes.WithSerialTL(Seq(
    testchipip.serdes.SerialTLParams(
      manager = None,
      client = Some(testchipip.serdes.SerialTLClientParams()),                                        // Allow chip to access this device's memory (DRAM)
      phyParams = testchipip.serdes.DecoupledExternalSyncSerialPhyParams(phitWidth=32, flitWidth=32)  // serial-tilelink interface with 32 lanes
    ),
    testchipip.serdes.SerialTLParams(
      // port acts as a manager of offchip memory
      manager = Some(testchipip.serdes.SerialTLManagerParams(
        memParams = Seq(testchipip.serdes.ManagerRAMParams(
          address = BigInt("80000000", 16),
          size = BigInt("100000000", 16)
        )),
        isMemoryDevice = true,
        slaveWhere = MBUS
      )),
      // Allow an external manager to probe this chip
      client = Some(testchipip.serdes.SerialTLClientParams()),
      // 16-bit bidir interface, synced to an external clock
      phyParams = testchipip.serdes.DecoupledExternalSyncSerialPhyParams(phitWidth=16, flitWidth=16)  // serial-tilelink interface with 16 lanes
    ))
  ) ++
  
  new chipyard.config.WithUART(
    baudrate=BigInt(3686400L),
    txEntries=256, rxEntries=256) ++        // FireSim requires a larger UART FIFO buffer,
  new chipyard.config.WithNoUART() ++       // so we overwrite the default one

  new chipyard.IrisConfig
)

class IrisFiresimBringupConfig extends Config(
  //=============================
  // Set up TestHarness for standalone-sim
  //=============================
  new firechip.chip.WithDefaultFireSimBridges ++
  new WithFireSimHarnessClockBridgeInstantiator ++
  // new chipyard.harness.WithHarnessBinderClockFreqMHz(1000.0) ++
  new chipyard.harness.WithClockFromHarness ++
  new chipyard.harness.WithResetFromHarness ++
  new chipyard.config.WithNoClockTap ++
  new chipyard.clocking.WithPassthroughClockGenerator ++
  new WithoutClockGating ++

  //=============================
  // Setup the SerialTL side on the bringup device
  //=============================
  new testchipip.serdes.WithSerialTL(Seq(testchipip.serdes.SerialTLParams(
    manager = Some(testchipip.serdes.SerialTLManagerParams(
      memParams = Seq(testchipip.serdes.ManagerRAMParams(                            // Bringup platform can access all memory from 0 to DRAM_BASE
        address = BigInt("00000000", 16),
        size    = BigInt("80000000", 16)
      ))
    )),
    client = Some(testchipip.serdes.SerialTLClientParams()),                                        // Allow chip to access this device's memory (DRAM)
    phyParams = testchipip.serdes.DecoupledInternalSyncSerialPhyParams(phitWidth=16, flitWidth=16, freqMHz = 100) // bringup platform provides the clock
  ))) ++

  //============================
  // Setup bus topology on the bringup system
  //============================
  new testchipip.soc.WithOffchipBusClient(SBUS,                                // offchip bus hangs off the SBUS
    blockRange = AddressSet.misaligned(0x80000000L, (BigInt(1) << 30) * 4)) ++ // offchip bus should not see the main memory of the testchip, since that can be accessed directly
  new testchipip.soc.WithOffchipBus ++                                         // offchip bus

  //=============================
  // Set up memory on the bringup system
  //=============================
  new freechips.rocketchip.subsystem.WithExtMemSize((1 << 30) * 4L) ++         // match what the chip believes the max size should be

  //=============================
  // Set up clocks of the bringup system
  //=============================
  new chipyard.config.WithUniformBusFrequencies(1000) ++   // run all buses of this system at 75 MHz

  // Base is the no-cores config
  new chipyard.NoCoresConfig
)

class IrisFiresimNOCflushCombinedConfig extends Config(
  new WithFireSimHarnessClockBridgeInstantiator ++
  new chipyard.harness.WithMultiChipSerialTL(0, 1, 1, 0) ++                // connect the serial-tl ports of the chips together
  new chipyard.harness.WithMultiChip(0, new IrisFiresimConfig) ++
  new chipyard.harness.WithMultiChip(1, new IrisFiresimBringupConfig)

)
// ============================================================================
// SRAM-vs-BW study (sram-vs-bw-study/plans/M2.md): chipyard.IrisStudyConfig in
// FireSim. Built with PLATFORM_CONFIG HBM2FRFCFS16GBDualPC_BaseCorigineMimicTurboGTConfig
// and runtime conf hbm2-FRFCFS-2000-OP-REFSB-1ch.conf (one FASED HBM2 instance
// per memory channel). The two UCIe ports go through WithD2DLinkBridge; a
// 2-chip run is two simulators of this same config joined by the
// +d2d_fifodir/+d2d_peer_* plusargs, with +d2d_latency=83.
// ============================================================================
class WithFireSimScratchpadURAM extends Config((site, here, up) => {
  case FireSimScratchpadURAM => true
})

class IrisStudyFireSimConfig(spadBytes: BigInt, memChannels: Int = 1, l2KB: Int = 512, l2Banks: Int = 4) extends Config(
  new WithFireSimScratchpadURAM ++
  new WithD2DLinkBridge ++
  new chipyard.iobinders.WithD2DPunchthrough ++
  new firechip.chip.WithDefaultFireSimBridges ++
  new WithFireSimHarnessClockBridgeInstantiator ++
  new chipyard.harness.WithClockFromHarness ++
  new chipyard.harness.WithResetFromHarness ++
  new chipyard.config.WithNoClockTap ++
  new chipyard.clocking.WithPassthroughClockGenerator ++
  // Required: Existing FAME-1 transform cannot handle black-box clock gates
  new WithoutClockGating ++
  // Same reason, for ClockGates inside generators (Saturn's OPU opu_clock_gate):
  // left in, it became a LUT-gated fabric clock and failed hold on every F2 build.
  // Caveat: verified on IrisStudyNoGateRTLConfig that int8 VME, moves and RVV are
  // unchanged, but FP8 sf.mm is NOT (its FMA pipe relies on the gate to hold).
  new chipyard.clocking.WithPassthroughClockGates ++
  // Optional: Do not support debug module w. JTAG until FIRRTL stops emitting @(posedge ~clock)
  new chipyard.config.WithNoDebug ++
  // FireSim requires a larger UART FIFO buffer (as IrisFiresimConfig)
  new chipyard.config.WithUART(baudrate = BigInt(3686400L), txEntries = 256, rxEntries = 256) ++
  new chipyard.config.WithNoUART() ++
  new chipyard.IrisStudyConfig(spadBytes, memChannels, l2KB = l2KB, l2Banks = l2Banks)
)

class IrisStudy8MBFireSimConfig  extends IrisStudyFireSimConfig(BigInt(8) << 20)
class IrisStudy16MBFireSimConfig extends IrisStudyFireSimConfig(BigInt(16) << 20)
// FPGA-fit fallbacks (only if the 8 MiB build doesn't place)
class IrisStudy4MBFireSimConfig  extends IrisStudyFireSimConfig(BigInt(4) << 20)
class IrisStudy4MBSmallL2FireSimConfig extends IrisStudyFireSimConfig(BigInt(4) << 20, l2KB = 256, l2Banks = 2)
// Second HBM bandwidth point if runtime throttling doesn't work (M2 gate 3)
class IrisStudy8MB2ChFireSimConfig extends IrisStudyFireSimConfig(BigInt(8) << 20, memChannels = 2)

// M6 (sram-vs-bw-study): mempress with more outstanding requests. Pair with a
// FASED platform config whose functional-model limit is at least as large
// (WithFuncModelLimits128), or the FASED model still caps reads in flight at 32.
class WithMemPressOutstanding(n: Int) extends Config((site, here, up) => {
  case mempress.MemPressMaxOutstandingReqs => n
})
// M6 "superset" HBM-path images: 32-B (256-bit) memory bus and AXI4 memory port
// (default 8 B) plus 128 mempress outstanding requests. Build with
// PLATFORM_CONFIG=WithFuncModelLimits128_WithHBMQueue32_HBM2FRFCFS16GBDualPC_BaseF2PCIMConfig.
class IrisStudy16MBWideMemMP128FireSimConfig extends Config(
  new WithMemPressOutstanding(128) ++
  new freechips.rocketchip.subsystem.WithEdgeDataBits(256) ++
  new IrisStudy16MBFireSimConfig)
class IrisStudy8MBWideMemMP128FireSimConfig extends Config(
  new WithMemPressOutstanding(128) ++
  new freechips.rocketchip.subsystem.WithEdgeDataBits(256) ++
  new IrisStudy8MBFireSimConfig)

// M6 D1: the m6fix image (study/iris-m6-fasedfix) with 6 GiB of target DRAM, the
// maximum under the address map (DRAM from 0x8000_0000; the L2-bypass alias
// [0x2_8000_0000, 0x4_0000_0000) must stay below 0x5_8000_0000). A distinct class
// so the 1-GiB m6fix config (and its generated-src / driver) is unchanged.
class IrisStudy16MBWideMemMP128Dram6GFireSimConfig extends Config(
  new freechips.rocketchip.subsystem.WithExtMemSize(BigInt(6) << 30) ++
  new IrisStudy16MBWideMemMP128FireSimConfig)

// M7 W3: D1 (m6fix, 6 GiB) with the eight-chiplet address map (chipyard.IrisStudyN8:
// scratchpad at 0x4000_0000, off-chip chip IDs 1..8 at 0x4_0000_0000 * id,
// 8-entry router with chip-ID register at 0x4100).
class IrisStudy16MBWideMemMP128Dram6GN8FireSimConfig extends Config(
  new chipyard.WithIrisStudyN8Map ++
  new IrisStudy16MBWideMemMP128Dram6GFireSimConfig)

// M7: IrisStudy16MBWideMemMP128Dram6GN8FireSimConfig with a third UCIe port (D2D
// link bridge) for 8-chip meshes / the 3-cube. Unused ports: +d2d_peer_<n>_<l>=loopback.
class IrisStudy16MBWideMemMP128Dram6GN8P3FireSimConfig extends Config(
  new chipyard.WithIrisStudyUciePorts(3) ++
  new IrisStudy16MBWideMemMP128Dram6GN8FireSimConfig)
