"""Per-chiplet hardware parameters, each with a unit and a source."""
from __future__ import annotations

import os
from dataclasses import dataclass

import yaml

PARAMS_DIR = os.path.join(os.path.dirname(__file__), "params")


@dataclass(frozen=True)
class Param:
    value: object
    unit: str
    source: str


class HW:
    """Attribute access returns the value; .p[name] has unit and source.

    hw.with_(hbm_bytes=64) returns a copy with overrides (source 'sweep').
    """

    def __init__(self, params: dict[str, Param]):
        object.__setattr__(self, "p", dict(params))

    @classmethod
    def load(cls, *files: str) -> "HW":
        params: dict[str, Param] = {}
        for f in files or ("iris_nominal.yaml",):
            path = f if os.path.isabs(f) or os.path.exists(f) else os.path.join(PARAMS_DIR, f)
            with open(path) as fh:
                for k, v in yaml.safe_load(fh).items():
                    params[k] = Param(v["value"], v.get("unit", ""), v.get("source", ""))
        return cls(params)

    def __getattr__(self, name):
        try:
            return self.p[name].value
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name, value):
        raise AttributeError("HW is immutable; use with_()")

    def with_(self, source: str = "sweep", **kw) -> "HW":
        p = dict(self.p)
        for k, v in kw.items():
            if k not in p:
                raise KeyError(f"unknown parameter {k}")
            p[k] = Param(v, p[k].unit, source)
        return HW(p)

    # ------------------------------------------------------------ derived rates
    def stream_bw(self, src: str) -> float:
        """Achievable bytes/cycle of one DMA stream from `src` into the TCMs.

        min over: source port, DMA engine, TCM write ports, Little's law on the
        DMA's outstanding requests, and (shared interconnect) the bus carrying
        both the read leg and the write leg.
        """
        tcm_wr = self.tile_port_bytes * self.n_tiles
        if src == "sp":
            port, rtt = self.sp_port_bytes, self.sp_rtt
            outstanding = self.dma_outstanding
        elif src == "hbm":
            port, rtt = self.hbm_bytes, self.hbm_rtt
            outstanding = self.dma_outstanding
            if self.l2_on_stream_path:
                rtt += self.l2_extra_latency
                outstanding = min(outstanding, self.l2_outstanding)
        else:
            raise ValueError(src)
        little = outstanding * self.dma_req_bytes / rtt
        bw = min(port, self.dma_bytes, tcm_wr, little)
        if self.interconnect == "shared":
            bw = min(bw, self.sbus_bytes / 2)   # read leg + write leg on one bus
        return bw

    def direct_bw(self) -> float:
        """Path A: both tiles reading the scratchpad over their tile ports."""
        little = self.n_tiles * self.tile_outstanding * self.dma_req_bytes / self.sp_rtt
        return min(self.tile_port_bytes * self.n_tiles, self.sp_port_bytes, self.sbus_bytes, little)

    def d2d_bw(self) -> float:
        """Achievable bytes/cycle on one D2D link for a DMA-driven stream."""
        link = self.d2d_frames * self.d2d_beat_bytes
        little = self.d2d_outstanding * self.d2d_beat_bytes / self.d2d_rtt
        return min(link, little, self.dma_bytes)

    def sources(self) -> list[tuple[str, object, str, str]]:
        return [(k, v.value, v.unit, v.source) for k, v in self.p.items()]
