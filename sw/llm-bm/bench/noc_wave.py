#!/usr/bin/env python3
"""Analyse an fsdb2vcd dump of Constellation OutputUnits (plans/NOC-investigation.md, test 6).

  noc_wave.py <dump.vcd> <clock signal suffix> [t0 t1]

For every OutputUnit scope in the dump, over the steady-state window [t0, t1) (ps; default: middle 80%
of the window in which that unit sent flits), reports:
  - flits/cycle on the link, split by vnet and head/tail
  - per-VC: fraction of cycles occupied, packets carried, mean alloc->vc_free hold time (cycles)
"""
import sys, re, collections

def parse(path):
    ids, sigs = {}, collections.defaultdict(list)   # id -> [names]; name -> [(t, val)]
    scope = []
    t = 0
    with open(path) as f:
        for line in f:
            if line.startswith('$scope'):
                scope.append(line.split()[2])
            elif line.startswith('$upscope'):
                scope.pop()
            elif line.startswith('$var'):
                p = line.split()
                ids.setdefault(p[3], []).append('.'.join(scope + [p[4]]))
            elif line.startswith('#'):
                t = int(line[1:])
            elif line[0] in '01xz' and len(line) > 1:
                for n in ids.get(line[1:].strip(), ()):
                    sigs[n].append((t, line[0]))
            elif line[0] == 'b':
                v, i = line[1:].split()
                for n in ids.get(i, ()):
                    sigs[n].append((t, v))
    return sigs

def at_edges(trace, edges):
    """Value of a signal sampled just before each rising clock edge."""
    out, j, cur = [], 0, '0'
    for e in edges:
        while j < len(trace) and trace[j][0] < e:
            cur = trace[j][1]; j += 1
        out.append(cur)
    return out

def main():
    sigs = parse(sys.argv[1])
    clk = [n for n in sigs if n.endswith(sys.argv[2])][0]
    edges = [t for t, v in sigs[clk] if v == '1']
    units = sorted({n.rsplit('.', 1)[0] for n in sigs if n.endswith('io_out_flit_0_valid')})
    for u in units:
        g = lambda s: at_edges(sigs.get(f'{u}.{s}', []), edges)
        valid = g('io_out_flit_0_valid')
        busy = [i for i, v in enumerate(valid) if v == '1']
        if not busy:
            continue
        if len(sys.argv) > 4:
            lo = next(i for i, e in enumerate(edges) if e >= int(sys.argv[3]))
            hi = next(i for i, e in enumerate(edges) if e >= int(sys.argv[4]))
        else:
            # steady state: the longest run of cycles with no 200-cycle gap, trimmed 10% each side
            runs, s = [], busy[0]
            for a, b in zip(busy, busy[1:] + [10**12]):
                if b - a > 200:
                    runs.append((s, a)); s = b
            s, e = max(runs, key=lambda r: r[1] - r[0])
            lo, hi = s + (e - s) // 10, e - (e - s) // 10
        n = hi - lo
        if n < 100:
            continue
        head, tail = g('io_out_flit_0_bits_head'), g('io_out_flit_0_bits_tail')
        vnet, vcid = g('io_out_flit_0_bits_flow_vnet_id'), g('io_out_flit_0_bits_virt_channel_id')
        ing, egr = g('io_out_flit_0_bits_flow_ingress_node'), g('io_out_flit_0_bits_flow_egress_node')
        ingid, egrid = g('io_out_flit_0_bits_flow_ingress_node_id'), g('io_out_flit_0_bits_flow_egress_node_id')
        flows = collections.Counter()
        cnt = collections.Counter()
        for i in range(lo, hi):
            if valid[i] == '1':
                cnt[(int(vnet[i], 2), int(vcid[i], 2), 'H' if head[i] == '1' else '-', 'T' if tail[i] == '1' else '-')] += 1
                if head[i] == '1':
                    flows[(int(vnet[i], 2), int(ing[i], 2), int(ingid[i], 2), int(egr[i], 2), int(egrid[i], 2), tail[i] == '1')] += 1
        print(f'== {u.split("system.")[-1]}  window {n} cycles, {sum(cnt.values())/n:.3f} flits/cycle')
        for k, c in sorted(cnt.items()):
            print(f'   vnet {k[0]} vc {k[1]} {k[2]}{k[3]}: {c} flits ({c/n:.3f}/cycle)')
        for (vn, a, ai, b, bi, single), c in sorted(flows.items(), key=lambda x: -x[1]):
            print(f'   flow vnet {vn} node {a}.{ai} -> node {b}.{bi} {"1-flit" if single else "multi"}: {c} packets')
        free = g('io_out_vc_free')
        for v in range(32):
            if f'{u}.io_channel_status_{v}_occupied' not in sigs:
                continue
            occ = g(f'io_channel_status_{v}_occupied')
            alloc = g(f'io_allocs_{v}_alloc')
            o = sum(occ[i] == '1' for i in range(lo, hi))
            holds, start = [], None
            for i in range(lo, hi):
                if alloc[i] == '1':
                    start = i
                fv = free[i]
                if start is not None and fv not in ('x', 'z') and len(fv) and (int(fv, 2) >> v) & 1:
                    holds.append(i - start); start = None
            if o or holds:
                h = f'{sum(holds)/len(holds):.1f}' if holds else '-'
                print(f'   VC{v}: occupied {o/n:.2f} of cycles, {len(holds)} packets, alloc->free {h} cycles')

if __name__ == '__main__':
    main()
