#!/usr/bin/env python3
"""Write results/claims.tsv (dlrm.* rows of CLAIMS.md) and results/dlrm.configs.txt (Table dlrm-configs).

  claims.py            run after collect_dlrm.py + dlrm_model.py (see Makefile)

- dlrm.configs: computed from the DeepRecSys configs (configs/deeprecsys/dlrm_rm{1,2,3}.json):
  table storage = tables x rows x (dim + 8 B FBGEMM rowwise scale/bias); lookups = tables x lookups per table;
  dense MACs = bottom MLP + top MLP, whose input is the "cat" interaction (bottom output + tables x dim).
- dlrm.boot_latency: +d2d_latency in the runtime configs of the final BOOM + accelerator runs (before the switch to 83).
- the rest: results/model.json "measured" (F2 steady-state medians; BOOM-alone with the faster scalar kernel).
"""
import json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.dirname(HERE)
REPO = os.path.dirname(D)
CFGS = ("rm1", "rm2", "rm3")


def config_rows():
    cols = []
    for c in CFGS:
        j = json.load(open(os.path.join(D, "configs", "deeprecsys", f"dlrm_{c}.json")))
        rows = [int(x) for x in j["arch_embedding_size"].split("-")]
        T, dim, L = len(rows), int(j["arch_sparse_feature_size"]), int(j["num_indices_per_lookup"])
        bot = [int(x) for x in j["arch_mlp_bot"].split("-")]
        top = [bot[-1] + T * dim] + [int(x) for x in j["arch_mlp_top"].split("-")]
        macs = sum(a * b for a, b in zip(bot[:-1], bot[1:])) + sum(a * b for a, b in zip(top[:-1], top[1:]))
        assert len(set(rows)) == 1
        cols.append(dict(T=T, rows=rows[0], dim=dim, storage=T * rows[0] * (dim + 8), lookups=T * L, macs=macs))

    def rows_fmt(n):
        return f"{n // 1_000_000}M" if n % 1_000_000 == 0 else f"{n // 1000}K"
    table = [
        ("Embedding tables", lambda x: str(x["T"])),
        ("Rows per table", lambda x: rows_fmt(x["rows"])),
        ("Embedding dimension", lambda x: str(x["dim"])),
        ("Table storage (int8)", lambda x: f"{x['storage'] / 1e9:.2f} GB"),
        ("Lookups per sample", lambda x: f"{x['lookups']:,}"),
        ("Dense MACs per sample", lambda x: f"{x['macs'] / 1e6:#.2g}M"),
        ("Dense MACs per lookup", lambda x: f"{x['macs'] / x['lookups']:,.0f}"),
    ]
    out = ["| | RM1 | RM2 | RM3 |"]
    for label, f in table:
        out.append(f"| {label} | " + " | ".join(f(x) for x in cols) + " |")
    return "\n".join(out) + "\n"


def boot_latency():
    vals = set()
    for c in CFGS:
        # BOOM + accelerator runs only: they switch the link from the boot latency to 83 (+d2d_latency_switch).
        # The BOOM-only runs (…loc.yaml) never use the link and run at 3072 throughout.
        s = open(os.path.join(D, "configs", "firesim", "config_runtime", f"config_runtime_iris-hetD4{c}r3.yaml")).read()
        assert "+d2d_latency_switch=" in s
        vals |= set(re.findall(r"\+d2d_latency=(\d+)", s))
    if len(vals) != 1:
        sys.exit(f"runs used different boot latencies: {vals}")
    return vals.pop()


def main():
    M = json.load(open(os.path.join(D, "results", "model.json")))["measured"]
    open(os.path.join(D, "results", "dlrm.configs.txt"), "w").write(config_rows())
    rows = [
        ("dlrm.configs", "dlrm-hetero/results/dlrm.configs.txt"),
        ("dlrm.boot_latency", boot_latency()),
        ("dlrm.speedup_max", f"{max(M[c]['speedup'] for c in CFGS):.0f}"),
        ("dlrm.speedup_rm1", f"{M['rm1']['speedup']:.1f}"),
        ("dlrm.speedup_rm2", f"{M['rm2']['speedup']:.1f}"),
        ("dlrm.rm3_layer1_m", f"{M['rm3']['layers'][0] / 1e6:.1f}"),
        ("dlrm.rm3_accel_m", f"{M['rm3']['iris_work'] / 1e6:.1f}"),
    ]
    py = sys.executable
    subprocess.run([py, os.path.join(REPO, "figures", "dlrm.py"), "--model", os.path.join(D, "results", "model.json")],
                   check=True)
    rows += [("dlrm.fig_speedup", "figures/out/dlrm-speedup.pdf"), ("dlrm.fig_breakdown", "figures/out/dlrm-breakdown.pdf")]
    with open(os.path.join(D, "results", "claims.tsv"), "w") as f:
        f.write("# dlrm-hetero: scripts/claims.py\n")
        for k, v in rows:
            f.write(f"{k}\t{v}\n")
    print(open(os.path.join(D, "results", "claims.tsv")).read(), end="")


if __name__ == "__main__":
    main()
