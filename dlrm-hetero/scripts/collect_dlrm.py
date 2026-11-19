#!/usr/bin/env python3
"""Tables for a DLRM run from the BOOM console (dlrm_agent output) and the Iris uartlog.

  collect_dlrm.py --boom <uartlog> [--iris <uartlog>] --name rm1 -o results/runs/rm1
Writes <o>.json and <o>.md. Cycle units: BOOM rdcycle / Iris mcycle, both 1 GHz.
Steady state skips the first --warm batches (default 2).
"""
import argparse, json, re, statistics as st, sys

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from uartlog import clean_lines  # noqa: E402


def kv(s):
    t = s.split(); d = {}
    for i in range(len(t) - 1):
        if re.fullmatch(r"-?\d+", t[i + 1]) and not re.fullmatch(r"-?\d+", t[i]):
            d.setdefault(t[i], int(t[i + 1]))
    return d


def parse_boom(path):
    out = {"rec": {"iris": [], "local": []}, "summary": {}, "ping": [], "lines": []}
    pending = []                                 # REC lines precede their pass's SUMMARY
    for ln in clean_lines(path):
        m = re.match(r"\s*((DLRM|REC|SUMMARY|PING|OUT)\b.*)", ln)
        if not m: continue
        s = m.group(1)
        if s.startswith("DLRM"): out["lines"].append(s)
        if s.startswith("REC"):
            d = kv(s); d["batch"] = int(s.split()[1])
            lay = s.split(" layers")[1].split() if " layers" in s else []
            d["layers"] = [int(x) for x in lay]
            pending.append(d)
        elif s.startswith("SUMMARY"):
            d = kv(s); md = s.split()[2]; out["summary"][md] = d
            out["rec"][md] = pending; pending = []
        elif s.startswith("PING"):
            out["ping"].append(kv(s)["rtt"])
    return out


def parse_iris(path):
    fw = []
    for ln in clean_lines(path):
        m = re.match(r"\s*(FW op .*)", ln)
        if m:
            d = kv(m.group(1)); fw.append(d)
    return fw


def build(b, fw, warm):
    S = b["summary"].get("iris", {})
    recs = b["rec"]["iris"]
    nb = len(recs)
    ss = [r for r in recs if r["batch"] >= warm]
    batches = [f for f in fw if f.get("op") == 2]
    ssf = [f for f in batches if f.get("batch", 0) >= warm]
    t = {}
    if S:
        loop = S["loop"]; B = None
        t["batches"] = nb
        t["loop_cycles"] = loop
        t["loop_cycles_rdtime_x1000"] = S.get("rdtime", 0) * 1000
        t["boom_busy"] = S["gather"] + S["quant"] + S["post"]
        t["boom_wait"] = S["wait"] + S["drain"]
        t["boom_busy_frac"] = t["boom_busy"] / loop
        t["iris_work"] = S["iris_work"]
        t["iris_busy_frac"] = S["iris_work"] / loop
        t["per_batch_loop"] = loop / nb
        t["exact"] = S["exact"]
    def med(key, rows): return st.median([r[key] for r in rows]) if rows else None
    t["steady"] = {
        "gather": med("gather", ss), "quant": med("quant", ss), "post": med("post", ss), "wait": med("wait", ss),
        "iris_work": med("iris_work", ss), "iris_pull": med("iris_pull", ss), "iris_pull_hw": med("iris_pull_hw", ss),
        "iris_bot": med("iris_bot", ss), "iris_top": med("iris_top", ss), "iris_idle": med("iris_idle", ss),
        "iris_scrub": med("scrub", ssf) if ssf else None,
    }
    if ss:
        lay = [st.median([r["layers"][k] for r in ss]) for k in range(len(ss[0]["layers"]))]
        t["steady"]["iris_layers"] = lay
    loc = b["rec"]["local"]
    if loc:
        t["local"] = {"batches": len(loc), "gather": med("gather", loc), "quant": med("quant", loc),
                      "mlp": med("local", loc), "exact": b["summary"].get("local", {}).get("exact")}
    t["ping"] = {"all": b["ping"], "min": min(b["ping"]) if b["ping"] else None,
                 "med": st.median(b["ping"][1:]) if len(b["ping"]) > 1 else None}
    return t


def md(name, t, B):
    f = lambda v, u=1e6, n=2: "-" if v is None else f"{v / u:,.{n}f}"
    s = t["steady"]
    o = [f"# DLRM run {name}", ""]
    if "loop_cycles" in t:
        sps = B * t["batches"] / t["loop_cycles"] * 1e9
        o += [f"- {t['batches']} batches of {B}: loop {f(t['loop_cycles'])} M cycles ({f(t['per_batch_loop'])} M/batch), "
              f"{sps:,.0f} samples/s at 1 GHz; rdtime x1000 {f(t['loop_cycles_rdtime_x1000'])} M",
              f"- busy fraction: BOOM {100 * t['boom_busy_frac']:.1f}%, Iris {100 * t['iris_busy_frac']:.1f}%; outputs exact vs NumPy: {t['exact']}"]
    o += ["", "| per batch (steady median) | M cycles |", "|---|---|"]
    for k in ("gather", "quant", "post", "wait", "iris_pull", "iris_pull_hw", "iris_bot", "iris_top", "iris_work", "iris_idle", "iris_scrub"):
        o.append(f"| {k} | {f(s.get(k), 1e6, 3)} |")
    if s.get("iris_layers"): o.append(f"| iris layers | {', '.join(f(x, 1e6, 3) for x in s['iris_layers'])} |")
    if "local" in t:
        L = t["local"]
        o += ["", f"BOOM alone ({L['batches']} batches): gather {f(L['gather'])} + quant {f(L['quant'])} + MLP {f(L['mlp'])} M cycles/batch; exact {L['exact']}"]
    o += ["", f"PING RTT: min {t['ping']['min']}, median {t['ping']['med']}"]
    return "\n".join(o) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boom", required=True); ap.add_argument("--iris")
    ap.add_argument("--name", required=True); ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--warm", type=int, default=2); ap.add_argument("-o", required=True)
    a = ap.parse_args()
    b = parse_boom(a.boom); fw = parse_iris(a.iris) if a.iris else []
    t = build(b, fw, a.warm)
    json.dump({"name": a.name, "table": t, "boom": b, "iris_fw": fw}, open(a.o + ".json", "w"), indent=1)
    open(a.o + ".md", "w").write(md(a.name, t, a.batch))
    print(open(a.o + ".md").read())


if __name__ == "__main__":
    main()
