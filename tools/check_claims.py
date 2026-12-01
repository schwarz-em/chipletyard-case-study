#!/usr/bin/env python3
"""Compare every claim in CLAIMS.md with the value the scripts regenerated.

Producers write `<ID>\t<value>` lines to <dir>/results/claims.tsv (any directory in the repository).
- Scalar rows: the value must equal CLAIMS.md's Value column as a string (same precision as the paper).
- "(table)" rows: the value is a path (relative to the repository root) to a regenerated text table, which
  must equal expected/<ID>.txt, the table as printed in the paper.
- "(figure)" rows: the value is a path to the regenerated figure, which must exist and be non-empty.
- Rows whose Source is "config" or "cited" are listed but not checked.
Exit status 1 if any checked row is missing or differs.
"""
import pathlib, re, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def claims():
    rows = []
    for ln in (ROOT / "CLAIMS.md").read_text().splitlines():
        c = [x.strip().replace("\\|", "|") for x in re.split(r"(?<!\\)\|", ln.strip().strip("|"))]
        if len(c) == 5 and c[0] != "ID" and re.fullmatch(r"[A-Za-z0-9_.]+", c[0]):
            rows.append(dict(id=c[0], where=c[1], value=c[3], source=c[4]))
    return rows


def produced():
    got = {}
    for f in sorted(ROOT.glob("**/results/claims.tsv")):
        for ln in f.read_text().splitlines():
            if ln.strip() and not ln.startswith("#"):
                k, v = ln.split("\t", 1)
                if k in got and got[k][0] != v:
                    sys.exit(f"{k}: two producers disagree ({got[k][1]}: {got[k][0]!r}, {f}: {v!r})")
                got[k] = (v, f.relative_to(ROOT))
    return got


def main():
    got, bad, n = produced(), 0, 0
    for r in claims():
        if r["source"] in ("config", "cited"):
            print(f"  --    {r['id']:<34} {r['value']}  ({r['source']})")
            continue
        n += 1
        if r["id"] not in got:
            print(f"  MISS  {r['id']:<34} expected {r['value']}"); bad += 1; continue
        v, src = got[r["id"]]
        if r["value"] == "(table)":
            exp = ROOT / "expected" / f"{r['id']}.txt"
            ok = exp.exists() and (ROOT / v).exists() and (ROOT / v).read_text().strip() == exp.read_text().strip()
            msg = f"{v} vs {exp.relative_to(ROOT)}"
        elif r["value"] == "(figure)":
            ok = (ROOT / v).exists() and (ROOT / v).stat().st_size > 0
            msg = v
        else:
            ok = v == r["value"]
            msg = f"{v}" + ("" if ok else f" (paper: {r['value']})")
        print(f"  {'ok  ' if ok else 'FAIL'}  {r['id']:<34} {msg}   [{src}]")
        bad += not ok
    extra = sorted(set(got) - {r["id"] for r in claims()})
    for k in extra:
        print(f"  ??    {k:<34} produced by {got[k][1]} but not in CLAIMS.md")
    print(f"\n{n - bad}/{n} checked claims reproduce" + (f"; {len(extra)} unlisted" if extra else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
