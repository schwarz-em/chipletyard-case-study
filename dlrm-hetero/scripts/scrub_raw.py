#!/usr/bin/env python3
"""Replace AWS resource IDs and private IPs in the FireSim manager logs under raw/ (idempotent).

Run once when importing logs. UART logs and simulation outputs contain none of these and are left untouched.
Kept: the FireSim AMI ID (public) and /home/ubuntu (the AMI's default user).
"""
import pathlib, re, sys

SUBS = [(re.compile(r"\bi-[0-9a-f]{8,17}\b"), "i-<instance>"),
        (re.compile(r"\bsg-[0-9a-f]{8,17}\b"), "sg-<group>"),
        (re.compile(r"\bsubnet-[0-9a-f]{8,17}\b"), "subnet-<subnet>"),
        (re.compile(r"\bvpc-[0-9a-f]{8,17}\b"), "vpc-<vpc>"),
        (re.compile(r"\b(?:10|172\.(?:1[6-9]|2\d|3[01])|192\.168)(?:\.\d{1,3}){2,3}\b"), "<private-ip>")]
root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent.parent / "raw")
for p in sorted(root.rglob("*")):
    if not p.is_file() or p.name == "uartlog":
        continue
    try:
        s = p.read_text()
    except UnicodeDecodeError:
        continue
    t = s
    for rx, rep in SUBS:
        t = rx.sub(rep, t)
    if t != s:
        p.write_text(t)
        print("scrubbed", p.relative_to(root))
