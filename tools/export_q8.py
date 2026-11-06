#!/usr/bin/env python3
"""Export a llama2.c .pt checkpoint to v2 (Q8_0) with an explicit group size.

Usage: export_q8.py <checkpoint .pt> <out .bin> <group_size>

Calls upstream export.py's load_checkpoint() and version2_export() unchanged.
Upstream's CLI always starts from group_size=64 and backs off only until it
divides `dim`, so a hidden_dim that is not a multiple (stories42M: 1376) is
exported with partial groups that runq.c then mishandles. This wrapper refuses
any group size that does not divide both dim and hidden_dim.
"""
import os
import sys

UPSTREAM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "llama2.c")
sys.path.insert(0, os.path.abspath(UPSTREAM))
import export  # noqa: E402  (upstream export.py)


def main():
    ckpt, out, gs = sys.argv[1], sys.argv[2], int(sys.argv[3])
    model = export.load_checkpoint(ckpt)
    p = model.params
    for name, n in (("dim", p.dim), ("hidden_dim", model.layers[0].feed_forward.w1.weight.shape[0])):
        if n % gs:
            sys.exit(f"group_size={gs} does not divide {name}={n}")
    export.version2_export(model, out, group_size=gs)


if __name__ == "__main__":
    main()
