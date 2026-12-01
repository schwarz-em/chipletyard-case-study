"""Read a BOOM uartlog (or plain agent output) and undo console interleaving.

FireSim's D2D driver prints "[D2D ...]" lines to the same stream as the console, and
one can land in the middle of an agent line: "PING 3 rtt 1[D2D ...]\\n0034 send ...".
We drop driver text and rejoin the agent line around it.
"""


def clean_lines(path):
    out, carry = [], ""
    for raw in open(path, errors="replace"):
        ln = raw.rstrip("\r\n").replace("\r", "")
        i = ln.find("[D2D")
        if i == 0:
            continue                      # whole driver line; keep any carry for the next line
        if i > 0:
            carry += ln[:i]               # agent text before the spliced driver line
            continue
        out.append(carry + ln)
        carry = ""
    if carry:
        out.append(carry)
    return out
