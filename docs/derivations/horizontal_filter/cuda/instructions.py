"""Static instruction counts for the old wide kernel and its replacements."""

import csv
import re
from collections import Counter
from pathlib import Path

with open("instructions.csv", "w") as f:
    out = csv.writer(f, lineterminator="\n")
    out.writerow(
        ["kernel", "bits", "rows", "loads", "adds", "muls", "fmas", "results_per_cell"]
    )
    for s in Path("asm.txt").read_text().split("Function : ")[1:]:
        sym = s.splitlines()[0]
        m = re.search(r"(gather|convolve)ILi(\d+)E([fd])", sym)
        if not m:
            continue
        func = m[1]
        k = int(m[2])
        p = "D" if m[3] == "d" else "F"
        rows = k if func == "convolve" else 1
        method = (
            {1: "fold", 2: "wind32"}
            if func == "gather"
            else {1: "sparse", 2: "roll2", 4: "roll4"}
        )[k]
        op = Counter(re.findall(r"/\*\w+\*/\s+(?:@!?P[0-9]+\s+)?([A-Z0-9]+)[ .]", s))
        ar = [op[p + t] for t in ("ADD", "MUL", "FMA")]
        out.writerow(
            [method, 64 if p == "D" else 32, rows, op["LDG"], *ar, sum(ar) / rows]
        )
