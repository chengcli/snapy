import csv
from collections import Counter, defaultdict
from statistics import median


def read(path):
    with open(path) as f:
        yield from csv.DictReader(f)


parts = ["whole", "project", "smooth", "gather", "copy", "halo", "ghost", "pairs"]
trials = defaultdict(lambda: defaultdict(Counter))
for r in read("trace.csv"):
    key = (int(r["n"]), int(r["bits"]), int(r["wet"]), r["method"])
    trials[key][int(r["trial"])][r["part"]] += float(r["us"])
assert len(trials) == 88
with open("summary.csv", "w") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["n", "bits", "wet", "method"] + parts)
    for key, steps in trials.items():
        assert len(steps) == 23
        row = [round(median(s[part] for s in steps.values()), 3) for part in parts]
        writer.writerow([*key, *row])
lib = defaultdict(list)
for r in read("library.csv"):
    lib[r["n"], r["bits"], r["layout"]].append(
        (float(r["us"]), float(r["relative_l2"]))
    )
assert len(lib) == 8
with open("library_summary.csv", "w") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["n", "bits", "layout", "us", "relative_l2"])
    for key, t in sorted(lib.items()):
        assert len(t) == 23
        writer.writerow([*key, round(median(x for x, e in t), 3), max(e for x, e in t)])
with open("resources.txt") as resources:
    diagnostics = list(csv.reader(resources))
with open("checks.csv", "w") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(
        [
            "n",
            "bits",
            "wet",
            "method",
            "max_rel_l2",
            "conservation",
            "ghost_matches_exchanged",
        ]
    )
    rows = [r[1:] for r in diagnostics if r[0] == "check"]
    assert len(rows) == 88
    writer.writerows(rows)
    assert all(r[-1] == "1" for r in rows if r[3].endswith("ghost"))
with open("tiles.csv", "w") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["n", "bits", "wet", "compared", "different_bits_or_values"])
    rows = [r[1:] for r in diagnostics if r[0] == "tiles"]
    assert len(rows) == 8 and all(int(r[-1]) == 0 for r in rows)
    writer.writerows(rows)
