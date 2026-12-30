"""Separate the near-neutral long waves from the fast growth of short modes."""

import csv
from multiprocessing import Pool

import numpy as np

import limits as lim

TOL = 1e-10


def band(C, p, case):
    rho = lim.sample(C, p, case)
    if case[0] == "full":
        # Restrict to wavelengths of at most eight cells in at least one horizontal direction.
        rho[np.maximum(abs(p[:, 0]), abs(p[:, 1])) < np.pi / 4] = 0
    return rho


def search(case):
    mode, A, _m, _solver, _name = case
    # For the discrete mesh cover every unique wave vector. Seed the
    # bisection with modes already growing near the upper bracket.
    if mode == "tile":
        p = lim.grid(case, 1)
        lo = 1.4
        hi = None
        for C in [1.4, 1.5, 1.6, 1.7, 1.8]:
            r = lim.sample(C, p, case)
            if r.max() > 1 + TOL:
                hi = C
                break
            lo = C
        if hi is None:
            return [*case, lo, None, 0, 0, 0, 1.0]
        assert lo < hi
        for _ in range(3):
            w = p[r > 1 + TOL]
            for j in range(12):
                mid = (hi + lo) / 2
                if lim.sample(mid, w, case).max() > 1 + TOL:
                    hi = mid
                else:
                    lo = mid
            rr = lim.sample(lo, p, case)
            if rr.max() <= 1 + TOL:
                break
            hi, lo, r = lo, lo - 0.01, rr
        assert rr.max() <= 1 + TOL
        cross = lim.sample(hi, p, case)
        assert cross.max() > 1 + TOL
        x, y, q = p[cross.argmax()]
        return [*case, lo, hi, x, y, q / A, cross.max()]
    vals, _ = lim.limit(case, evaluate=band, tol=TOL)
    return vals[:7] + vals[8:11] + [vals[7]]


if __name__ == "__main__":
    cases = []
    for mode, A in [("tile", 50), ("full", 50), ("full", 5), ("full", 1)]:
        for m in (
            [0, 0.1, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8] if A == 50 else [0, 0.3, 0.5, 0.8]
        ):
            for s in ["hllc", "lmars"] if m else ["hllc"]:
                for k in ["current", "wind32"]:
                    cases.append((mode, A, m, s, k))
    with Pool(3) as pool, open("crossings.csv", "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "modes",
                "aspect",
                "mach",
                "solver",
                "method",
                "last_pass",
                "first_fail",
                "tx",
                "ty",
                "tz",
                "rho_at_first_fail_or_cap",
            ]
        )
        for row in pool.imap(search, cases):
            w.writerow(row)
            f.flush()
