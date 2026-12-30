"""Reproduce the W16 search. Run OPENBLAS_NUM_THREADS=1 python3 design.py.

The objective maximizes a fractional margin below sampled neutral gains
at CFL 1.8 for a dry resting grid. This search chooses an inexpensive
sparse family, not a global optimum. It assumes the sampled low-gain
stability branch is an interval. Independent checks are made by scan.py.
"""

from itertools import combinations_with_replacement

import numpy as np
from scipy.optimize import linprog

from scan import stage_map


def neutral_gains(x, y):
    # Conservative orientation sample in the thin-column regime.
    aspect = 500.0
    cfl = 1.8
    z = np.r_[
        0,
        0.1,
        0.3,
        0.5,
        0.7,
        0.9,
        np.arange(1, 3.5, 0.125),
        3.5,
        4,
        5,
        6,
        8,
        10,
        15,
        20,
        30,
    ]
    v = np.sin(z / (2 * aspect)) ** 2
    lo, hi = np.zeros_like(x), np.ones_like(x)
    for _ in range(11):
        gain = (lo + hi) / 2
        matrix = stage_map(x[:, None], y[:, None], v, aspect, cfl, gain[:, None])
        ok = abs(np.linalg.eigvals(matrix)).max(axis=(1, 2)) <= 1 + 1e-12
        lo[ok] = gain[ok]
        hi[~ok] = gain[~ok]
    return lo


def search():
    x, y = np.array(list(combinations_with_replacement(np.linspace(0, 1, 41), 2))).T
    T = neutral_gains(x, y)
    a, b = 1 - 2 * x, 1 - 2 * y
    c, d = 2 * a * a - 1, 2 * b * b - 1
    e, f = 4 * a**3 - 3 * a, 4 * b**3 - 3 * b
    # Transfer=1+F@w/256. Integer w are orbit totals for 10,20,22,33.
    F = np.stack([0.5 * (a + b), 0.5 * (c + d), c * d, e * f], axis=1) - 1
    # Maximize margin m where T < .99 and bound the transfer elsewhere.
    # Constant preservation is implicit. Cancel the radial second moment
    # exactly and cap the sum of absolute signed orbit weights below 1.
    den = 256
    tight = T < 0.99
    A = np.vstack(
        [np.c_[F, np.where(tight, T * den, 0.0)], np.c_[-F, 0 * T], [1, 1, 1, -1, 0]]
    )
    h = np.r_[np.where(tight, T - 1, 0.0), np.full_like(x, 0.998), 0.985] * den
    bounds = [(0, den)] * 3 + [(-den, 0), (0, 1)]
    res = linprog(
        [0, 0, 0, 0, -1.0],
        A_ub=A,
        b_ub=h,
        A_eq=[[1, 4, 8, 18, 0]],
        b_eq=[0],
        bounds=bounds,
        integrality=[1, 1, 1, 1, 0],
        method="highs",
    )
    assert res.success, res.message
    w = np.rint(res.x[:4]).astype(int)
    print("W16: I, A10, A20, A22, A33 numerators over 256:", den - w.sum(), *w)
    print("LP margin at constrained design points:", res.x[4])
    print(
        "T at diagonal 3-cell wave, largest accepted sampled gain:",
        (1 + F @ w / den)[(x == 0.75) & (y == 0.75)],
        T[(x == 0.75) & (y == 0.75)],
    )
    return w


if __name__ == "__main__":
    search()
