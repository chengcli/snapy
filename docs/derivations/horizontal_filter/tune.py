"""Search compact filters against a diagonal wind and the resting column."""

from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

import wind
from design import neutral_gains


def design_data():
    file = Path("limits.npz")
    if file.exists():
        return list(np.load(file).values())
    x, y = np.array(list(combinations_with_replacement(np.linspace(0, 1, 41), 2))).T
    tx, ty = 2 * np.arcsin(np.sqrt(x)), 2 * np.arcsin(np.sqrt(y))
    lim = neutral_gains(x, y)
    vals = [x, y, lim]
    for c, m in (
        (1.7, 0.62),
        (1.8, 0.50),
        (1.7, 0.72),
        (1.8, 0.60),
        (1.7, 0.8),
        (1.8, 0.7),
    ):
        bound = np.ones_like(x)
        for solver in ("hllc", "lmars"):
            lo, hi = np.zeros_like(x), np.ones_like(x)
            for it in range(13):
                mid = (lo + hi) * 0.5
                ok = (
                    wind.amps(tx, ty, m, 45, c, "proposed", solver, gain=mid)
                    < 1 + 1e-12
                )
                lo = np.where(ok, mid, lo)
                hi = np.where(ok, hi, mid)
            bound = np.minimum(lo, bound)
        vals.append(np.where(bound > 0.998, 1, bound))
    np.savez(file, *vals)
    return vals


def solve(x, y, lim, o, quad=False, bits=0):
    tx, ty = 2 * np.arcsin(np.sqrt(x)), 2 * np.arcsin(np.sqrt(y))
    F = np.column_stack(
        [
            0.5 * (np.cos(i * tx) * np.cos(j * ty) + np.cos(i * ty) * np.cos(j * tx))
            - 1
            for i, j in o
        ]
    )
    R = np.array([i * i + j * j for i, j in o], float)
    n = len(o)
    # match an undisturbed low frequency pressure tendency, with strong weight on resolved modes
    U = np.where(lim < 0.99, lim * 0.955, 1)
    z = lambda B: np.hstack([B, -B])
    A = np.vstack([z(F), z(-F), np.ones((1, 2 * n))])
    b = np.r_[U - 1, np.full_like(x, 0.998), 0.99]
    obj = F.T @ ((1 + 12 * (x + y)) ** -5)
    r = linprog(
        np.r_[-obj, obj],
        A_ub=A,
        b_ub=b * 2**bits,
        A_eq=z(R[None]) if quad else None,
        b_eq=[0.0] if quad else None,
        integrality=1 if bits else 0,
        options={"time_limit": 5.0},
        method="highs",
    )
    if r.x is not None:
        weights = (r.x[:n] - r.x[n:]) / 2**bits
        if bits:
            weights = np.rint(weights * 2**bits) / 2**bits
        print(
            "moment",
            round(float(R @ weights), 5),
            "orbits",
            [
                (str(i) + str(j), round(float(w * 2**bits), 6))
                for (i, j), w in zip(o, weights)
                if abs(w) > 1e-9
            ],
            flush=True,
        )
        return weights
    print("infeasible", flush=True)


if __name__ == "__main__":
    x, y, rest, *windlim = design_data()
    for ab in (0, 2, 4):
        cap = np.minimum.reduce([rest, *windlim[ab : ab + 2]])
        print("Case", ab, cap.min(), flush=True)
        for quad in [True, False]:
            for o in [
                [(1, 0), (2, 0), (2, 2), (3, 3)],
                [(1, 0), (1, 1), (2, 0), (3, 3)],
                [(1, 0), (1, 1), (2, 0), (2, 2), (3, 3)],
                [(1, 0), (1, 1), (2, 0), (2, 2), (3, 0), (3, 3)],
                [(i, j) for i in range(1, 4) for j in range(i + 1)],
            ]:
                solve(x, y, cap, o, quad)
