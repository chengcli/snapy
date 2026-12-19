"""Compare main and filtered RK3 limits on periodic square and cubic grids.

Run with python docs/derivations/check_acoustic_filter.py (NumPy only).
Each wind component is M times the sound speed. The axis CFL is
(1+M)c dt/dx. Use frozen thermodynamics, CP5 traces and linear optimal
WENO weights. The main LMARS symbol represents the unfiltered equations,
available in FP64 on main. These are sampled stability estimates. Gravity,
walls, mesh seams, nonlinear weights, limiting and phase changes are absent.
"""

from functools import lru_cache
from itertools import combinations_with_replacement

import numpy as np

MACH = (0.0, 0.05, 0.10, 0.15)
GAMMA = 1.4
TARGET = 1.8
BASE = {2: 0.9, 3: 0.7}


@lru_cache(None)
def grid(d, n):
    # The equal-component wind permits axis permutations. Simultaneous wave
    # reversal conjugates every eigenvalue. Retain both signs of oblique waves.
    j = np.array(list(combinations_with_replacement(range(-n, n + 1), d)))
    theta = np.pi * j[j[:, 0] + j[:, -1] >= 0].T / n
    x = np.sin(theta / 2) ** 2
    k = np.sin(theta) * (1 + 2 * x / 3 + 8 * x**2 / 15)
    r = 16 * x**3 / 15  # positive-speed derivative = r + i k
    if d == 3:
        transfer = 0.10 + 0.90 * (1 - (9 / 16) * x.sum(axis=0)) ** 4
    else:
        u, v = theta

        def orbit(l, m):
            # Mean over distinct signed permutations of the offset (l,m).
            return (np.cos(l * u) * np.cos(m * v) + np.cos(m * u) * np.cos(l * v)) / 2

        transfer = (
            49
            + 30 * orbit(1, 0)
            + 17 * orbit(1, 1)
            + 29 * orbit(2, 0)
            + 18 * orbit(2, 1)
            - 15 * orbit(3, 3)
        ) / 128
    assert np.all(transfer > 0) and transfer.max() <= 1 + 1e-12
    return k, r, transfer


def ceiling(d, n, solver, mach, strength):
    """Hold the filter fixed while varying the RK3 step."""
    k, r, transfer = grid(d, n)
    adv = 1j * mach * k.sum(axis=0)
    diss = mach * r.sum(axis=0)
    lmars = solver == "lmars"
    # Variables are p'/(rho c), u'_1, ..., u'_d. In LMARS the upwind
    # enthalpy advects gamma*p' and momentum subtracts (gamma-1)*p_star.
    # This yields a nonsymmetric pressure/normal-velocity coupling.
    mat = np.zeros((k.shape[1], d + 1, d + 1), dtype=complex)
    mat[:, 0, 0] = adv + r.sum(axis=0) + (GAMMA * diss if lmars else 0)
    for j in range(d):
        diag = adv + diss + r[j] * (1 if lmars else 1 - mach)
        mat[:, j + 1, j + 1] = diag
        mat[:, 0, j + 1] = 1j * k[j] + mach * r[j] * (1 - GAMMA if lmars else 1)
        mat[:, j + 1, 0] = 1j * k[j] + (0 if lmars else mach * r[j])
    mat[:, 0, :] *= (1 + strength * (transfer - 1))[:, None]
    # The remaining entropy and composition eigenvalues are contact modes.
    modes = -np.r_[np.linalg.eigvals(mat).ravel(), adv + diss] / (1 + mach)
    lo, hi = 0.0, 3.0
    for _ in range(24):
        c = (lo + hi) / 2
        z = c * modes
        if np.abs(1 + z * (1 + z * (0.5 + z / 6))).max() <= 1 + 1e-12:
            lo = c
        else:
            hi = c
    return lo


def compare(d, n):
    base = BASE[d]
    print(f"{d}D, angles in multiples of pi/{n}, Mach components {MACH}")
    for solver in ("hllc", "lmars"):
        margins = []
        for name, a, c in (("main", 0, base), ("filtered", 1, TARGET)):
            limits = [ceiling(d, n, solver, m, a) for m in MACH]
            print(f"{solver:5} {name:8}", np.round(limits, 5))
            margins.append(min(limits) - c)
        # The configured CFL also sets the filter strength. Test intermediate
        # settings on a coarser angle grid as well as the two endpoints above.
        for c in np.linspace(base, TARGET, round(10 * (TARGET - base)) + 1)[1:-1]:
            a = (1 - (base / c) ** 2) / (1 - (base / TARGET) ** 2)
            margins.extend(ceiling(d, n // 2, solver, m, a) - c for m in MACH)
        print(f"{solver:5} minimum sampled CFL margin along ramp {min(margins):.5f}")
        assert min(margins) > 0


if __name__ == "__main__":
    compare(2, 96)
    compare(3, 40)
