"""Uniform dry zero-gravity stability and pressure accuracy of a 3D VIC filter.

Run OPENBLAS_NUM_THREADS=1 python3 scan.py, about two minutes. NumPy only.
The solid-angle scan is a sample, not a stability guarantee. The [0,1] bound
is proved here only for the unlimited W16 pressure transfer by Bernstein
subdivision, not for its full RK, donor-limited or geometric extensions.
"""

import csv
from fractions import Fraction
from itertools import combinations_with_replacement
from math import comb

import numpy as np

PI = np.pi


def transfer(name, x, y):
    """Here x=sin(theta_x/2)^2 and y=sin(theta_y/2)^2."""
    a, b = 1 - 2 * x, 1 - 2 * y
    c, d = 2 * a * a - 1, 2 * b * b - 1
    e, f = 4 * a**3 - 3 * a, 4 * b**3 - 3 * b
    if name == "current":
        return 0.1 + 0.9 * (1 - 9 / 16 * (x + y)) ** 4
    if name == "plane":
        return (
            49
            + 15 * (a + b)
            + 17 * a * b
            + 14.5 * (c + d)
            + 9 * (c * b + d * a)
            - 15 * e * f
        ) / 128
    if name == "W16":
        return (108 + 40 * (a + b) + 40.5 * (c + d) + 17 * c * d - 30 * e * f) / 256
    if name == "wind16":
        return (96 + 38.5 * (a + b) + 41 * (c + d) + 20 * c * d - 19 * e * f) / 256
    if name == "wind32":
        return (
            91
            + 39.5 * (a + b)
            + 39.5 * (c + d)
            + 25.5 * (c * b + d * a)
            - 4 * (e + f)
            - 7 * (e * d + f * c)
            - 22 * e * f
        ) / 256
    if name == "W20":
        return (
            103 + 40 * (a + b) + 53 * a * b + 26.5 * (c + d) + 20 * c * d - 31 * e * f
        ) / 256
    if name == "W24":
        return (
            74
            + 35.5 * (a + b)
            + 40 * a * b
            + 25.5 * (c + d)
            + 27.5 * (c * b + d * a)
            - 35 * e * f
        ) / 256
    raise ValueError(name)


def certify_W16():
    """Exact control net certificate using the bivariate Bernstein convex hull.
    T >= 1/400 and T <= 1 on [0,1]^2; 0<=a<=1 also bounds 1+a(T-1).
    """
    I, A, B, C = np.array(
        [[1, 0, 0, 0], [1, -2, 0, 0], [1, -8, 8, 0], [1, -18, 48, -32]], dtype=object
    )

    def outer(x, y):
        return np.outer(x, y)

    mon = (
        216 * outer(I, I)
        + 80 * (outer(I, A) + outer(A, I))
        + 81 * (outer(I, B) + outer(B, I))
        + 34 * outer(B, B)
        - 60 * outer(C, C)
    ) * Fraction(1, 512)
    bern = np.array(
        [[Fraction(comb(i, j), comb(3, j)) for j in range(4)] for i in range(4)]
    )
    split = np.array([[Fraction(comb(i, j), 2**i) for j in range(4)] for i in range(4)])
    stack = [(bern @ mon @ bern.T, 0)]
    n = 0
    maxdepth = 0
    while stack:
        net, depth = stack.pop()
        if np.min(net) >= Fraction(1, 400) and np.max(net) <= 1:
            n += 1
            maxdepth = max(depth, maxdepth)
            continue
        assert depth < 20
        for left in (split, split[::-1, ::-1]):
            for right in (split, split[::-1, ::-1]):
                stack.append((left @ net @ right.T, depth + 1))
    print(f"W16 Bernstein proof covers [0,1]^2 using {n} leaves at depth {maxdepth}.")
    print("W16 (x^2+y^2) and xy coefficients", mon[2, 0], mon[1, 1])


def symbol(a):
    return 2 * np.sqrt(a * (1 - a)) * (1 + 2 * a / 3 + 8 * a**2 / 15), 16 * a**3 / 15


def stage_map(x, y, v, aspect, cfl, T, second=True, frac=1.0):
    """Adaptation of docs/derivations/check_acoustic_filter.py::vic_step.

    State (p'/(rho*c), i*w, i*u, i*v_h). First angle vertical. Coordinates
    x,y,v are squared half-angle sines. aspect = horizontal/vertical spacing.
    The inverse column operator V acts as the identity on horizontal momenta.
    The second solve tests X + V(F(X)-X) for the PR #480 order. Setting
    second=False tests F(X) for the pre-#480 order. Constant background,
    linear pressure projection, CP5, resting momentum cap, no clipping.
    """
    x, y, v, aspect, cfl, T = np.broadcast_arrays(x, y, v, aspect, cfl, T)
    shape = x.shape + (4, 4)
    kx, sx = symbol(x)
    ky, sy = symbol(y)
    kz, sz = symbol(v)
    kz *= aspect
    sz *= aspect
    beta = np.minimum(1, 1.2 / cfl)
    op = np.zeros(shape)
    op[..., 0, 0] = sx + sy + sz
    op[..., 1, 1] = sz
    op[..., 2, 2] = beta * sx
    op[..., 3, 3] = beta * sy
    for j, k in enumerate((kz, kx, ky), 1):
        op[..., j, 0] = -k
        op[..., 0, j] = k
    strength = np.maximum(0, 1 - (0.7 / cfl) ** 2) / (1 - (0.7 / 1.8) ** 2)
    F = strength * (T - 1)
    eye = np.eye(4)
    step = eye
    dt = cfl * frac
    for b in (1.0, 0.25, 2 / 3):
        va = 1 + 2 * v * b * dt * aspect
        vb = 2 * np.sqrt(v * (1 - v)) * b * dt * aspect
        den = va * va + vb * vb
        v0, v1 = va / den, vb / den
        X = -dt[..., None, None] * op
        X[..., 0, :], X[..., 1, :] = (
            v0[..., None] * X[..., 0, :] - v1[..., None] * X[..., 1, :],
            v1[..., None] * X[..., 0, :] + v0[..., None] * X[..., 1, :],
        )
        delta = F[..., None] * X[..., 0, :]
        if second:
            X[..., 0, :] += v0[..., None] * delta
            X[..., 1, :] += v1[..., None] * delta
        else:
            X[..., 0, :] += delta
        step = (1 - b) * eye + b * ((eye + X) @ step)
    return step


def scan(name, second, mode, cases):
    # Include fine vertical sampling at fixed theta_z*aspect. The important
    # eigenmode on thin grids is lost if the vertical angle grid is too coarse.
    if mode == "fine":
        n = 60
        cfg = [(1.7, 1.0), (1.8, 1.0)]
        asp = (1, 10, 20, 50, 100, 10000)
    elif mode == "ramp":
        n = 18
        cfg = [
            (c, 1.0)
            for c in (
                0.7,
                0.8,
                0.9,
                1,
                1.1,
                1.2,
                1.3,
                1.35,
                1.4,
                1.5,
                1.6,
                1.65,
                1.7,
                1.75,
                1.8,
            )
        ]
        cfg += [
            (c, f)
            for c in (1.35, 1.5, 1.7, 1.8)
            for f in (0.125, 0.25, 0.5, 2 / 3, 0.75, 0.9, 0.95)
        ]
        asp = (0.1, 0.5, 1, 2, 5, 10, 20, 30, 50, 100, 10000)
    else:
        raise ValueError(mode)
    xy = np.array(list(combinations_with_replacement(np.linspace(0, PI, n + 1), 2)))
    x, y = np.sin(xy.T / 2) ** 2
    T = transfer(name, x, y)
    rec = []
    for C, f in cfg:
        for A in asp:
            if mode == "fine":
                z = np.unique(
                    np.r_[np.linspace(0, PI, 17), np.arange(0.0, 4.001, 0.08) / A]
                )
            else:
                z = np.unique(
                    np.r_[
                        np.linspace(0, PI, 13),
                        np.geomspace(0.001, 0.1, 5),
                        np.arange(0.25, 4.001, 0.25) / A,
                    ]
                )
            z = z[z <= PI]
            v = np.sin(z / 2) ** 2
            step = stage_map(x[:, None], y[:, None], v, A, C, T[:, None], second, f)
            radii = abs(np.linalg.eigvals(step)).max(axis=-1)
            i, j = np.unravel_index(radii.argmax(), radii.shape)
            rec.append(
                [
                    name,
                    int(second),
                    mode,
                    A,
                    C,
                    f,
                    len(x) * len(z),
                    radii[i, j],
                    *xy[i],
                    z[j],
                ]
            )
    cases.extend(rec)
    for C in sorted({r[4] for r in rec}) if mode == "fine" else [None]:
        rows = [r for r in rec if C is None or C == r[4]]
        worst = max(rows, key=lambda r: r[7])
        print(
            name,
            "second",
            second,
            mode,
            "C",
            C,
            "n",
            sum(r[6] for r in rows),
            "rho",
            worst[7],
            "worst",
            worst[3:6],
            worst[8:],
            flush=True,
        )


if __name__ == "__main__":
    certify_W16()
    cases = []
    for name in ("W16", "current", "plane"):
        scan(name, True, "fine", cases)
    scan("W16", True, "ramp", cases)
    scan("W16", False, "ramp", cases)
    with open("scan.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            (
                "name",
                "second",
                "grid",
                "aspect",
                "C",
                "frac",
                "count",
                "rho",
                "tx",
                "ty",
                "tz",
            )
        )
        w.writerows(cases)
