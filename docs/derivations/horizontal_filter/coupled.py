"""Dry constant-state VIC with uniform horizontal wind, pressure response only x,y.
Vary vertical wavelength through explicit and implicit column operators. No gravity.
"""

import csv

import numpy as np

from scan import stage_map, transfer
from wind import amps, symbol


def radius(tx, ty, tz, A, m, deg, C, name, solver):
    tx, ty, tz = np.broadcast_arrays(tx, ty, tz)
    kx, sx = symbol(tx)
    ky, sy = symbol(ty)
    kz, sz = symbol(tz)
    kz *= A
    sz *= A
    u, v = np.round(
        m * np.array([np.cos(deg * np.pi / 180), np.sin(deg * np.pi / 180)]), 14
    )
    adv = 1j * (kx * u + ky * v)
    diss = sx * u + sy * v
    op = np.zeros(tx.shape + (4, 4), complex)
    lmars = solver == "lmars"
    op[..., 0, 0] = adv + sx + sy + sz + (1.4 * diss if lmars else 0)
    op[..., 1, 1] = adv + diss + sz
    op[..., 0, 1] = op[..., 1, 0] = 1j * kz
    for i, (k, r, mj) in enumerate([(kx, sx, u), (ky, sy, v)], 2):
        beta = 1 - (1 - min(1, 1.2 / C)) * np.clip(2 - 20 * mj, 0, 1)
        op[..., i, i] = adv + diss + beta * r * (1 if lmars else 1 - mj)
        op[..., 0, i] = 1j * k + (-0.4 if lmars else 1) * mj * r
        op[..., i, 0] = 1j * k + (0 if lmars else mj * r)
    F = (
        max(0, 1 - (0.7 / C) ** 2)
        / (1 - (0.7 / 1.8) ** 2)
        * (transfer(name, np.sin(tx / 2) ** 2, np.sin(ty / 2) ** 2) - 1)
    )
    I = np.eye(4)
    M = I
    dt = C / (1 + max(u, v))
    for b in (1, 0.25, 2 / 3):
        a = 1 + b * dt * A * (1 - np.cos(tz))
        e = b * dt * A * np.sin(tz)
        p = (a / (a * a + e * e))[..., None]
        q = (-1j * e / (a * a + e * e))[..., None]
        U = -dt * op
        U[..., 0, :], U[..., 1, :] = (
            p * U[..., 0, :] + q * U[..., 1, :],
            p * U[..., 1, :] + q * U[..., 0, :],
        )
        delta = F[..., None] * U[..., 0, :]
        U[..., 0, :] += p * delta
        U[..., 1, :] += q * delta
        M = (1 - b) * I + b * (I + U) @ M
    return np.max(abs(np.linalg.eigvals(M)), axis=-1)


def validate():
    x = np.linspace(0, 3, 100)
    y = np.sin(3 * x)
    z = np.sin(0.4 * x)
    for name in ["current", "wind32"]:
        for solver in ["lmars", "hllc"]:
            a = radius(x, y, 0, 50, 0.8, 45, 1.7, name, solver)
            b = amps(x, y, 0.8, 45, 1.7, name, solver)
            np.testing.assert_allclose(a, b, atol=2e-12, rtol=0)
            a = radius(x, y, z, 50, 0, 0, 1.7, name, solver)
            r, s, v = np.sin(np.array([x, y, z]) / 2) ** 2
            M = stage_map(r, s, v, 50, 1.7, transfer(name, r, s))
            b = np.max(abs(np.linalg.eigvals(M)), axis=-1)
            np.testing.assert_allclose(a, b, atol=2e-12, rtol=0)


if __name__ == "__main__":
    validate()
    with open("coupled.csv", "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(
            ["C", "solver", "A", "M", "wind_deg", "name", "peak", "tx", "ty", "tz"]
        )
        for C in (1.7, 1.8):
            for solver in ("hllc", "lmars"):
                for A in [50, 1, 20]:
                    tx = np.linspace(0, np.pi, 19)[:, None, None]
                    ty = np.linspace(-np.pi, np.pi, 37)[None, :, None]
                    tz = np.unique(
                        np.r_[np.arange(0, 4.01, 0.25) / A, np.linspace(0, np.pi, 8)]
                    )
                    tz = tz[tz <= np.pi]
                    for m, a in [
                        (0.1, 45),
                        (0.3, 45),
                        (0.4, 45),
                        (0.5, 45),
                        (0.6, 45),
                        (0.7, 45),
                        (0.8, 45),
                        (0.8, 0),
                        (0.8, 22.5),
                    ]:
                        for name in ("current", "wind32"):
                            r = radius(tx, ty, tz, A, m, a, C, name, solver)
                            i, j, k = np.unravel_index(r.argmax(), r.shape)
                            w.writerow(
                                [
                                    C,
                                    solver,
                                    A,
                                    m,
                                    a,
                                    name,
                                    r[i, j, k],
                                    tx[i, 0, 0],
                                    ty[0, j, 0],
                                    tz[k],
                                ]
                            )
                    fp.flush()
                    print(C, solver, A, flush=True)
