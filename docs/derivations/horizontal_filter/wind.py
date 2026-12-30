"""Uniform horizontal wind. Horizontal modes are an invariant subset of both VIC orders.
HLLC or LMARS, optimal CP5/linear WENO symbols. No gravity or vertical shear.
Angle of velocity is measured from x. Mach denotes total speed divided by c.
"""

import csv

import numpy as np

from scan import transfer


def symbol(t):
    x = np.sin(t / 2) ** 2
    return np.sin(t) * (1 + 2 * x / 3 + 8 * x * x / 15), 16 * x**3 / 15


def amps(tx, ty, mach, ang, cfl, method, solver="hllc", *, gain=None):
    """Build the p/(rho c),u,v symbol following check_acoustic_filter.py.
    At uniform subsonic speed the HLLC factor sm on the contact is 1-|M_d|.
    The pressure-work correction cancels in the linearized pressure row.
    """
    tx, ty = np.broadcast_arrays(tx, ty)
    u, v = np.round(
        mach * np.array([np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))]), 14
    )
    assert min(u, v) >= 0 and max(u, v) <= 1
    dt = cfl / (1 + max(u, v))
    kx, sx = symbol(tx)
    ky, sy = symbol(ty)
    adv = 1j * (u * kx + v * ky)
    diss = u * sx + v * sy
    T = (
        gain
        if gain is not None
        else transfer(method, np.sin(tx / 2) ** 2, np.sin(ty / 2) ** 2)
    )
    S = 1 + max(0, 1 - (0.7 / cfl) ** 2) / (1 - (0.7 / 1.8) ** 2) * (T - 1)
    mat = np.zeros(tx.shape + (3, 3), complex)
    lmars = solver == "lmars"
    mat[..., 0, 0] = adv + sx + sy + (1.4 * diss if lmars else 0.0)
    for i, (k, r, m) in enumerate([(kx, sx, u), (ky, sy, v)], 1):
        beta = 1 - (1 - min(1, 1.2 / cfl)) * np.clip(2 - 20 * m, 0.0, 1.0)
        mat[..., i, i] = adv + diss + beta * r * (1 if lmars else 1 - m)
        mat[..., 0, i] = 1j * k + m * r * (-0.4 if lmars else 1)
        mat[..., i, 0] = 1j * k + (0 if lmars else m * r)
    mat[..., 0, :] *= S[..., None]

    def rk(x):
        z = -dt * x
        return abs(1 + z * (1 + z * (0.5 + z / 6)))

    return np.maximum(rk(np.linalg.eigvals(mat)).max(axis=-1), rk(adv + diss))


if __name__ == "__main__":
    x = np.linspace(0, np.pi, 81)[:, None]
    y = np.linspace(-np.pi, np.pi, 161)[None, :]
    with open("wind.csv", "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(
            [
                "solver",
                "speed_over_c",
                "degrees",
                "CFL",
                "method",
                "peak",
                "theta_x",
                "theta_y",
                "gain_pi2_pi2",
            ]
        )
        for solver in ("hllc", "lmars"):
            for C in [1.5, 1.7, 1.8]:
                for speed in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
                    for a in (0, 22.5, 45):
                        for method in ("current", "W16", "wind16", "wind32"):
                            r = amps(x, y, speed, a, C, method, solver)
                            i, j = np.unravel_index(r.argmax(), r.shape)
                            w.writerow(
                                [
                                    solver,
                                    speed,
                                    a,
                                    C,
                                    method,
                                    r[i, j],
                                    x[i, 0],
                                    y[0, j],
                                    r[40, 120],
                                ]
                            )
                            if a == 45 and solver == "hllc" and C == 1.7:
                                print(
                                    speed,
                                    method,
                                    round(r[i, j], 6),
                                    round(r[40, 120], 6),
                                    flush=True,
                                )
