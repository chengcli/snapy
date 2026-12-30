"""Real-space linear acoustic pulse with analytic periodic solution.
Horizontal, uniform, c=1, rho=1, dx=dy=1. Independent 2D periodic test.
"""

import csv

import numpy as np

from scan import transfer


def avg(f, n, axis):
    return (np.roll(f, n, axis) + np.roll(f, -n, axis)) / 2


def lap(f, axis):
    return 2 * (avg(f, 1, axis) - f)


def divergence(f, axis):
    return sum(
        w * (np.roll(f, -n, axis) - np.roll(f, n, axis))
        for n, w in enumerate([0, 0.75, -0.15, 1 / 60])
        if n
    )


def diss(f, axis):
    for _ in range(3):
        f = -lap(f, axis)
    return f / 60


def G(f, i):
    j = 1 - i
    D2 = 2 * (f + avg(f, 1, i))
    D3 = 3 * f + 4 * avg(f, 1, i) + 2 * avg(f, 2, i)
    E21 = D2 + avg(D2, 1, j) + f + avg(f, 2, j)
    E32 = D3 + avg(D3, 2, j) + D2 + avg(D2, 3, j)
    return (
        79 * f + 79 * D2 + 25.5 * E21 - 8 * D3 - 7 * E32 - 22 * (D3 + avg(D3, 3, j))
    ) / 1024


def filter_delta(f, name):
    if name == "current":
        g = f
        for _ in range(3):
            g = f + (g + 9 / 64 * (lap(g, 0) + lap(g, 1)))
        return 0.9 * 9 / 64 * (lap(g, 0) + lap(g, 1))
    if name == "wind32":
        return lap(G(f, 0), 0) + lap(G(f, 1), 1)
    if name == "plane":
        return (
            49 * f
            + 15 * (avg(f, 1, 0) + avg(f, 1, 1))
            + 17 * avg(avg(f, 1, 0), 1, 1)
            + 14.5 * (avg(f, 2, 0) + avg(f, 2, 1))
            + 9 * (avg(avg(f, 2, 0), 1, 1) + avg(avg(f, 2, 1), 1, 0))
            - 15 * avg(avg(f, 3, 0), 3, 1)
        ) / 128 - f
    raise ValueError(name)


def step(q, C, name):
    b = min(1.0, 1.2 / C)
    ramp = max(0.0, 1 - (0.7 / C) ** 2) / (1 - (0.7 / 1.8) ** 2)
    out = q
    for w in (1.0, 0.25, 2 / 3):
        p, u, v = out
        dp = -C * (diss(p, 0) + diss(p, 1) + divergence(u, 0) + divergence(v, 1))
        dp += ramp * filter_delta(dp, name)
        du = -C * (divergence(p, 0) + b * diss(u, 0))
        dv = -C * (divergence(p, 1) + b * diss(v, 1))
        out = (1 - w) * q + w * (out + np.array([dp, du, dv]))
    return out


if __name__ == "__main__":
    n = 160
    s = np.arange(n) - n // 2
    k = 2 * np.pi * np.fft.fftfreq(n)
    r = np.hypot(k[:, None], k[None, :])
    test = np.random.default_rng(876).normal(size=(n, n))
    names = ("current", "plane", "wind32")
    for name in names:
        x = np.sin(k / 2) ** 2
        F = transfer(name, x[:, None], x[None, :])
        err = np.max(
            abs(np.fft.ifft2(np.fft.fft2(test) * (F - 1)) - filter_delta(test, name))
        )
        print(name, "stencil/FFT max abs error", err)
        assert err < 1e-13
    with open("pulse.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "cfl",
                "sigma",
                "steps",
                "method",
                "rel_p",
                "rel_state",
                "max_amp",
                "reference_amp",
                "energy_ratio",
            ]
        )
        for C in (1.7, 1.8):
            for sigma in (3.0, 6.0):
                p0 = np.exp(-0.5 * (s[:, None] ** 2 + s[None, :] ** 2) / sigma**2)
                q0 = np.array([p0, p0 * 0, p0 * 0])
                p = np.fft.fft2(p0)
                for name in names:
                    sol = q0
                    for j in range(1, 31):
                        sol = step(sol, C, name)
                        if j not in (10, 20, 30):
                            continue
                        t = j * C
                        uk = -1j * t * np.sinc(r * t / np.pi) * p
                        ref = np.fft.ifft2(
                            [np.cos(r * t) * p, k[:, None] * uk, k[None, :] * uk]
                        ).real
                        err = np.linalg.norm(sol - ref) / np.linalg.norm(ref)
                        ep = np.linalg.norm(sol[0] - ref[0]) / np.linalg.norm(ref[0])
                        eratio = np.sum(sol**2) / np.sum(q0**2)
                        writer.writerow(
                            [
                                C,
                                sigma,
                                j,
                                name,
                                ep,
                                err,
                                abs(sol[0]).max(),
                                abs(ref[0]).max(),
                                eratio,
                            ]
                        )
                        if j == 30:
                            print(
                                C,
                                sigma,
                                name,
                                *(f"{v:.5g}" for v in (ep, err, eratio)),
                            )
