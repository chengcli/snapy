"""Pressure response and one-step RK3 modal phase error at fixed total wavelength.
Use python3 waves.py from the directory containing scan.py. No vertical variation.
"""

import csv

import numpy as np

from scan import stage_map, transfer


def sample(C, L, deg, name):
    k = 2 * np.pi / L
    x, y = (
        np.sin(k / 2 * np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))]))
        ** 2
    )
    T = transfer(name, x, y)
    gain = 1 + (1 - (0.7 / C) ** 2) / (1 - (0.7 / 1.8) ** 2) * (T - 1)
    step = stage_map(x, y, 0.0, 1.0, C, T)
    roots = np.linalg.eigvals(step)
    z = roots[roots.imag.argmax()]
    return (C, L, deg, name, gain, np.sqrt(gain), np.angle(z) / (C * k), abs(z))


if __name__ == "__main__":
    with open("waves.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            (
                "C",
                "length_cells",
                "degrees",
                "transfer",
                "S",
                "sqrt_S",
                "RK_phase_ratio",
                "RK_amplitude",
            )
        )
        for C in (1.5, 1.7, 1.8):
            for L in (64, 32, 24, 16, 12, 10, 8, 6):
                for deg in (0, 22.5, 45):
                    for name in ("current", "plane", "W16", "wind16", "wind32"):
                        r = sample(C, L, deg, name)
                        w.writerow(r)
                        if C == 1.8 and deg != 22.5 and name != "plane":
                            print(L, deg, name, np.round(r[4:], 6))
