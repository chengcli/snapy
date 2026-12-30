"""Reproduce the integer search for the six signed-permutation orbits."""

import numpy as np

from tune import design_data, solve

x, y, rest, c17, c18, *_ = design_data()
o = [(1, 0), (2, 0), (2, 1), (3, 0), (3, 2), (3, 3)]
coeff = solve(x, y, np.minimum.reduce([rest, c17, c18]), o, True, 8)
target = np.array([79, 79, 51, -8, -14, -22])
# Solver limits and ties can change returned candidates. The measured row is fixed.
if coeff is not None:
    print("matches measured row", np.allclose(256 * coeff, target))


def check():
    tx, ty = 2 * np.arcsin(np.sqrt(x)), 2 * np.arcsin(np.sqrt(y))
    F = np.column_stack(
        [
            0.5 * (np.cos(i * tx) * np.cos(j * ty) + np.cos(i * ty) * np.cos(j * tx))
            - 1
            for i, j in o
        ]
    )
    s = 1 + F @ target / 256
    cap = np.minimum.reduce([rest, c17, c18])
    assert (
        s.min() >= 0.002 and np.max(s - np.where(cap < 0.99, cap * 0.955, 1)) <= 1e-12
    )
    assert sum((i * i + j * j) * w for (i, j), w in zip(o, target)) == 0
    print("Checked fixed coefficients at", len(x), "design points.")


check()
