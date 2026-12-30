"""Interval proof for the full-strength uniform pressure symbol of wind32."""

from fractions import Fraction as F
from math import comb

import numpy as np

from scan import transfer

# Cosines of multiples of theta, ascending powers of sin(theta/2)^2.
I, A, B, C = np.array(
    [[1, 0, 0, 0], [1, -2, 0, 0], [1, -8, 8, 0], [1, -18, 48, -32]], dtype=object
)


def orbit(x, y):
    return (np.outer(x, y) + np.outer(y, x)) * F(1, 2)


coeff = (
    91 * orbit(I, I)
    + 79 * orbit(A, I)
    + 79 * orbit(B, I)
    + 51 * orbit(B, A)
    - 8 * orbit(C, I)
    - 14 * orbit(C, B)
    - 22 * orbit(C, C)
) * F(1, 256)
assert coeff[0, 0] == 1 and coeff[1, 0] == coeff[0, 1] == 0
x = np.linspace(0, 1, 31)
np.testing.assert_allclose(
    np.polynomial.polynomial.polygrid2d(x, x, np.array(coeff, float)),
    transfer("wind32", x[:, None], x),
    atol=1e-13,
)
print("Fourth order terms, axis and mixed", coeff[2, 0] / 16, coeff[1, 1] / 16)
# Bernstein control net on [0,1]^2 bounds all values by the convex hull.
bern = np.array([[F(comb(i, j), comb(3, j)) for j in range(4)] for i in range(4)])
split = np.array([[F(comb(i, j), 2**i) for j in range(4)] for i in range(4)])
stack = [(bern @ coeff @ bern.T, 0)]
n = 0
maxdepth = 0
while stack:
    net, depth = stack.pop()
    if np.min(net) >= F(1, 250) and np.max(net) <= 1:
        n += 1
        maxdepth = max(depth, maxdepth)
        continue
    assert depth < 18
    for left in (split, split[::-1, ::-1]):
        for right in (split, split[::-1, ::-1]):
            stack.append((left @ net @ right.T, depth + 1))
print(f"Verified 1/250 <= T <= 1 on [0,1]^2 using {n} leaves at depth <= {maxdepth}")
