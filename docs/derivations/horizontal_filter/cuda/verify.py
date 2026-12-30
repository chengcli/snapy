"""Exact impulse-response check of the horizontal convolution.

Multiply the two old directional fields by 4096*kappa before comparing
with the integer matrices. No floating-point operations or imports needed.
"""

from fractions import Fraction as F

matrix = [[754, 94, -148, 0], [102, 51, 0, 0], [9, -28, -14, 0], [-160, -102, -44, 0]]
assert sum(matrix[abs(y)][abs(x)] for x in range(-3, 4) for y in range(-3, 4)) == 0


def old(i, j, transpose):
    def a(x, y):
        return int((i, j) == ((y, x) if transpose else (x, y)))

    def tri(y):
        return 2 * a(0, y) + a(1, y) + a(-1, y)

    def five(y):
        return 3 * a(0, y) + 2 * (a(1, y) + a(-1, y)) + a(2, y) + a(-2, y)

    def plus(fn, b):
        return fn(0) + F(fn(b) + fn(-b), 2)

    xy21 = plus(tri, 1) + a(0, 0) + F(a(0, 2) + a(0, -2), 2)
    xy32 = plus(five, 2) + plus(tri, 3)
    xy33 = plus(five, 3)
    return 4 * (
        79 * a(0, 0)
        + 79 * tri(0)
        + F(51, 2) * xy21
        - 8 * five(0)
        - 7 * xy32
        - 22 * xy33
    )


for x in range(-3, 4):
    for y in range(-3, 4):
        assert old(x, y, False) == matrix[abs(y)][abs(x)]
        assert old(x, y, True) == matrix[abs(x)][abs(y)]
print("Exact match for all 49 impulse positions, in both directions.")
