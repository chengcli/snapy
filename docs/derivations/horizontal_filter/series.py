"""Expand the advected divergence-free mode of the coupled VIC model.

Horizontal angle magnitude e, vertical angle e*q/A, component of wind
along horizontal wave d. The other transverse velocity decouples up to
the fifth order. Matrices contain coefficients of e^j, j=0,...,4.
"""

import sympy as s

D, q, d, H, f = s.symbols("dt q d H f", real=True)
i = s.I
Z = s.zeros(3)
I = s.eye(3)
P = s.diag(1, 0, 0)
K = s.Matrix([[0, 1, 0], [1, 0, 0], [0, 0, 0]])
N = s.Matrix([[d, q, 1], [q, d, 0], [1, 0, d]])
# H = 1/aspect. The first order Jacobian uses sin(theta), 1-cos(theta).
J = [Z, i * D * q * K, D * q**2 * H / 2 * s.diag(1, 1, 0), -i * D * q**3 * H**2 / 6 * K]
# The CP5 derivative has no second through fourth order terms.
L = -i * D * N
M = [I, Z, Z, Z, Z]
for b in (s.Integer(1), s.Rational(1, 4), s.Rational(2, 3)):
    # V = (I + b dt Jz)^(-1) through cubic order.
    V = [I]
    for n in range(1, 4):
        V.append(-b * sum((J[k] * V[n - k] for k in range(1, n + 1)), Z))
    U = [Z] + [v * L for v in V]
    # U + V f e² P U, the second VIC correction. f=0 for the wide method.
    U[4] = U[4] + f * (V[1] * P * U[1] + P * U[2])
    U[3] = U[3] + f * P * U[1]
    M = [I] + [
        b * (M[n] + sum((U[k] * M[n - k] for k in range(1, n + 1)), Z))
        for n in range(1, 5)
    ]
# Nondegenerate in this 3x3 subsystem. Fix eigenvector gauge with v[0]^T v[j]=0.
v = [s.Matrix([0, 1, -q])]
lam = [s.Integer(1), -i * D * d]
for n in range(2, 5):
    r = sum(((M[k] - lam[k] * I) * v[n - k] for k in range(2, n)), M[n] * v[0])
    lam.append(s.factor(v[0].dot(r) / (1 + q * q)))
    rhs = (r - lam[n] * v[0]) / (i * D)
    amp = rhs[0] / (1 + q * q)
    v.append(s.Matrix([rhs[2], q * amp, amp]).applyfunc(s.factor))
    assert (v[0].dot(v[-1])).simplify() == 0
    assert (s.Matrix([[0, q, 1], [q, 0, 0], [1, 0, 0]]) * v[-1] - rhs).applyfunc(
        s.simplify
    ) == Z[:, 0]
for k in range(1, 5):
    val = s.factor(sum(lam[j] * s.conjugate(lam[k - j]) for j in range(k + 1)) / 2)
    print(k, "gain coefficient", val)
    if k < 4:
        assert val == 0
print(
    "example",
    s.factor(
        val.subs({q: s.Rational(2, 5), d: s.Rational(1, 10), H: s.Rational(1, 50)})
    ),
)
