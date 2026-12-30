"""Check small gains using 65-digit matrix arithmetic and direct inversion."""

import csv

import mpmath as mp

mp.mp.dps = 65
F = mp.mpf


def gain(e, C, name, solver, A=50):
    m = F("0.1")
    # Total wind parallel to the horizontal phase gradient, both at 45°.
    a = e / mp.sqrt(2)
    z = e * F("0.4") / A
    normal = m / mp.sqrt(2)
    dt = C / (1 + normal)

    def trace(t):
        s = mp.sin(t / 2) ** 2
        return mp.sin(t) * (1 + 2 * s / 3 + 8 * s**2 / 15), 16 * s**3 / 15

    k, r = trace(a)
    kz, rz = trace(z)
    kz *= A
    rz *= A
    hllc = solver == "hllc"
    adv = 2j * k * normal
    diss = 2 * r * normal
    beta = 1 - (1 - min(1, F("1.2") / C)) * (2 - 20 * normal)
    D = mp.matrix(4)
    D[0, 0] = adv + 2 * r + rz + (0 if hllc else F("1.4") * diss)
    D[1, 1] = adv + diss + rz
    D[0, 1] = D[1, 0] = 1j * kz
    for j in (2, 3):
        D[j, j] = adv + diss + beta * r * ((1 - normal) if hllc else 1)
        D[0, j] = 1j * k + (1 if hllc else F("-0.4")) * normal * r
        D[j, 0] = 1j * k + (normal * r if hllc else 0)
    J = mp.matrix(4)
    J[0, 0] = J[1, 1] = A * (1 - mp.cos(z))
    J[0, 1] = J[1, 0] = 1j * A * mp.sin(z)
    if name == "current":
        T = F(".1") + F(".9") * (1 - F(9) / 8 * mp.sin(a / 2) ** 2) ** 4
    else:
        K = [
            [754, 94, -148, 0],
            [102, 51, 0, 0],
            [9, -28, -14, 0],
            [-160, -102, -44, 0],
        ]
        g = sum(
            K[abs(y)][abs(x)] * mp.cos((x + y) * a)
            for x in range(-3, 4)
            for y in range(-3, 4)
        )
        T = 1 + 4 * (mp.cos(a) - 1) * g / 4096
    P = mp.matrix(4)
    P[0, 0] = max(0, 1 - (F(".7") / C) ** 2) / (1 - (F(".7") / F("1.8")) ** 2) * (T - 1)
    I = mp.eye(4)
    R = I.copy()
    for b in (1, F(1) / 4, F(2) / 3):
        V = (I + b * dt * J) ** -1
        X = V * (-dt * D)
        R = (1 - b) * I + b * (I + X + V * P * X) * R
    modes = mp.eig(R, left=False, right=False)
    peak = max(abs(l) for l in modes) - 1
    coef = dt**3 * (102314 * dt - 11115) / 6130890000
    return peak, peak / e**4, coef


if __name__ == "__main__":
    with open("long.csv", "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "name",
                "solver",
                "C",
                "horizontal_angle",
                "gain_minus_one",
                "scaled",
                "asymptotic",
            ]
        )
        for name in ("current", "wind32"):
            for solver in ("hllc", "lmars"):
                for C in map(F, (".7", "1.2", "1.5", "1.7", "1.8")):
                    for e in map(
                        F, ("0.3", "0.1", "0.05", "0.01", "0.001", "0.0001", "0.00001")
                    ):
                        r = gain(e, C, name, solver)
                        w.writerow([name, solver, C, e, *[mp.nstr(v, 17) for v in r]])
                    assert abs(r[1] / r[2] - 1) < F("1e-6")
