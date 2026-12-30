"""Dry RK3 thresholds, using the #480 model. Run with OPENBLAS_NUM_THREADS=1."""

import csv
import itertools
import sys
from multiprocessing import Pool

import numpy as np

from coupled import radius, validate
from scan import transfer
from wind import amps

EPS = 1e-5  # threshold for appreciable growth, see separate long-wave test
pi = np.pi


def verify_symbol():
    # Construct the scalar multiplier directly from the two convolution kernels.
    t = np.linspace(-pi, pi, 169)
    a, b = np.meshgrid(t, t)
    K = np.array(
        [[754, 94, -148, 0], [102, 51, 0, 0], [9, -28, -14, 0], [-160, -102, -44, 0]]
    )
    fx = sum(
        K[abs(y), abs(x)] * np.cos(a * x + b * y)
        for x, y in itertools.product(range(-3, 4), repeat=2)
    )
    T = 1 + ((2 * np.cos(a) - 2) * fx + (2 * np.cos(b) - 2) * fx.T) / 4096
    diff = np.max(abs(T - transfer("wind32", np.sin(a / 2) ** 2, np.sin(b / 2) ** 2)))
    assert diff < 1e-14
    print("max gain disagreement from convolution kernel", diff, flush=True)


def sample(C, p, case):
    mode, A, m, solver, name = case
    x, y, q = p.T
    if mode == "flat":
        return amps(x, y, m, 45, C, name, solver)
    return radius(x, y, q / A, A, m, 45, C, name, solver)


def grid(case, n):
    mode, A, _m, _solver, _name = case
    if mode == "tile":
        n = 48
        q = np.arange(14) * 2 * pi / 26 * A
    elif mode == "flat":
        n *= 3
        q = np.array([0])
    else:
        q = np.unique(
            np.r_[
                np.linspace(0, pi * A, n // 2 + 1),
                np.arange(0, 6.001, 3.6 / n),
                [0.02, 0.05, 0.1, 0.15],
                np.geomspace(6, pi * A, n // 2 + 1),
            ]
        )
        q = q[q <= pi * A]
    # Diagonal background wind, so x/y swap and simultaneous sign
    # reversal allow tx>=abs(ty). Reflection in z is also a symmetry.
    ij = np.array([(i, j) for i in range(n + 1) for j in range(-i, i + 1)]) * pi / n
    p = np.empty((len(ij), len(q), 3))
    p[:, :, :2] = ij[:, None, :]
    p[:, :, 2] = q
    return p.reshape(-1, 3)


offsets = np.array(list(itertools.product(range(-2, 3), repeat=3)))


def peak(case, C, n=12, extra=None, *, evaluate=sample, tol=EPS):
    mode, A, m, _solver, _name = case
    p = grid(case, n)
    if mode == "full":
        # Include the long waves along and oblique to the background wind.
        a, b, c = np.meshgrid(
            [0.04, 0.08, 0.14, 0.2, 0.26, 0.34, 0.45],
            np.linspace(-1, 1, 9),
            [0.15, 0.35, 0.55, 0.7, 0.95, 1.25],
        )
        p = np.vstack((p, np.array([a.ravel(), (b * a).ravel(), (c * a).ravel()]).T))
    if extra is not None:
        p = np.vstack((p, extra))
    r = evaluate(C, p, case)
    i = np.argmax(r)
    best = r[i]
    arg = p[i].copy()
    if mode == "tile":
        return best, arg
    # Retain independent lobes near onset. Include all sampled instabilities.
    if best < 1 + tol and r[(p[:, 0] >= 1) & (p[:, 1] >= 0.5)].max() < 0.87:
        return best, arg
    high = np.nonzero((r > 1 + tol) | ((r > 0.87) & (p[:, 0] >= 1) & (p[:, 1] >= 0.5)))[
        0
    ]
    # Avoid neutral transverse modes exactly at rest when a wave angle vanishes.
    if m == 0:
        high = high[(p[high, 1] >= 0.5) | (r[high] > 1 + tol)]
    if not len(high):
        return best, arg
    step = (
        np.array([pi / n, pi / n, 3.6 / n])
        if mode != "flat"
        else np.array([pi / (3 * n), pi / (3 * n), 0.0])
    )
    unit = np.maximum(step, 1e-6)
    seeds = []
    for j in high[np.argsort(-r[high])]:
        if all(np.linalg.norm((p[j] - s) / unit) > 2.5 for s in seeds):
            seeds.append(p[j])
        if len(seeds) == 4:
            break
    centers = np.array(seeds)
    delta = offsets if mode != "flat" else offsets[offsets[:, 2] == 0]
    for scale in [0.5, 0.2, 0.08, 0.032, 0.0128, 0.00512, 0.002048, 0.0008192]:
        pts = np.clip(
            centers[:, None, :] + delta * step * scale, [0, -pi, 0], [pi, pi, pi * A]
        )
        vals = evaluate(C, pts.reshape(-1, 3), case).reshape(len(centers), -1)
        centers = pts[np.arange(len(centers)), vals.argmax(axis=1)]
        if vals.max() > best:
            best = vals.max()
            arg = centers[vals.max(axis=1).argmax()].copy()
    return best, arg


def limit(case, *, evaluate=sample, tol=EPS):
    mode, A, _m, _solver, _name = case
    trials = {}

    def add(c, n=12, prior=None):
        r, p = peak(case, c, n, prior, evaluate=evaluate, tol=tol)
        trials[float(c)] = (r, p)
        return r, p

    if mode == "tile":
        cs = [1.5, 1.6, 1.7, 1.8]
    else:
        cs = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8]
    for c in cs:
        add(c)
    fail = next((c for c in cs if trials[c][0] > 1 + tol), None)
    lo = 1.8 if fail is None else cs[cs.index(fail) - 1]
    if mode != "tile":
        if fail is None and add(1.8, 24)[0] > 1 + tol:
            fail = 1.8
            lo = 1.7
        if fail is not None:
            for _ in range(10):
                mid = (lo + fail) / 2
                if add(mid, 12, trials[fail][1])[0] > 1 + tol:
                    fail = mid
                else:
                    lo = mid
            # Verify both ends on a denser grid, and re-bracket if necessary.
            hi, p = add(fail, 24, trials[fail][1])
            assert hi > 1 + tol
            if add(lo, 24, p)[0] > 1 + tol:
                while trials[lo][0] > 1 + tol:
                    fail, lo = lo, lo - 0.02
                    assert lo > 0.5
                    add(lo, 24, trials[fail][1])
                for _ in range(8):
                    mid = (lo + fail) / 2
                    if add(mid, 24, trials[fail][1])[0] > 1 + tol:
                        fail = mid
                    else:
                        lo = mid
            assert trials[lo][0] <= 1 + tol and trials[fail][0] > 1 + tol
    mark = fail if fail is not None else lo
    r, (x, y, q) = trials[mark]
    vals = [
        *case,
        lo,
        fail,
        r,
        x,
        y,
        q / A,
        *[trials[c][0] for c in (1.5, 1.6, 1.7, 1.8)],
    ]
    print(
        *case, round(lo, 5), fail, round(x, 4), round(y, 4), round(q / A, 6), flush=True
    )
    return vals, [
        [*case, c, v[0], *v[1][:2], v[1][2] / A] for c, v in sorted(trials.items())
    ]


if __name__ == "__main__":
    validate()
    verify_symbol()
    mode = sys.argv[1]
    A = float(sys.argv[2])
    cases = [
        (mode, A, m, s, k)
        for m in (
            [0, 0.3, 0.5, 0.8]
            if mode == "full" and A == 1
            else [0, 0.1, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
        )
        for s in ["hllc", "lmars"]
        if m or s == "hllc"
        for k in ["current", "wind32"]
    ]
    name = mode + str(int(A))
    keys = "modes,aspect,mach,solver,method,"
    with (
        Pool(3) as pool,
        open(name + ".csv", "w") as f,
        open(name + "_trials.csv", "w") as g,
    ):
        a, b = csv.writer(f, lineterminator="\n"), csv.writer(g, lineterminator="\n")
        a.writerow(
            (
                keys
                + "last_pass,first_fail,rho_at_first_fail_or_cap,tx,ty,tz,rho_1.5,rho_1.6,rho_1.7,rho_1.8"
            ).split(",")
        )
        b.writerow((keys + "C,rho,tx,ty,tz").split(","))
        for vals, trials in pool.imap(limit, cases):
            a.writerow(vals)
            b.writerows(trials)
            f.flush()
            g.flush()
