"""A passive tracer that varies with height must not end negative in an accepted step
(the checks read the mixing ratios scalar_r, per dry mass; the densities scalar_s give
different numbers for the same step).

The implicit column transfer moves tracers with the clamped dry-gas transfer and
caps each donor at what it holds plus what it receives (donor_cap). Two things
that cap must do, and a uniform tracer cannot see:
  upper_half   a cell the explicit update left short fills its shortfall from the
               inflow delivered from above before it passes anything on;
  alternating  a cell asked to send both down and up shares its content between
               the two requests, so the downward send cannot take everything and
               leave the cell above unrepaid;
  pairs        a cell asked to send both ways repays a short neighbour first and
               shares only the rest (tracer high on levels 2, 3, 6 and 7, a -200 Pa
               pulse and a 7000 s step).
Setup (jihenghu, PR #488 review): the reference column of test_pert_sphere.py at
rest, FP32 key, acoustic filter off, implicit-scheme 9, implicit-precision auto,
cfl 1.2, +200 Pa on one cell (second block, interior k 0, j 2, level 4), one step
of 5215 s. Each case also carries a uniform tracer, which must stay uniform.

  python test_tracer_shortfall.py [--device cuda]
"""
import argparse
import copy
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_pert_sphere as T  # noqa: E402
from snapy import kIDN, kIPR  # noqa: E402

TOL = 1.0e-4  # the FP32 key rounds the hydro state; a uniform ratio holds to ~1e-5 there


def run_case(case, device):
    cfg0 = T.deck(**{"dynamics/precision": "float32", "integration/implicit-scheme": 9,
                     "integration/implicit-precision": "auto", "integration/cfl": 1.2})
    cfg = copy.deepcopy(cfg0)
    cfg["scalar"] = {"nvar": 2, "names": ["tracer", "uniform"],
                     "reconstruct": {"type": "weno5", "shock": False}}
    mesh = T.build(cfg, device)
    T.DECKS[id(mesh)] = (cfg0, device)  # the reference column comes from the scalar-free deck
    ng, nx1 = T.NG, cfg["geometry"]["cells"]["nx1"]
    state = []
    for bi, (block, (cells, _)) in enumerate(zip(mesh.blocks, T.column_of(cfg0, device))):
        cells = cells.double()
        w = T.buf(block, "hydro.D").double().clone().zero_()
        w[kIDN] = cells[0].view(1, 1, -1)
        w[kIPR] = cells[1].view(1, 1, -1)
        if bi == 1:
            w[kIPR, ng + 0, ng + 2, ng + 4] += -200.0 if case == "pairs" else 200.0
        lev = torch.arange(w.size(-1), device=w.device) - ng
        if case == "upper_half":
            r = torch.where(lev >= nx1 // 2, 1.001, 0.001)
        elif case == "pairs":  # high on levels 2, 3, 6 and 7 (gitlinffff, review 6501201679)
            r = torch.where((lev % 4 == 2) | (lev % 4 == 3), 1.001, 0.001)
        else:
            r = torch.where(lev % 2 == 0, 1.001, 0.001)
        r = torch.stack([r.double(), torch.full_like(r, 0.5, dtype=torch.float64)])
        state.append({"hydro_w": w,
                      "scalar_r": r.view(2, 1, 1, -1).expand(2, w.size(1), w.size(2), w.size(3)).clone()})
    state, _ = mesh.initialize(state)
    I = (slice(ng, -ng), slice(ng, -ng), slice(ng, -ng))
    s_min, u_dev = math.inf, 0.0
    total0 = sum(float(s["scalar_s"][0][I].sum()) for s in state)
    dt = 7000.0 if case == "pairs" else 5215.0
    for stage in range(len(mesh.blocks[0].module("intg").stages)):
        mesh.forward(state, dt, stage)
        for s in state:
            # the mixing ratios the code maintains (per dry mass), as in the review
            s_min = min(s_min, float(s["scalar_r"][0][I].min()))
            u_dev = max(u_dev, float((s["scalar_r"][1][I] / 0.5 - 1.0).abs().max()))
    redo = int(mesh.check_redo(state))
    total = sum(float(s["scalar_s"][0][I].sum()) for s in state)
    print(f"{case:12s}: redo={redo} min scalar_r={s_min:+.4e} uniform scalar_r departs by {u_dev:.3e} "
          f"|total change|={abs(total / total0 - 1.0):.1e}", flush=True)
    failures = []
    if redo != 0:
        failures.append(f"{case}: the step was rejected (redo {redo})")
    if s_min < 0.0:
        failures.append(f"{case}: a tracer ratio ended negative, min {s_min:.4e}")
    if u_dev > TOL:
        failures.append(f"{case}: the uniform tracer departed by {u_dev:.3e}")
    return failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        print("Skipping test_tracer_shortfall: no CUDA device")
        return 0
    failures = []
    for case in ("upper_half", "alternating", "pairs"):
        failures += run_case(case, args.device)
    for f in failures:
        print("FAIL:", f)
    print("PASS" if not failures else f"{len(failures)} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
