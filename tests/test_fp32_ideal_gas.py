#!/usr/bin/env python3
"""dynamics/precision float32 with the ideal-gas equation of state and the
lmars or hllc Riemann solver, as ideal-moist and hllc support it: with
total-pressure face fluxes, and with anomaly storage and perturbation fluxes.

The deck is a deep, stratified column: an ideal gas under gravity from 100 bar
to a few bar, where the spacing of FP32 values at the bottom pressure (about
1 Pa) is far above the pressure differences that drive a slow flow.

- `precision: float32` is accepted for ideal-gas and ideal-moist with hllc and
  lmars, and refused for any other pair; the state stays FP64 and the face
  solve runs in FP32.
- `anomaly: true` and `perturbation-flux: true` take ideal-gas, and lmars as
  well as hllc. In FP64 they give the total-pressure solution to round-off.
- FP32 with total-pressure fluxes follows FP64 to FP32 rounding of the total
  pressure, which leaves a balanced column at rest with a vertical velocity
  far above FP64's.
- FP32 with perturbation fluxes follows FP64 orders closer and leaves the
  balanced column at rest as FP64 does.
- A Mesh of two blocks gives the one-block FP32 solution.
- ideal-moist takes lmars the same way (the moist deck of the perturbation
  tests).
- On CUDA a strict cuda-graph run equals the eager run bitwise.

  python test_fp32_ideal_gas.py [--device cuda]
"""
import argparse
import os
import sys
import tempfile

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cuda_build import build_has_cuda, skip  # noqa: E402

NG = 3
GRAV = 22.0
GAMMA, WEIGHT = 1.4, 2.2e-3
PS, TS = 1.0e7, 610.0
RGAS = 8.31446261815324


def deck(precision, riemann, split, execution="eager", strict=False, nb2=1,
         eos="ideal-gas"):
    return {
        "geometry": {"type": "cartesian",
                     "bounds": {"x1min": 0.0, "x1max": 120.0e3, "x2min": -8.0e3,
                                "x2max": 8.0e3, "x3min": -4.0e3, "x3max": 4.0e3},
                     "cells": {"nx1": 48, "nx2": 16, "nx3": 8, "nghost": NG}},
        "distribute": {"layout": "slab", "nb2": nb2, "nb3": 1, "verbose": False},
        "dynamics": {
            "precision": precision,
            # the split needs the anomaly storage it reads its background from
            "anomaly": split,
            "perturbation-flux": split,
            "equation-of-state": {"type": eos, "gammad": GAMMA, "weight": WEIGHT,
                                  "limiter": False, "density-floor": 1.0e-10,
                                  "pressure-floor": 1.0e-10},
            "reconstruct": {"vertical": {"type": "weno5", "scale": False, "shock": False},
                            "horizontal": {"type": "weno5", "scale": False, "shock": False}},
            "riemann-solver": {"type": riemann}},
        "boundary-condition": {"external": {
            "x1-inner": "reflecting", "x1-outer": "reflecting",
            "x2-inner": "periodic", "x2-outer": "periodic",
            "x3-inner": "periodic", "x3-outer": "periodic"}},
        "integration": {"type": "rk3", "cfl": 0.45, "implicit-scheme": 0,
                        "nlim": -1, "ncycle_out": 0, "redo": False,
                        "execution": execution, "execution-strict": strict},
        "forcing": {"const-gravity": {"grav1": -GRAV}},
    }


def options(cls, cfg):
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(cfg, f)
    try:
        return cls.from_yaml(f.name)
    finally:
        os.unlink(f.name)


def column_state(block, rest):
    """An adiabat in the scheme's own discrete balance; unless `rest`, a warm
    bubble and a sheared horizontal wind on top of it."""
    from snapy import balance_column, kIDN, kIPR, kIV1

    coord = block.module("coord")
    x1 = coord.buffer("x1v").double()
    x2 = coord.buffer("x2v").double().view(1, -1, 1)
    x3 = coord.buffer("x3v").double().view(-1, 1, 1)
    rd = RGAS / WEIGHT
    cp = GAMMA / (GAMMA - 1.0) * rd
    temp = TS - GRAV * x1 / cp
    pres = PS * (temp / TS) ** (cp / rd)
    w = dict(block.named_buffers())["hydro.D"].double().clone().zero_()
    w[kIPR] = pres
    w[kIDN] = pres / (rd * temp)
    dx = coord.buffer("dx1f")[NG:-NG].contiguous()
    w[..., NG:-NG] = balance_column(
        w[:, :1, :1, NG:-NG].contiguous(), dx, GRAV, rtol=1.0e-13, max_iter=400)[0]
    if not rest:
        z = x1.view(1, 1, -1)
        bubble = torch.exp(-((x2 / 3.0e3) ** 2 + (x3 / 3.0e3) ** 2
                             + ((z - 40.0e3) / 10.0e3) ** 2))
        w[kIDN] = w[kIDN] / (1.0 + 0.02 * bubble)  # warmer at the same pressure
        w[kIV1 + 1] = 5.0 * torch.sin(torch.pi * x3 / 4.0e3) + 0.0 * z
        w[kIV1 + 2] = 3.0 * torch.cos(torch.pi * x2 / 8.0e3) + 0.0 * z
    return w


def make_block(device, precision, riemann, split, rest, **kw):
    from snapy import MeshBlock, MeshBlockOptions

    block = MeshBlock(options(MeshBlockOptions, deck(precision, riemann, split, **kw)))
    block.to(device)
    bv, _ = block.initialize({"hydro_w": column_state(block, rest)})
    return block, bv


def advance(block, bv, nsteps, dt):
    nstage = len(block.module("intg").stages)
    for _ in range(nsteps):
        for s in range(nstage):
            block.forward(bv, dt, s)
        assert block.check_redo(bv) == 0


def interior(t):
    return t[..., NG:-NG, NG:-NG, NG:-NG]


def differences(a, b):
    """(relative density, relative pressure, absolute velocity) differences of
    two primitive states, each a maximum over the interior."""
    a, b = interior(a.double()), interior(b.double())
    rel = lambda r: ((a[r] - b[r]).abs().max() / b[r].abs().max()).item()  # noqa: E731
    return rel(0), rel(4), (a[1:4] - b[1:4]).abs().max().item()


def run(device, precision, riemann, split, rest, nsteps, dt=None, **kw):
    block, bv = make_block(device, precision, riemann, split, rest, **kw)
    assert bv["hydro_u"].dtype == torch.float64, bv["hydro_u"].dtype
    assert bv["hydro_w"].dtype == torch.float64, bv["hydro_w"].dtype
    if dt is None:
        dt = 0.5 * block.max_time_step(bv)
    advance(block, bv, nsteps, dt)
    assert torch.isfinite(bv["hydro_u"]).all()
    assert bv["hydro_u"].dtype == torch.float64, bv["hydro_u"].dtype
    # the face thermodynamics of the last solve: FP32 exactly when asked
    elr = dict(block.named_buffers())["hydro.riemann.elr"]
    assert elr.dtype == (torch.float32 if precision == "float32" else torch.float64), elr.dtype
    return bv["hydro_w"].clone(), dt, block


def refused(what, **kw):
    from snapy import MeshBlock, MeshBlockOptions

    try:
        MeshBlock(options(MeshBlockOptions, deck(**kw)))
    except RuntimeError as e:
        assert what in str(e), e
    else:
        raise AssertionError(f"{kw} was accepted")


def check_gates():
    from snapy import MeshBlock, MeshBlockOptions

    for riemann in ("lmars", "hllc"):
        for split in (False, True):
            MeshBlock(options(MeshBlockOptions,
                              deck("float32", riemann, split)))
    refused("hllc or lmars", precision="float32", riemann="roe", split=False)
    refused("hllc or lmars", precision="float64", riemann="roe", split=True)
    # the split without the storage it reads
    cfg = deck("float64", "lmars", True)
    cfg["dynamics"]["anomaly"] = False
    try:
        MeshBlock(options(MeshBlockOptions, cfg))
    except RuntimeError as e:
        assert "anomaly storage" in str(e), e
    else:
        raise AssertionError("perturbation-flux without anomaly was accepted")
    print("gates: float32, anomaly and perturbation-flux take ideal-gas with "
          "lmars and hllc, and refuse roe", flush=True)


def check_split_equals_total(device):
    """FP64: the perturbation form is the total-pressure solution."""
    for riemann in ("lmars", "hllc"):
        total, dt, _ = run(device, "float64", riemann, False, False, 10)
        split, _, _ = run(device, "float64", riemann, True, False, 10, dt)
        drho, dp, dv = differences(split, total)
        print(f"fp64 {riemann}: split vs total: rho {drho:.2e} p {dp:.2e} v {dv:.2e}",
              flush=True)
        assert drho < 1.0e-11 and dp < 1.0e-11 and dv < 1.0e-9, (riemann, drho, dp, dv)


def check_fp32_follows_fp64(device):
    """A moving state: FP32 follows FP64, and far closer with the split."""
    for riemann in ("lmars", "hllc"):
        ref, dt, _ = run(device, "float64", riemann, False, False, 20)
        total, _, _ = run(device, "float32", riemann, False, False, 20, dt)
        split, _, _ = run(device, "float32", riemann, True, False, 20, dt)
        t, s = differences(total, ref), differences(split, ref)
        print(f"fp32 {riemann} vs fp64: total rho {t[0]:.2e} p {t[1]:.2e} v {t[2]:.2e}; "
              f"split rho {s[0]:.2e} p {s[1]:.2e} v {s[2]:.2e}", flush=True)
        assert t[0] < 2.0e-6 and t[1] < 2.0e-6 and t[2] < 2.0e-2, (riemann, t)
        assert s[0] < 2.0e-7 and s[1] < 2.0e-7 and s[2] < 2.0e-4, (riemann, s)


def check_rest(device):
    """A balanced column at rest: what FP32 rounding of the total pressure
    stirs up, and that the split leaves it as FP64 does."""
    for riemann in ("lmars", "hllc"):
        speed = {}
        for name, precision, split in (("fp64", "float64", False),
                                       ("fp32 total", "float32", False),
                                       ("fp32 split", "float32", True)):
            w, _, _ = run(device, precision, riemann, split, True, 60, dt=1.0)
            speed[name] = interior(w)[1:4].abs().max().item()
        print(f"rest {riemann}: max |v| "
              + ", ".join(f"{k} {v:.2e}" for k, v in speed.items()), flush=True)
        assert speed["fp64"] < 1.0e-9, speed
        assert speed["fp32 split"] < 1.0e-9, speed
        # the noise the split removes: orders above both
        assert speed["fp32 total"] > 1.0e3 * max(speed["fp32 split"], 1.0e-12), speed
        assert speed["fp32 total"] < 1.0e-2, speed


def check_mesh(device):
    """Two blocks along x2 in one process against one block, FP32."""
    from snapy import Mesh, MeshOptions, kIDN

    for split in (False, True):
        one, dt, block = run(device, "float32", "lmars", split, False, 10)
        os.environ["DEVICE"] = device.type
        os.environ["DEVICE_ID"] = str(device.index or 0)
        opts = options(MeshOptions, deck("float32", "lmars", split, nb2=2))
        opts.blocks_per_process(2)
        mesh = Mesh(opts)
        mesh.to(device)
        mv = [{"hydro_w": column_state(b, False)} for b in mesh.blocks]
        mv, _ = mesh.initialize(mv)

        def mass():
            # equal cells: the sum of the interior densities, in FP64
            return sum(interior(b.total_u(v))[kIDN].double().sum().item()
                       for b, v in zip(mesh.blocks, mv))

        m0 = mass()
        for _ in range(10):
            for s in range(3):
                mesh.forward(mv, dt, s)
            assert mesh.check_redo(mv) == 0
        two = torch.cat([interior(v["hydro_w"]) for v in mv], dim=2)
        a, b = two.double(), interior(one).double()
        drho = ((a[0] - b[0]).abs().max() / b[0].abs().max()).item()
        dp = ((a[4] - b[4]).abs().max() / b[4].abs().max()).item()
        dv = (a[1:4] - b[1:4]).abs().max().item()
        drift = abs(mass() - m0) / m0
        print(f"mesh fp32 lmars split={split}: two blocks vs one: rho {drho:.2e} "
              f"p {dp:.2e} v {dv:.2e}; mass drift {drift:.2e}", flush=True)
        assert drho < 2.0e-7 and dp < 2.0e-7 and dv < 2.0e-4, (split, drho, dp, dv)
        assert drift < 1.0e-12, (split, drift)
        del block


def check_ideal_moist_lmars():
    """ideal-moist with lmars, on the moist deck of test_perturbation_flux."""
    from test_anomaly_storage import initial_state, run_steps
    from test_anomaly_storage import interior as cells
    from test_perturbation_flux import make

    def state(split, precision):
        block = make(split, solver="lmars", precision=precision)
        bv, _ = block.initialize({"hydro_w": initial_state(block)["hydro_w"]})
        run_steps(block, bv, 10, dt=0.05)
        return cells(block, block.total_u(bv)).double()

    ref = state(False, "float64")
    scale = ref.abs().amax((1, 2, 3), keepdim=True).clamp_min(1.0)
    error = {name: ((state(split, precision) - ref).abs() / scale).max().item()
             for name, split, precision in (("fp64 split", True, "float64"),
                                            ("fp32 total", False, "float32"),
                                            ("fp32 split", True, "float32"))}
    print("ideal-moist lmars vs fp64 total: "
          + ", ".join(f"{k} {v:.2e}" for k, v in error.items()), flush=True)
    assert error["fp64 split"] < 1.0e-10, error
    # the bound of test_fp32_policy for ideal-moist with hllc
    assert error["fp32 total"] < 2.0e-5 and error["fp32 split"] < 2.0e-5, error


def check_graph(device):
    """CUDA: a strict cuda-graph run equals the eager run bitwise."""
    for riemann in ("lmars", "hllc"):
        for split in (False, True):
            eager, dt, _ = run(device, "float32", riemann, split, False, 6)
            graph, _, block = run(device, "float32", riemann, split, False, 6, dt,
                                  execution="cuda-graph", strict=True)
            r = block.execution_report()
            assert r["captures"] > 0 and r["eager"] == 0, r
            assert torch.equal(graph, eager), (riemann, split,
                                               (graph - eager).abs().max().item())
    print("graph: strict cuda-graph equals eager bitwise, fp32, total and split",
          flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    a = p.parse_args()
    if a.device == "cuda" and not build_has_cuda():
        skip("CUDA unavailable")
    device = torch.device(a.device, 0) if a.device == "cuda" else torch.device("cpu")
    torch.set_num_threads(2)
    check_gates()
    check_split_equals_total(device)
    check_fp32_follows_fp64(device)
    check_rest(device)
    check_mesh(device)
    os.environ["SNAP_TEST_DEVICE"] = a.device
    check_ideal_moist_lmars()
    if a.device == "cuda":
        check_graph(device)
    print("PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
