"""Conservative FP32 acoustic transfers with moist transport and passive tracers."""

import os
import tempfile
from pathlib import Path

import torch
import yaml
from cuda_build import build_has_cuda
from snapy import MeshBlock, MeshBlockOptions, kICY, kIDN, kIPR, kIV1, kIV2

HERE = Path(__file__).resolve().parent
INNER = (..., slice(3, -3), slice(3, -3))
R0 = 0.25


def make_case(
    device,
    active,
    scheme,
    diffusion,
    sedimentation,
    *,
    cfl=1.2,
    viscosity=100.0,
    particles=None,
    precision="auto",
):
    os.environ.update(DEVICE=device, DEVICE_ID="0")
    cfg = yaml.safe_load((HERE / "test_reference_column.yaml").read_text())
    cfg["geometry"]["cells"]["nx2"] = 16
    cfg["dynamics"].update(
        {
            "precision": "float32",
            "riemann-solver": {"type": "hllc"},
            "acoustic-filter": active,
        }
    )
    cfg["integration"].update(
        {"execution": "eager", "implicit-scheme": scheme, "cfl": cfl, "redo": True}
    )
    if scheme:
        cfg["integration"]["implicit-precision"] = precision
    cfg["scalar"] = {"nvar": 2, "names": ["uniform", "dye"]}
    cfg["outputs"] = []
    if diffusion:
        cfg["forcing"]["diffusion"] = {"nu_iso": viscosity, "kappa_iso": 100.0}
    if sedimentation:
        cfg["sedimentation"] = particles or {
            "radius": {},
            "density": {},
            "const-vsed": {"H2O(l)": -2.0},
        }
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
        yaml.safe_dump(cfg, f)
        f.flush()
        block = MeshBlock(MeshBlockOptions.from_yaml(f.name))
    block.to(torch.device(device))

    # A closed periodic strip. Short pressure waves and horizontal shear
    # exercise both the filter and diffusion. Start with liquid to settle.
    z = block.module("coord").buffer("x1v").view(1, 1, -1)
    x = block.module("coord").buffer("x2v").view(1, -1, 1)
    phase = 2.0 * torch.pi * x / 1600.0
    wave = (4 * phase).sin() * (torch.pi * z / 800.0).cos()
    exner = 1.0 - 9.8 * z / (1004.5 * 300.0)
    w = torch.zeros_like(block.module("hydro").buffer("D"), dtype=torch.float64)
    w[kIPR] = 1.0e5 * exner**3.5 + 200.0 * wave
    w[kIDN] = w[kIPR] / (287.0 * (300.0 * exner + wave))
    w[kIV1] = 0.5 * (torch.pi * z / 1600.0).sin()
    w[kIV2] = 2.0 * (4 * phase).cos()
    w[kICY] = 0.01
    w[kICY + 1] = 0.003 + 0.001 * wave
    r = torch.full_like(w[:2], R0)
    r[1] = 0.15 + 0.1 * phase.sin()
    state, _ = block.initialize({"hydro_w": w, "scalar_r": r})
    return block, state


def run(device, active, scheme, diffusion, sedimentation, *, steps=1, **options):
    block, state = make_case(
        device, active, scheme, diffusion, sedimentation, **options
    )
    vol = block.module("coord").cell_volume()[INNER].double()

    def budgets():
        # The stored hydro rows are departures. Each tracer rides on total
        # dry air. Vapor and liquid may interconvert at the last RK stage.
        u = block.total_u(state)[INNER].double()
        s = state["scalar_s"][INNER].double()
        dry = u[kIDN]
        water = u[kICY:].sum(0)
        assert u.isfinite().all() and (dry > 0).all() and (water > 0).all()
        assert s.isfinite().all() and (s >= 0).all()
        error = (s[0] / dry / R0 - 1).abs().max().item()
        assert error < 2e-6, (device, active, scheme, diffusion, sedimentation, error)
        assert (state["scalar_r"][0][INNER] / R0 - 1).abs().max() < 2e-6
        return (torch.stack([dry, water, s[0], s[1]]) * vol).flatten(1).sum(1), error

    initial, _ = budgets()
    drift = ratio_error = 0.0
    assert len(block.intg.stages) == 3
    for cycle in range(steps):
        # Compare single steps at fixed dt. Exercise the automatic limits
        # and the reflecting-wall mixing ratios in the longer integrations.
        dt = 0.15 if steps == 1 else block.max_time_step(state)
        for stage in range(3):
            block.forward(state, dt, stage)
            if cycle == stage == 0:
                first = (
                    state["hydro_u"][INNER].clone(),
                    state["scalar_s"][INNER].clone(),
                )
            if steps == 1 or stage == 2:
                now, error = budgets()
                torch.testing.assert_close(now, initial, rtol=2e-6, atol=0.0)
                drift = max(drift, (now / initial - 1).abs().max().item())
                ratio_error = max(ratio_error, error)
        assert block.check_redo(state) == 0
        block.inc_cycle()
    if steps > 1:
        print(
            f"PASS {device} VIC={scheme} CFL={options['cfl']} {steps} steps "
            f"max relative drift={drift:.3g} uniform ratio error={ratio_error:.3g}",
            flush=True,
        )
    for name in ("hydro_u", "scalar_r", "scalar_s"):
        assert state[name].dtype == torch.float32
    return first


def check_limits(device):
    # dx=100 m, dz=200 m. Neither the explicit heat flux nor the
    # terminal velocity receives the increase of the acoustic CFL.
    for cfl in (0.9, 1.8):
        block, state = make_case(
            device,
            True,
            9,
            True,
            False,
            cfl=cfl,
            viscosity=50000.0,
        )
        dt = block.max_time_step(state)
        assert abs(dt - 0.9 * 100**2 / (4 * 50000)) < 1.0e-6, dt
        for sed in (
            {"radius": {}, "density": {}, "const-vsed": {"H2O(l)": -1000.0}},
            {
                "radius": {"H2O(l)": 0.01},
                "density": {"H2O(l)": 1000.0},
                "const-vsed": {},
                "upper-limit": 1000.0,
            },
        ):
            block, state = make_case(
                device, True, 1, False, True, cfl=cfl, particles=sed
            )
            dt = block.max_time_step(state)
            # The maximum |w| in the test is at most 0.5 m/s.
            assert 0.9 * 200 / 1000.51 <= dt <= 0.9 * 200 / 1000.0, dt
    print(f"PASS {device} diffusion and terminal velocity bounds", flush=True)


def check(device):
    check_limits(device)
    for scheme, diff, sed in (
        (0, False, False),
        (1, False, False),
        (0, True, False),
        (0, False, True),
        (9, True, True),
    ):
        args = (scheme, diff, sed)
        u, s = run(device, True, *args)
        plain, tracer = run(device, False, *args)
        if not any(args):
            base = u
        # The correction has to move both dry air and nonuniform tracer.
        assert (u[kIDN] - plain[kIDN]).abs().max() > 1e-5, args
        assert (s[1] - tracer[1]).abs().max() > 1e-7, args
        # Check each physical operator before the final phase adjustment.
        if scheme:
            assert (u[kIV1] - base[kIV1]).abs().max() > 1e-5, args
        if diff:
            assert (u[kIV2] - base[kIV2]).abs().max() > 1e-5, args
        if sed:
            assert (u[kICY + 1] - base[kICY + 1]).abs().max() > 1e-7, args
        print(f"PASS {device} VIC={scheme} diffusion={diff} settling={sed}", flush=True)
    # The wide VIC needs both primitive fields and increments promoted.
    run(device, True, 9, True, True, precision="float64")
    # Bypassing the filter must leave both tracer and hydro fields unchanged.
    off = run(device, False, 9, True, True, cfl=0.9)
    bypass = run(device, True, 9, True, True, cfl=0.9)
    assert all(torch.equal(a, b) for a, b in zip(off, bypass))
    for scheme in (1, 9):
        for cfl in (1.2, 1.8):
            run(device, True, scheme, True, True, steps=20, cfl=cfl)


if __name__ == "__main__":
    check("cpu")
    if build_has_cuda():
        check("cuda")
