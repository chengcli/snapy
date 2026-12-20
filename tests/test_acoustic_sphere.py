"""Exercise opt-in filtering separately from the default sphere regressions."""

import itertools
from pathlib import Path

import torch
import yaml
from cuda_build import build_has_cuda
from snapy import kICY, kIDN, kIPR
from test_pert_sphere import (
    analytic_state,
    build,
    build_or_red,
    deck,
    interior,
    rest_state,
    step,
)


def evolve(device, solver, recon, active, pulse, scheme):
    cfg = deck(
        **{
            "dynamics/precision": "float32",
            "dynamics/acoustic-filter": active,
            "dynamics/riemann-solver/type": solver,
            "dynamics/reconstruct/vertical/type": recon,
            "dynamics/reconstruct/horizontal/type": recon,
            "integration/execution": "eager",
            "integration/cfl": 1.2,
            "integration/implicit-scheme": scheme,
        }
    )
    mesh = build_or_red(cfg, device)

    # rest_state visits the blocks in panel order.
    panels = iter(range(len(mesh.blocks)))

    def excite(block, w):
        if next(panels) == 1:
            interior(block, w[kIPR])[0, 2, 4] += 100.0

    state = rest_state(mesh, excite if pulse else None)
    # The same small physical dt isolates the effect of the configured filter.
    for cycle in range(1, 4):
        mesh.set_cycle(cycle)
        step(mesh, state, 1.0)
    u = torch.stack([interior(b, v["hydro_u"]) for b, v in zip(mesh.blocks, state)])
    assert torch.isfinite(u).all()
    return u


def coupled_sphere(device):
    moist = yaml.safe_load(
        Path(__file__).with_name("test_reference_column.yaml").read_text()
    )
    cfg = deck(
        **{
            "species": moist["species"],
            "reactions": moist["reactions"],
            "dynamics/precision": "float32",
            "dynamics/acoustic-filter": True,
            "dynamics/riemann-solver/type": "lmars",
            "dynamics/equation-of-state/limiter": True,
            "dynamics/reference-column/mass-fractions": {"H2O": [0.001, 0.001]},
            "integration/execution": "eager",
            "integration/cfl": 1.2,
            "integration/implicit-scheme": 9,
            "forcing/diffusion": {"nu_iso": 2.0, "kappa_iso": 1.0},
            "sedimentation": {
                "radius": {},
                "density": {},
                "const-vsed": {"H2O(l)": -2.0},
            },
            "scalar": {"names": ["uniform", "dye"]},
        }
    )
    mesh = build(cfg, device)
    state = analytic_state(mesh)
    for panel, v in enumerate(state):
        w = v["hydro_w"]
        w[kICY] = 0.001
        w[kICY + 1] = 0.0002
        v["scalar_r"] = torch.full_like(w[:2], 0.25)
        v["scalar_r"][1] = 0.01 * (panel + 1)
    interior(mesh.blocks[1], state[1]["hydro_w"][kIPR])[0, 2, 4] += 100.0
    state, _ = mesh.initialize(state)

    def totals():
        integrals = []
        for block, v in zip(mesh.blocks, state):
            u = interior(block, block.total_u(v)).double()
            s = interior(block, v["scalar_s"]).double()
            vol = interior(block, block.module("coord").cell_volume()).double()
            assert (s >= 0).all() and torch.isfinite(u).all()
            assert (s[0] / u[kIDN] / 0.25 - 1).abs().max() < 2e-6
            rows = torch.stack([u[kIDN], u[kICY:].sum(0), *s])
            integrals.append((rows * vol).flatten(1).sum(1))
        return torch.stack(integrals).sum(0)

    initial = totals()
    for cycle in range(1, 4):
        mesh.set_cycle(cycle)
        step(mesh, state, 1.0)
        torch.testing.assert_close(totals(), initial, rtol=2e-6, atol=0)
    print(f"PASS {device} coupled moist six-panel budgets", flush=True)


if __name__ == "__main__":
    devices = ["cpu"] + (["cuda"] if build_has_cuda() else [])
    for device in devices:
        coupled_sphere(device)
    cases = list(itertools.product(("hllc", "lmars"), ("weno5", "wenoz"), (0,)))
    cases.extend([("hllc", "wenoz", 9), ("lmars", "weno5", 1)])
    for device, (solver, recon, scheme) in itertools.product(devices, cases):
        rest = evolve(device, solver, recon, True, False, scheme)
        assert torch.count_nonzero(rest) == 0
        plain = evolve(device, solver, recon, False, True, scheme)
        filtered = evolve(device, solver, recon, True, True, scheme)
        assert (filtered[5] - plain[5]).abs().max() > 0
        print(
            f"PASS {device} {solver} {recon} VIC={scheme} rest and panel pulse",
            flush=True,
        )
