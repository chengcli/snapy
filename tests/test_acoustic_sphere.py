"""Exercise opt-in filtering separately from the default sphere regressions."""

import itertools

import torch
from test_pert_sphere import build_or_red, deck, interior, kIPR, rest_state, step


def evolve(device, solver, recon, active, pulse):
    cfg = deck(
        **{
            "dynamics/precision": "float32",
            "dynamics/acoustic-filter": active,
            "dynamics/riemann-solver/type": solver,
            "dynamics/reconstruct/vertical/type": recon,
            "dynamics/reconstruct/horizontal/type": recon,
            "integration/execution": "eager",
            "integration/cfl": 1.2,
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


if __name__ == "__main__":
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for device, solver, recon in itertools.product(
        devices, ("hllc", "lmars"), ("weno5", "wenoz")
    ):
        rest = evolve(device, solver, recon, True, False)
        assert torch.count_nonzero(rest) == 0
        plain = evolve(device, solver, recon, False, True)
        filtered = evolve(device, solver, recon, True, True)
        assert (filtered[5] - plain[5]).abs().max() > 0
        print(f"PASS {device} {solver} {recon} rest and panel pulse", flush=True)
