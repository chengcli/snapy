"""CPU regression for FP64 moist VIC with SNAP_VIC_CANCEL_COUNTERFLOW=ON.

Run as a single rank. No reactions, gravity, sedimentation or external heat.
The two sides of a stationary contact have the same temperature and pressure.
"""
from pathlib import Path
import tempfile

import torch
import snapy

CASE = """
reference-state: {Tref: 0., Pref: 100000.}
species:
- {name: H2, composition: {H: 2}, cv_R: 2.5, phase: gas}
- {name: He, composition: {He: 1}, cv_R: 1.5, phase: gas}
- {name: H2O, composition: {H: 2, O: 1}, cv_R: 3., phase: gas}
geometry:
  type: cartesian
  bounds: {x1min: 0., x1max: 24000., x2min: 0., x2max: 6400000., x3min: 0., x3max: 1.}
  cells: {nx1: 48, nx2: 8, nx3: 1, nghost: 3}
distribute: {layout: slab, backend: gloo, nb2: 1, nb3: 1, blocks_per_process: 1}
dynamics:
  precision: float64
  equation-of-state: {type: ideal-moist, density-floor: 1.e-10, pressure-floor: 1.e-10, limiter: true}
  reconstruct:
    vertical: {type: weno5, scale: true, shock: true}
    horizontal: {type: weno5, scale: true, shock: true}
  riemann-solver: {type: hllc}
boundary-condition:
  external:
    x1-inner: reflecting
    x1-outer: reflecting
    x2-inner: periodic
    x2-outer: periodic
    x3-inner: periodic
    x3-outer: periodic
integration: {type: rk3, cfl: 0.3, implicit-scheme: 1, nlim: -1, tlim: 1.e9, ncycle_out: 0, execution: eager}
forcing: {const-gravity: {grav1: 0.}}
outputs: []
"""


@torch.no_grad()
def check_contact():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        deck = Path(tmp) / "contact.yaml"
        deck.write_text(CASE)
        mesh = snapy.Mesh(snapy.MeshOptions.from_yaml(str(deck)))
    block = mesh.blocks[0]
    block.to(torch.device("cpu"))
    sl = tuple(block.part((0, 0, 0), False))
    w = torch.zeros_like(dict(block.named_buffers())["hydro.D"])[sl].contiguous()
    w[6, ..., :24], w[6, ..., 24:] = 0.65, 0.05
    md = 0.85 * 0.002016 + 0.15 * 0.004002602
    w[5] = (1 - w[6]) * (0.15 * 0.004002602 / md)
    w[4] = 1.e5
    w[0] = w[4] / (8.31446261815324 * 348. * ((1 - w[6]) / md + w[6] / 0.018015))
    w[1:4] = 5.e-5 * torch.randn(w[1:4].shape, dtype=w.dtype,
                                 generator=torch.Generator().manual_seed(12))
    seed = torch.nn.functional.pad(w, (3, 3, 3, 3, 0, 0), mode="replicate")
    state, _ = mesh.initialize([{"hydro_w": seed}])
    eos = block.module("hydro.eos")

    def totals():
        return state[0]["hydro_u"][sl][[0, 5, 6, 4]].sum((1, 2, 3))

    initial = totals()
    peak = 0.
    for step in range(32):
        mesh.set_cycle(step + 1)
        assert float(mesh.max_time_step(state)) >= 110.
        for stage in range(3):
            mesh.forward(state, 110., stage)
        assert not mesh.check_redo(state)
        u = state[0]["hydro_u"]
        assert u[sl][[0, 5, 6]].min() > 0
        prim = eos.compute("U->W", (u,))
        temp = eos.compute("W->T", (prim,))[sl[1:]]
        assert torch.isfinite(temp).all()
        peak = max(peak, float((temp - 348.).abs().max()))
        assert peak < 0.05, (step + 1, peak)
        torch.testing.assert_close(totals(), initial, atol=0., rtol=1.e-11)
    print("max temperature error (K)", peak)


if __name__ == "__main__":
    check_contact()
