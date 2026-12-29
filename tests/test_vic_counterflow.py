"""Regression for integration/vic-cancel-counterflow.

Run as a single rank. No reactions, sedimentation or external heat.
The two sides of a stationary contact have the same temperature and pressure.
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import snapy
import yaml
from cuda_build import build_has_cuda, skip
from test_eb_sedimentation import flat_floor, hydrostatic_state

KEY = "vic-cancel-counterflow"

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


def make_mesh(cfg):
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as deck:
        yaml.safe_dump(cfg, deck)
        deck.flush()
        return snapy.Mesh(snapy.MeshOptions.from_yaml(deck.name))


def contact(device, cfg, trace=None, enabled=True):
    if enabled is not None:
        cfg["integration"][KEY] = enabled
    if trace is not None:
        cfg["species"].append(
            dict(name="CH4", composition={"C": 1, "H": 4}, cv_R=3.0, phase="gas")
        )
    mesh = make_mesh(cfg)
    block = mesh.blocks[0]
    block.to(torch.device(device))
    assert block.module("hydro.icorr").options.cancel_counterflow() == bool(enabled)
    sl = tuple(block.part((0, 0, 0), False))
    w = torch.zeros_like(dict(block.named_buffers())["hydro.D"])[sl].contiguous()
    w[6, ..., :24], w[6, ..., 24:] = 0.65, 0.05
    md = 0.85 * 0.002016 + 0.15 * 0.004002602
    w[5] = (1 - w[6]) * (0.15 * 0.004002602 / md)
    w[4] = 1.0e5
    if trace is not None:
        # Absent at the contact, but present elsewhere in the same column.
        w[7, ..., 5:10] = trace
        w[5:7] *= 1 - w[7]
    eos = block.module("hydro.eos")
    w[0] = 1.0
    w[0] = eos.compute("W->T", (w,)) / 348.0
    return mesh, block, sl, w


def initialize(mesh, w):
    seed = torch.nn.functional.pad(w, (3, 3, 3, 3, 0, 0), mode="replicate")
    return mesh.initialize([{"hydro_w": seed}])[0]


@torch.no_grad()
def check_contact(device, trace=None, enabled=True):
    mesh, block, sl, w = contact(device, yaml.safe_load(CASE), trace, enabled)
    eos = block.module("hydro.eos")
    w[1:4] = 5.0e-5 * torch.randn(
        w[1:4].shape, dtype=w.dtype, generator=torch.Generator().manual_seed(12)
    )
    state = initialize(mesh, w)
    rows = [0, *range(5, w.shape[0])]
    initial_u = state[0]["hydro_u"][sl][rows]

    def totals():
        return state[0]["hydro_u"][sl][rows + [4]].sum((1, 2, 3))

    initial = totals()
    peak = 0.0
    for step in range(32 if enabled else 1):
        mesh.set_cycle(step + 1)
        assert float(mesh.max_time_step(state)) >= 110.0
        for stage in range(3):
            mesh.forward(state, 110.0, stage)
            if enabled and step == stage == 0:
                # Average away the periodic horizontal flux. Check that the
                # actual register received the same correction as the cells.
                _, k, j, i = sl
                flux = block.buffer("hydro.F1")[rows, k, j, i.start : i.stop + 1]
                du = state[0]["hydro_u"][sl][rows] - initial_u
                torch.testing.assert_close(
                    du.mean((1, 2)),
                    -110.0 / 500.0 * flux.diff().mean((1, 2)),
                    atol=1.0e-14,
                    rtol=1.0e-10,
                )
        assert not mesh.check_redo(state)
        u = state[0]["hydro_u"]
        assert u[sl][rows].min() >= 0
        prim = eos.compute("U->W", (u,))
        temp = eos.compute("W->T", (prim,))[sl[1:]]
        assert torch.isfinite(temp).all()
        peak = max(peak, float((temp - 348.0).abs().max()))
        assert peak < 0.05, (step + 1, peak)
        torch.testing.assert_close(totals(), initial, atol=0.0, rtol=1.0e-11)
    print(device, enabled, trace, "max temperature error (K)", peak)
    return u[sl].clone()


@torch.no_grad()
def check_filter_exchange(device):
    # At CFL 1.2 the filter is active but the horizontal stress is unchanged,
    # so both runs have the same first solve in this RK stage.
    def flux(active):
        cfg = yaml.safe_load(CASE)
        cfg["integration"]["cfl"] = 1.2
        cfg["dynamics"]["acoustic-filter"] = active
        cfg["forcing"]["const-gravity"]["grav1"] = -10.0
        cfg["geometry"]["bounds"]["x2max"] = 8 * 18000.0
        mesh, block, sl, w = contact(device, cfg)
        w = snapy.balance_column(w, w.new_full((48,), 500.0), 10.0)[0]
        w[1] = 0.1
        w[2, ..., ::4, :24] = 0.5
        w[2, ..., 2::4, :24] = -0.5
        state = initialize(mesh, w)
        mesh.set_cycle(1)
        assert mesh.max_time_step(state) >= 10.0
        mesh.forward(state, 10.0, 0)
        _, k, j, i = sl
        return block.buffer("hydro.F1")[[0, 5, 6], k, j, i.start + 24].clone()

    first = flux(False)
    delta = flux(True) - first
    # The horizontal filter posts no x1 flux. At this unclamped contact the
    # extra x1 transfer must carry the upwind water fraction of the second solve.
    mass = delta.sum(0)
    assert ((mass * first.sum(0) < 0) & (mass.abs() > 1e-6)).any()
    expected = torch.where(mass > 0, 0.65 * mass, 0.05 * mass)
    torch.testing.assert_close(delta[2], expected, rtol=1e-8, atol=1e-13)


class Guards(unittest.TestCase):
    def test_setup(self):
        for section, values, reason in (
            ("integration", {KEY: "typo"}, "boolean"),
            ("integration", {"implicit-scheme": 0}, "implicit-scheme"),
            ("integration", {"implicit-scheme": 9}, "implicit-scheme"),
            ("integration", {"implicit-precision": "float32"}, "FP64"),
            ("dynamics", {"precision": "float32"}, "FP64"),
            ("dynamics", {"anomaly": True}, "total state"),
            (
                "dynamics",
                {
                    "perturbation": True,
                    "reference-column": {"pressure": 1.0e5, "temperature": [348.0]},
                },
                "total state",
            ),
            ("dynamics", {"disable-flux-x1": True}, "x1 flux"),
            (
                "dynamics",
                {"equation-of-state": {"type": "moist-mixture"}},
                "ideal-moist",
            ),
            ("forcing", {"diffusion": {"nu_iso": 1.0, "kappa_iso": 1.0}}, "diffusion"),
            ("scalar", {"names": ["dye"], "nvar": 1}, "passive scalars"),
        ):
            cfg = yaml.safe_load(CASE)
            cfg["integration"][KEY] = True
            cfg.setdefault(section, {}).update(values)
            if values.get("perturbation"):
                cfg["forcing"]["const-gravity"]["grav1"] = -9.8
            with self.subTest(values=values), self.assertRaisesRegex(
                RuntimeError, KEY + ".*" + reason
            ):
                make_mesh(cfg)

    def test_settling(self):
        cfg = yaml.safe_load(
            Path(__file__).with_name("test_reference_column.yaml").read_text()
        )
        cfg["dynamics"]["perturbation"] = False
        cfg["integration"].update({KEY: True, "implicit-scheme": 1})
        cfg["sedimentation"] = {
            "radius": {},
            "density": {},
            "const-vsed": {"H2O(l)": -2.0},
        }
        with self.assertRaisesRegex(RuntimeError, KEY + ".*sedimentation"):
            make_mesh(cfg)

    def test_late_switch(self):
        for scheme, reason in ((9, "implicit-scheme"), (1, "FP64")):
            cfg = yaml.safe_load(CASE)
            cfg["integration"]["implicit-scheme"] = scheme
            mesh = make_mesh(cfg)
            b = mesh.blocks[0]
            state, _ = mesh.initialize([{"hydro_w": hydrostatic_state(b, None)}])
            options = b.module("hydro.icorr").options
            options.cancel_counterflow(True)
            if scheme == 1:
                options.precision("float32")
            with self.assertRaisesRegex(RuntimeError, KEY + ".*" + reason):
                mesh.forward(state, 1.0, 0)

    def test_empty_correction(self):
        for case in ("dry", "single-layer"):
            cfg = yaml.safe_load(CASE)
            cfg["integration"].update({KEY: True, "implicit-scheme": 9})
            if case == "dry":
                cfg["species"] = cfg["species"][:1]
            else:
                cfg["geometry"]["cells"]["nx1"] = 1
            make_mesh(cfg)  # no species or no internal x1 face, so no correction

    def test_late_boundary(self):
        cfg = yaml.safe_load(CASE)
        cfg["integration"][KEY] = True
        mesh = make_mesh(cfg)
        b = mesh.blocks[0]
        with self.assertRaisesRegex(RuntimeError, KEY + ".*embedded"):
            b.set_embedded_boundary(flat_floor(b, 750.0))


def test_contact():
    torch.set_num_threads(1)
    device = "cuda" if "--cuda" in sys.argv else os.environ.get("DEVICE", "cpu")
    if device.startswith("cuda") and not build_has_cuda():
        skip("requires a CUDA build and device")
    assert torch.equal(
        check_contact(device, enabled=None), check_contact(device, enabled=False)
    )
    for trace in (None, 1.0e-6, 1.0e-3):
        check_contact(device, trace)
    check_filter_exchange(device)


if __name__ == "__main__":
    test_contact()
    if "--cuda" not in sys.argv:
        unittest.main()
