"""Column advection, geometry, export and budget checks for split settling."""
import tempfile
import unittest

import torch
import yaml
import snapy

from cuda_build import build_has_cuda
from snapy.sedimentation import ColumnSettling, _remap
from test_eb_sedimentation import (
    column_deck,
    flat_floor,
    hydrostatic_state,
    make_block,
    try_install,
)


def block_from(cfg, device="cpu"):
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
        yaml.safe_dump(cfg, f)
        f.flush()
        block = snapy.MeshBlock(snapy.MeshBlockOptions.from_yaml(f.name))
    block.to(torch.device(device))
    return block


class TestSettling(unittest.TestCase):
    def setUp(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.block = make_block(tmp, sed=False)
        self.set_state()

    def set_state(self):
        self.sl = tuple(self.block.part((0, 0, 0), False))
        self.u = torch.zeros_like(self.block.buffer("hydro.D"))
        self.u[0] = 1.0
        self.u[5] = 0.002
        self.u[self.sl][6, ..., 5] = 0.01
        self.u[4] = 1.0e5

    def op(self, method, bottom="outflow", cfl=0.9):
        return ColumnSettling(
            self.block, "cloud", 10.0, method=method, bottom=bottom, cfl=cfl
        )

    def test_two_and_a_half_layers(self):
        op = self.op("semi-lagrangian")
        exported = op.advance(self.u, 25.0)
        x = self.u[self.sl][6]
        exact = torch.zeros_like(x)
        exact[..., 2:4] = 0.005
        torch.testing.assert_close(x, exact, rtol=0.0, atol=1.0e-15)
        self.assertFalse(exported.any())

    def test_one_cell_substeps(self):
        # Four substeps of CFL=1 reproduce a four-cell translation.
        op = self.op("substep", cfl=1.0)
        self.assertFalse(op.advance(self.u, 40.0).any())
        x = self.u[self.sl][6]
        exact = torch.zeros_like(x)
        exact[..., 1] = 0.01
        torch.testing.assert_close(x, exact, rtol=0.0, atol=1.0e-15)

    def test_small_cfl(self):
        other = self.u.clone()
        self.op("substep").advance(other, 6.0)
        self.op("semi-lagrangian").advance(self.u, 6.0)
        torch.testing.assert_close(other, self.u, rtol=1.0e-13, atol=1.0e-12)

    def test_subcycle_equivalence(self):
        other = self.u.clone()
        op = self.op("substep", cfl=0.75)
        out = op.advance(self.u, 60.0)
        expected = sum(op.advance(other, 7.5) for _ in range(8))
        torch.testing.assert_close(other, self.u)
        torch.testing.assert_close(expected, out)

    def test_column_budgets_and_halos(self):
        self.check_budgets()

    def test_stretched_panel(self):
        cfg = column_deck(sed=False)
        cfg["geometry"] = {
            "type": "gnomonic-equiangle",
            "bounds": {
                "x1min": 1000.0,
                "x1max": 3400.0,
                "x2min_pi": -0.25,
                "x2max_pi": 0.25,
                "x3min_pi": -0.25,
                "x3max_pi": 0.25,
            },
            "cells": {"nx1": 24, "nx2": 4, "nx3": 4, "nghost": 3, "x1rat": 1.03},
        }
        for device in ["cpu", "cuda"] if build_has_cuda() else ["cpu"]:
            with self.subTest(device=device):
                self.block = block_from(cfg, device)
                self.set_state()
                self.check_budgets()

    def check_budgets(self):
        torch.manual_seed(123)
        u = self.u[self.sl]
        u[6] = 0.004 * torch.rand_like(u[6])
        u[1:4] = torch.randn_like(u[1:4])
        u[4] += 1.0e4 * torch.rand_like(u[4])
        for method in ("substep", "semi-lagrangian"):
            for bottom in ("closed", "outflow"):
                with self.subTest(method=method, bottom=bottom):
                    state = self.u.clone()
                    op = self.op(method, bottom)

                    def totals():
                        x = state[self.sl]
                        rho = x[0] + x[5:].sum(0)
                        budget = torch.cat(
                            (x[6:7], x[1:4], (x[4] + rho * op.phi)[None])
                        )
                        return (budget * op.volume).sum(-1)

                    initial = totals()
                    out = op.advance(state, 53.0)
                    torch.testing.assert_close(
                        totals() + out, initial, rtol=3.0e-14, atol=1.0e-10
                    )
                    self.assertTrue((state[self.sl][6] >= 0.0).all())
                    self.assertEqual(bool(out[0].any()), bottom == "outflow")
                    self.assertTrue(torch.equal(state[[0, 5]], self.u[[0, 5]]))
                    state[self.sl].copy_(u)
                    self.assertTrue(torch.equal(state, self.u))

    def test_complete_fallout(self):
        for bottom in ("closed", "outflow"):
            x = self.u.clone()
            out = self.op("semi-lagrangian", bottom).advance(x, 300.0)
            mass = x[self.sl][6]
            self.assertFalse(mass[..., 1:].any())
            self.assertTrue(
                torch.allclose(out[0] + 100.0 * mass[..., 0], torch.ones_like(out[0]))
            )
            self.assertEqual(bool(out[0].any()), bottom == "outflow")

    def test_nonuniform_spherical_overlap(self):
        # Translate shells [10,11], [11,13], [13,17] down by 2 m.
        f = torch.tensor([0.0, 1.0, 3.0, 7.0], dtype=torch.float64)
        w = _remap(f, 2.0, 10.0)
        p = (12**3 - 11**3) / (13**3 - 11**3)
        q = (15**3 - 13**3) / (17**3 - 13**3)
        exact = w.new_tensor([[1, 0, 0, 0], [p, 1 - p, 0, 0], [0, 0, q, 1 - q]])
        torch.testing.assert_close(w, exact, rtol=1.0e-14, atol=1.0e-15)

    def test_reference_installed_after_construction(self):
        for mode in ("anomaly", "perturbation"):
            with self.subTest(mode=mode):
                cfg = column_deck(sed=False)
                cfg["dynamics"][mode] = True
                if mode == "perturbation":
                    cfg["dynamics"]["reference-column"] = {
                        "pressure": 1.0e5,
                        "temperature": [250.0],
                    }
                block = block_from(cfg)
                fall = ColumnSettling(block, "cloud", 5.0)
                state, _ = block.initialize({"hydro_w": hydrostatic_state(block, None)})
                self.assertTrue(block.anomaly())
                u = state["hydro_u"]
                before = u.clone()
                with self.assertRaisesRegex(ValueError, "total-state"):
                    fall.advance(u, 50.0)
                self.assertTrue(torch.equal(u, before))
                with self.assertRaisesRegex(ValueError, "total-state"):
                    ColumnSettling(block, "cloud", 5.0)

    def test_embedded_guard(self):
        op = self.op("substep")
        try_install(self.block, flat_floor(self.block, 450.0))
        with self.assertRaisesRegex(ValueError, "cut cells"):
            op.advance(self.u, 1.0)
        with self.assertRaisesRegex(ValueError, "cut cells"):
            self.op("semi-lagrangian")

    def test_unsupported_columns(self):
        cfg = column_deck(sed=False)
        cfg["reference-state"]["use-h2-cp"] = True
        with self.assertRaisesRegex(ValueError, "constant heat"):
            ColumnSettling(block_from(cfg), "cloud", 1.0)
        self.block.options.layout().pz(2)
        with self.assertRaisesRegex(ValueError, "complete x1"):
            self.op("substep")

    def test_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            native = make_block(tmp, sed=True)
            with self.assertRaisesRegex(ValueError, "native"):
                ColumnSettling(native, "cloud", 1.0)
        with self.assertRaisesRegex(ValueError, "condensate"):
            ColumnSettling(self.block, "vapor", 1.0)
        with self.assertRaises(ValueError):
            self.op("substep", cfl=1.1)
        op = self.op("semi-lagrangian")
        before = self.u.clone()
        self.assertFalse(op.advance(self.u, 0.0).any())
        with self.assertRaises(ValueError):
            op.advance(self.u, float("nan"))
        self.assertTrue(torch.equal(self.u, before))
        with self.assertRaisesRegex(ValueError, "FP64"):
            op.advance(self.u.float(), 1.0)
        for value, message in ((-1.0e-30, "negative"), (float("nan"), "nonfinite")):
            self.u[self.sl][6, ..., 0] = value
            with self.assertRaisesRegex(ValueError, message):
                op.advance(self.u, 1.0)


if __name__ == "__main__":
    unittest.main()
