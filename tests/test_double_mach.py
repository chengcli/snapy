"""Check the moving shock, the strip interface and the production RK2 control."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def check(binary, deck, device):
    ny = 32
    nx = 4 * ny
    with tempfile.TemporaryDirectory() as tmp:

        def evolve(mode, strip=ny):
            field = Path(tmp) / (mode + ".f64")
            cmd = [str(binary), str(deck), device, mode, str(ny), "0", "0", str(strip), str(field)]
            result = subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE)
            (report,) = (
                json.loads(row) for row in result.stdout.splitlines() if row.startswith("{")
            )
            assert report["steps"] == 205 and report["time"] == 0.2
            assert report["p_min"] > 0 and report["rho_min"] > 0
            return np.fromfile(field, dtype=np.float64).reshape(ny, nx)

        base = evolve("fp64")
        # The undisturbed incident shock near the top advances at 20/sqrt(3)
        # along x. The strong reflected shock compresses gas above rho=8.
        for j in (ny - 5, ny - 3):
            y = (j + 0.5) / ny
            front = (np.flatnonzero(base[j] > (1.4 + 8) / 2)[-1] + 1) / ny
            assert abs(front - (1 / 6 + (y + 4) / np.sqrt(3))) < 2 / ny
        assert base[: ny // 4].max() > 14
        np.testing.assert_allclose(base[:, -4:], 1.4, rtol=1e-8)
        np.testing.assert_allclose(evolve("mesh-fp64"), base, rtol=1e-10)
        mixed = evolve("mixed")
        np.testing.assert_allclose(evolve("mixed", 8), mixed, rtol=1e-10)
        production = evolve("mesh-fp32")
        for density in (mixed, evolve("fp32"), production):
            np.testing.assert_allclose(density, base, rtol=2e-4)
        # The full RK trajectory exposes rounding in the conserved carry that
        # the pointwise shock tolerance alone would miss.
        assert np.abs(production - base).sum() / base.sum() < 1.5e-7


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("deck", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    check(args.binary.resolve(), args.deck.resolve(), args.device)
    print("Double Mach reflection checks passed")
