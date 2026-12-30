"""A species repair at a stage's entry reaches the neighbour's ghosts.

U->W at the stage entry limits the stored state in place. A negative vapor is
repaid by its column, owned cells only, so a block across a shared face must see
the repaired column too, or the two blocks compute different fluxes there and
mass is not conserved. Two blocks of 2 x 2 cells in a closed box, one bad cell
against their interface: both blocks' mass and species fluxes on the shared face
are bitwise equal, and the total mass changes by round-off only (the repair
itself conserves the column). The same for the attempt a retry accepts, whose
state the redo's restore has repaired. Without a bad cell both hold on main.
Then 2 x 2 such blocks in a box periodic in x2 and x3, the bad cell in a corner
of its block: every x2 and x3 face is shared, interfaces and wraps alike.

  python test_entry_limiter_block_face.py
"""
import os
import tempfile

import torch
import yaml

from cuda_build import build_has_cuda

DECK = """
reference-state: {Tref: 300., Pref: 1.0e+5}
species:
  - {name: dry, composition: {O: 0.42, N: 1.56, Ar: 0.01}, cv_R: 2.5}
  - {name: vapor, composition: {H: 2, O: 1}, cv_R: 2.5, u0_R: 0.}
  - {name: cloud, composition: {H: 2, O: 1}, cv_R: 9.0, u0_R: -3430.}
reactions:
  - {equation: vapor <=> cloud, type: nucleation, rate-constant: {formula: h2o_ideal}}
geometry:
  type: cartesian
  bounds: {x1min: 0., x1max: 2.0e+3, x2min: 0., x2max: 4.0e+3, x3min: 0., x3max: 1.}
  cells: {nx1: 2, nx2: 4, nx3: 1, nghost: 1}
distribute: {layout: slab, nb2: 2, nb3: 1, blocks_per_process: 2, verbose: false}
dynamics:
  equation-of-state: {type: ideal-moist, limiter: true, density-floor: 1.0e-10,
                      pressure-floor: 1.0e-10}
  reconstruct: {vertical: {type: dc}, horizontal: {type: dc}}
  riemann-solver: {type: hllc}
boundary-condition:
  external: {x1-inner: reflecting, x1-outer: reflecting, x2-inner: reflecting,
             x2-outer: reflecting}
integration: {type: rk3, cfl: 0.5, implicit-scheme: 0, ncycle_out: 0}
"""
ROWS = {"dry": 0, "vapor": 5, "cloud": 6}


PERIODIC = """
geometry:
  bounds: {x1min: 0., x1max: 2.0e+3, x2min: 0., x2max: 4.0e+3, x3min: 0., x3max: 4.0e+3}
  cells: {nx1: 2, nx2: 4, nx3: 4, nghost: 1}
distribute: {nb3: 2, blocks_per_process: 4}
boundary-condition:
  external: {x2-inner: periodic, x2-outer: periodic, x3-inner: periodic, x3-outer: periodic}
"""


def deck(periodic):
    d = yaml.safe_load(DECK)
    for key, value in yaml.safe_load(PERIODIC).items() if periodic else ():
        for k, v in value.items():
            d[key][k] = {**d[key][k], **v} if isinstance(v, dict) else v
    return d


def shared_faces(blocks, rows, periodic):
    """[(one block's copy, the other's)] of the fluxes on the shared faces"""
    if not periodic:
        return [tuple(b.buffer("hydro.F2")[rows, 0, j, 1:3].clone()
                      for b, j in zip(blocks, (3, 1)))]
    at = {tuple(b.get_layout().loc_of(r)[:2]): b for r, b in enumerate(blocks)}
    out = []
    for (x, y), b in at.items():
        for name, dim, peer in (("hydro.F2", 2, at[1 - x, y]), ("hydro.F3", 1, at[x, 1 - y])):
            out.append(tuple(q.buffer(name)[rows].select(dim, i)[:, 1:3, 1:3].clone()
                             for q, i in ((b, 3), (peer, 1))))
    return out


def step(device, bad, redo, periodic=False):
    """per stage of the accepted step, both blocks' fluxes on each shared face;
    the relative change of the total mass over the step"""
    from snapy import Mesh, MeshOptions

    os.environ["DEVICE"], os.environ["DEVICE_ID"] = device, "0"
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(deck(periodic), f)
    try:
        op = MeshOptions.from_yaml(f.name)
    finally:
        os.unlink(f.name)
    op.blocks_per_process(deck(periodic)["distribute"]["blocks_per_process"])
    op.block().redo(redo)
    mesh, state = Mesh(op), []
    for b in mesh.blocks:
        b.to(torch.device(device))
        w = b.module("hydro").buffer("D").double().clone().zero_()
        w[0], w[2], w[4], w[5] = 1.0, 20.0, 1.0e5, 0.01
        w[3] = 10.0 if periodic else 0.
        state.append({"hydro_w": w})
    state = mesh.initialize(state)
    state = state[0] if isinstance(state, tuple) else state
    ks = slice(1, 3) if periodic else slice(0, 1)
    owned = lambda t: t[:, ks, 1:3, 1:3]
    if bad:  # the first block's cell against the interface; the one below repays it
        state[0]["hydro_u"][ROWS["vapor"], ks.stop - 1, 2, 2] = -1.0e-3
        mesh.exchange_ghost_zones(state)
    rows = list(ROWS.values())
    total = lambda: sum(owned(v["hydro_u"])[rows].sum().item() for v in state)
    before, attempts, err = total(), 0, 1
    while err > 0:
        attempts, faces = attempts + 1, []
        for s in range(3):
            mesh.forward(state, 1.0, s)
            faces += shared_faces(mesh.blocks, rows, periodic)
        err = mesh.check_redo(state)
    assert err == 0 and attempts == (2 if bad and redo else 1), (err, attempts)
    return faces, (total() - before) / before


def main():
    failures = 0
    for device in ("cpu", "cuda") if build_has_cuda() else ("cpu",):
        for periodic, bad, redo in ((p, b, r) for p in (False, True) for b, r in (
                (False, False), (True, False), (True, True))):
            faces, change = step(device, bad, redo, periodic)
            jump = max((left - right).abs().max().item() for left, right in faces)
            same = all(torch.equal(left, right) for left, right in faces)
            # 8 or 32 cells and three rows summed twice: a few roundings
            ok = same and abs(change) < (256 if periodic else 64) * 2.0**-53
            failures += not ok
            what = "2 x 2 periodic" if periodic else "2 blocks"
            print(f"{'ok  ' if ok else 'FAIL'} {device} {what}, bad cell {bad}, redo {redo}: "
                  f"largest jump on a shared face {jump:.2e} kg/m2/s, "
                  f"relative change of the total mass {change:+.1e}")
    assert not failures, f"{failures} case(s): two blocks' fluxes differ or mass is not conserved"
    print("PASSED")


if __name__ == "__main__":
    main()
