"""The face_flux output: its files close the budget of any box of cells.

Six cubed-sphere panels in one process, ideal-moist with a vapor, a cloud and a
settling rain, no reactions, the EOS limiter on. face_flux_oracle.py reads the
files alone (no snapy) and forms the residual R of boxes of partial blocks away
from the x1 walls, across the reversed 1B-5R seam (an x3 face against an x2
face) and the 2B-5B seam (opposite normals), with one and 2 x 2 blocks per
panel. R is compared with the bound of docs/derivations/face-flux-budget.md,
B = B_state + B_register + B_sum, formed here stage by stage from the state and
the register's stage totals.

The CPU run ends with the same decks on one process and on two (Gloo): the files
are bitwise equal, with shared faces between the processes. That part alone, also
over UCX, and over UCX on two GPUs (skipped, before a process starts, with fewer):

  python test_face_flux.py [--device cpu|cuda]
  python test_face_flux.py --two-processes [--device cpu|cuda] [--backend gloo|ucx]
"""
import argparse
import glob
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time

import netCDF4
import numpy as np
import torch
import yaml

import face_flux_oracle as oracle
from cuda_build import build_has_cuda, skip

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = {  # (w0, w1, w2) per stage, as pyharp's
    "rk1": [(0., 1., 1.)],
    "rk2": [(0., 1., 1.), (.5, .5, .5)],
    "rk3": [(0., 1., 1.), (.75, .25, .25), (1 / 3, 2 / 3, 2 / 3)],
    "rk3s4": [(.5, .5, .5), (0., 1., .5), (2 / 3, 1 / 3, 1 / 6), (0., 1., .5)],
}
ICY = 5
# src/hydro/acoustic_filter.h:93: a species whose mass fraction is below it does
# not limit the acoustic filter's other transfers (#464)
TRACE = 2.**-52
POLAR_DT = 0.01  # s, far below the time step limit of the polar deck


def load(name):
    with open(os.path.join(HERE, name)) as f:
        return yaml.safe_load(f)


def sphere_deck(nb=1, scheme="rk3", precision="float64", execution="eager",
                face_flux=True, budget=False, dt=1.0, sed=True, implicit=0,
                perturbation=False, cfl=0.5):
    d = load("test_cubed_sphere_cell_volume.yaml")
    card = load("test_fix_vapor_volume.yaml")
    d["species"] = card["species"]
    # the kinetics name the clouds and are never run (no set_chemistry); without
    # the nucleation there is no saturation adjustment
    d["reactions"] = [r for r in card["reactions"] if r["type"] != "nucleation"]
    d["geometry"]["bounds"].update({"x1min": 6.0e6, "x1max": 6.02e6})
    d["geometry"]["cells"].update({"nx1": 10, "nx2": 12, "nx3": 12})
    d["distribute"].update({"nb2": nb, "nb3": nb, "blocks_per_process": 6 * nb * nb})
    d["dynamics"]["equation-of-state"].update({"type": "ideal-moist", "limiter": True})
    d["dynamics"]["precision"] = precision
    if perturbation:
        d["dynamics"].update({"perturbation": True, "reference-column": {
            "pressure": 1.0e5, "height": [6.0e6, 6.02e6], "temperature": [300., 300.]}})
    if cfl > 0.7:  # the 3-D filter acts above it
        d["dynamics"]["acoustic-filter"] = True
        d["integration"]["cfl"] = cfl
    if sed:
        d["sedimentation"] = {"radius": {}, "density": {}, "const-vsed": {"rain": -20.0}}
    d["integration"].update({"type": scheme, "implicit-scheme": implicit,
                             "execution": execution,
                             "execution-strict": execution == "cuda-graph"})
    d["outputs"] = [{"type": "face_flux", "dt": dt}] if face_flux else []
    if budget:
        d["outputs"].append({"type": "budget", "dt": dt})
    return d


class Run:
    def __init__(self, deck, device, redo=False, out_dir=None):
        from snapy import Mesh, MeshOptions

        os.environ["DEVICE"] = device
        gpu = int(os.environ.get("LOCAL_RANK", "0"))  # one per process
        os.environ["DEVICE_ID"] = str(gpu)
        self.dir = out_dir or tempfile.mkdtemp(prefix="face_flux_", dir=os.getcwd())
        path = os.path.join(self.dir, "deck.yaml")
        with open(path, "w") as f:
            yaml.safe_dump(deck, f)
        op = MeshOptions.from_yaml(path)
        op.blocks_per_process(deck["distribute"]["blocks_per_process"])
        op.block().redo(redo)
        op.block().output_dir(self.dir)
        op.block().basename("ff")
        self.weights = WEIGHTS[deck["integration"]["type"]]
        self.mesh = Mesh(op)
        self.blocks = list(self.mesh.blocks)
        self.device = torch.device(device, gpu) if device == "cuda" else torch.device(device)
        for b in self.blocks:
            b.to(self.device)
        self.time = 0.

    def close(self):
        shutil.rmtree(self.dir)

    def file(self, n, fid=0):
        return oracle.read(os.path.join(self.dir, f"ff.block*.out{fid}.{n:05d}.nc"))


def sphere_state(run, species=3, tracer=False, trace=False):
    """winds across every seam; trace: most of the cloud below TRACE"""
    state = []
    for b in run.blocks:
        c = b.module("coord")
        x3, x2, x1 = torch.meshgrid(*(c.buffer(f"x{d}v").double().cpu() for d in (3, 2, 1)),
                                    indexing="ij")
        s = (x1 - 6.0e6) / 2.0e4
        w = torch.zeros((ICY + species,) + tuple(x1.shape), dtype=torch.float64)
        w[0] = 1.16 * torch.exp(-(x1 - 6.0e6) * 1.16 * 10. / 1.0e5) \
            * (1. + 0.01 * torch.sin(3 * x2) * torch.cos(x3))
        w[4] = w[0] / 1.16 * 1.0e5
        w[1] = 0.5 * torch.sin(np.pi * s) * torch.cos(2 * x2)
        w[2] = 30. * torch.cos(x3)
        w[3] = 20. * torch.cos(2 * x2)
        if species:
            w[5] = 0.01 * (1. + 0.5 * s)
            w[6] = 0.002 * (1. + torch.sin(5 * x2 + 3 * x3))
            w[7] = 0.004 * (1. + 0.3 * torch.cos(4 * x3) * torch.cos(3 * x2))
            # nearly empty patches: the positivity limiter cuts faces of the seams
            edge = ((x2.abs() > 0.6) & (x3 > 0)) | ((x3.abs() > 0.6) & (x2 > 0))
            for row in (5, 7):
                w[row] = torch.where(edge, w[row] * 1.e-9, w[row])
            if trace:
                w[6] = torch.where(torch.sin(9 * x2 + 4 * x3) > -0.3, w[6] * 1.e-14, w[6])
        state.append({"hydro_w": w.to(run.device)})
        if tracer:
            state[-1]["scalar_r"] = (1. + 0.5 * torch.sin(4 * x2 + x3))[None].to(run.device)
    out = run.mesh.initialize(state)
    return out[0] if isinstance(out, tuple) else out


def owned(b, t, face=0):
    """a [..., nc3, nc2, nc1] tensor on the owned cells, or their x<face> faces"""
    c = b.options.coord()
    g, index = c.nghost(), [Ellipsis]
    for d in (3, 2, 1):  # an area holds one face more than the cells
        index.append(slice(g, g + getattr(c, f"nx{d}")() + (face == d)))
    return t[tuple(index)]


def mass_rows(t):
    return torch.cat([t[:1], t[ICY:]]).double()


class Bound:
    """the worst case of docs/derivations/face-flux-budget.md, per cell and per
    face, summed stage by stage beside the run"""

    def __init__(self, run, fp32=False, twin=None, files=None):
        """twin: the same run without the output, whose register totals lack the
        acoustic filter's transfers; files: read the grid there (a spherical-polar
        one has no accessor in Python)"""
        self.run, self.fp32, self.eps = run, fp32, 2.**-24 if fp32 else 2.**-53
        self.twin, self.moved = twin, {}  # {rank: the filter's part of xfer1..3}
        w1 = [w[1] for w in run.weights]
        self.later = [float(np.prod(w1[s + 1:])) for s in range(len(w1))]
        self.cell, self.gross, self.area, self.vol = [], [], [], []
        for r, b in enumerate(run.blocks):
            if files:
                self.vol.append(torch.tensor(files[r]["vol"], device=run.device))
                self.area.append([torch.tensor(files[r][f"area{d}"], device=run.device)
                                  for d in (1, 2, 3)])
                continue
            c = b.module("coord")
            self.vol.append(owned(b, c.cell_volume()).double())
            self.area.append([owned(b, getattr(c, f"face_area{d}")(), d).double()
                              for d in (1, 2, 3)])
        self.steps = 0
        self.u0 = self.us = None

    def __call__(self, when, s, dt, state):
        if when == "before":
            self.us = [mass_rows(owned(b, v["hydro_u"])).abs()
                       for b, v in zip(self.run.blocks, state)]
            if s == 0:
                self.u0 = self.us
                self.steps += 1
            return
        w0, w1, w2 = self.run.weights[s]
        for i, b in enumerate(self.run.blocks):
            u0, us = self.u0[i], self.us[i]
            totals = lambda r: [mass_rows(owned(r.blocks[i], r.blocks[i].buffer(f"hydro.F{d}"), d))
                                for d in (1, 2, 3)]

            def around(faces):
                """per cell, the sum of area * face value over its faces"""
                p = torch.zeros_like(u0)
                for d in (1, 2, 3):
                    f, ax = faces[d - 1] * self.area[i][d - 1], 4 - d
                    n = f.shape[ax]
                    p += f.narrow(ax, 0, n - 1) + f.narrow(ax, 1, n - 1)
                return p

            T = totals(self.run)
            Q = [torch.zeros_like(t) for t in T]
            if self.twin:
                plain = totals(self.twin)
                Q = [(t - f).abs() for t, f in zip(T, plain)]
                part = [self.later[s] * w2 * dt * (t - f) for t, f in zip(T, plain)]
                self.moved[i] = [a + b for a, b in zip(self.moved.get(i, [0.] * 3), part)]
                p = around([f.abs() for f in plain])
            else:
                p = around([t.abs() for t in T])
            T = [t.abs() for t in T]
            if self.fp32:
                e = ((2 + 5 * w1) * u0 + 5 * w1 * us) * self.vol[i] + 13 * w2 * dt * p
            else:
                e = 3 * (w0 * u0 + w1 * us) * self.vol[i] + 8 * w2 * dt * p
            G = [self.later[s] * w2 * dt * t for t in T]
            if self.twin:  # the filter: its kernel in the cells, its post on the faces
                ny = u0.shape[0] - 1
                e += (24 + ny if self.fp32 else 19 + ny) * w2 * dt * around(Q)
                k = 3 * len(self.run.weights) + 1 if self.fp32 else 2 * len(self.run.weights) + 1
                more = 18 + ny if self.fp32 else 14 + ny
                G = [g + self.later[s] * w2 * dt * (t + more * q) / k for g, t, q in zip(G, T, Q)]
            if len(self.cell) <= i:
                self.cell.append(torch.zeros_like(e))
                self.gross.append([torch.zeros_like(g) for g in G])
            self.cell[i] += self.later[s] * e
            for total, g in zip(self.gross[i], G):
                total += g

    def of(self, blocks, box, row):
        """(B_state, B_register, B_sum) of a box"""
        m, n = oracle.rows(blocks[0]).index(row), len(self.run.weights)
        N, e64 = self.steps, 2.**-53
        state = gross = ends = fixed = 0.
        for r, b in blocks.items():
            on, vol = box[r], b["vol"]
            state += self.cell[r][m].cpu().numpy()[on].sum()
            ends += (vol * (abs(b[f"u_end_{row}"]) + abs(b[f"u_start_{row}"])))[on].sum()
            fixed += (vol * abs(b[f"eoscorr_{row}"]))[on].sum()
            for d in (1, 2, 3):
                face = oracle.canonical_faces(blocks, box, r, d) != 0
                gross += (b[f"area{d}"] * self.gross[r][d - 1][m].cpu().numpy())[face].sum()
        return (self.eps * state, (3 * n + 1 if self.fp32 else 2 * n + 1) * self.eps * gross,
                e64 * ((N + 1) * gross + 2 * ends + (3 * n + 3 + N) * fixed))


def advance(run, state, dt, hook=None):
    """one accepted step (a rejected attempt is repeated); its retries"""
    for retry in range(10):
        for s in range(len(run.weights)):
            if hook:
                hook("before", s, dt, state)
            run.mesh.forward(state, dt, s)
            if hook:
                hook("after", s, dt, state)
        err = run.mesh.check_redo(state)
        assert err >= 0, "the retries ran out"
        if err == 0:
            run.time += dt
            return retry
    raise AssertionError("no accepted step")


SEAMS = {"1B-5R": (1, 2), "2B-5B": (2, 2)}  # reversed x3-x2; opposite normals


def boxes_of(blocks):
    """partial blocks off the x1 walls, either side of a seam and both"""
    for name, (panel, side) in SEAMS.items():
        for part, box in zip(("near", "far", "both"),
                             oracle.seam_box(blocks, panel, side, 3, (2, 10), (4, 8))):
            yield f"{name} {part}", box


def spoil(run, state):
    """negative vapor and rain at the boxes' lowest level, in columns whose
    cells below, outside the box, repay it; the ghosts follow. With 2 x 2 blocks
    some lie against an interface inside a panel: the entry limiter repairs the
    neighbour's ghost columns too, so both blocks compute one flux there (#474)."""
    for b, v in zip(run.blocks, state):
        u = owned(b, v["hydro_u"])
        n3, n2 = u.shape[1:3]
        k, j = torch.meshgrid(torch.arange(n3), torch.arange(n2), indexing="ij")
        for row in (ICY, ICY + 2):
            rich = (u[row].amin(-1) > 1e-4).cpu() & ((j + 2 * k) % 3 == 0)
            cell = u[row, :, :, 4]
            cell[rich.to(cell.device)] *= -0.5
    run.mesh.exchange_ghost_zones(state)


def check_seams(blocks, what):
    """both stored copies of every shared face agree bit for bit, once mapped"""
    copies = oracle.seam_copies(blocks)
    for kind in ("panel", "block"):
        some = [c for c in copies if c[0] == kind]
        off = [c for c in some if c[4]]
        print(f"  {what}: {kind} seams, {sum(c[4] for c in some)} of "
              f"{sum(c[5] for c in some)} face values differ")
        assert not off, off[:4]
        assert not some or all(max(c[7] for c in some if c[3] == row) > 0
                               for row in oracle.rows(blocks[0]))
    return copies


def gated(blocks):
    """only an FP64 state and, if there is one, an FP64 implicit solve can fail
    the budget, by the files' own metadata"""
    return all(b["@precision"].startswith("FP64 state")
               and b["@implicit_precision"] in ("none", "float64") for b in blocks.values())


def check_boxes(blocks, bound, what, corrected=()):
    """|R| <= B for every box and row of one interval; the correction is needed
    where it acts"""
    worst, gate = 0., gated(blocks)
    for name, box in boxes_of(blocks):
        for row in oracle.rows(blocks[0]):
            R, x = oracle.residual(blocks, box, row)
            own = oracle.local_residual(blocks, box, row)
            terms = bound.of(blocks, box, row)
            B = sum(terms)
            worst = max(worst, abs(R) / B, abs(own) / B)
            print(f"  {what} {name} {row}: R {R:.2e} (own copies {own:.2e}) kg, "
                  f"B {terms[0]:.1e} + {terms[1]:.1e} + {terms[2]:.1e}, "
                  f"|R|/B {abs(R) / B:.4f}, change {x['change']:.2e}, "
                  f"outflow {x['outflow']:.2e}, eoscorr {x['eoscorr']:.2e}")
            if gate:
                assert abs(R) <= B and abs(own) <= B, (what, name, row, R, own, terms)
                # the budget is not vacuous: the flux is far above the bound
                assert x["gross"] > 1e6 * B, (what, name, row, x, B)
            if row in corrected:
                bare, _ = oracle.residual(blocks, box, row, correction=False)
                clear = 1e6 if gate else 1e3  # an FP32 bound is 2^29 larger
                assert abs(bare) > clear * B, (what, name, row, "no correction", bare, B)
    print(f"  {what}: worst |R|/B {worst:.4f}")
    return worst


def closure(device, nb=1, scheme="rk3", execution="eager", bad=False, redo=False,
            steps=6, implicit=0, form=None, dt=1.):
    """chained intervals of three steps of the six-panel run; returns their files"""
    what = f"{device} {execution} {scheme} nb{nb}" + (" bad" if bad else "") \
        + (" redo" if redo else "") + (f" vic{implicit}" if implicit else "") \
        + (f" perturbation {form}" if form else "") + (f" dt{dt:g}" if dt != 1. else "")
    run = Run(sphere_deck(nb, scheme, execution=execution, dt=3. * dt, implicit=implicit,
                          perturbation=bool(form), precision=form or "float64"),
              device, redo=redo)
    state = sphere_state(run)
    assert run.mesh.max_time_step(state) > dt
    if bad:
        spoil(run, state)
    run.mesh.make_outputs(state, 0.)
    fp32 = form == "float32"
    files, bound, dry = [run.file(0)], Bound(run, fp32), 0.
    for n in range(steps):
        retries = advance(run, state, dt, bound)
        # the restore repairs the bad state, so the second attempt stands
        assert retries == (1 if bad and redo and n == 0 else 0), (what, n, retries)
        if implicit and dt > 1.:  # the dry limit's mark, cleared at every step's start
            dry = max(dry, *(b.buffer("hydro.icorr.dry_clamp_step").item() for b in run.blocks))
        run.mesh.make_outputs(state, run.time)
        if run.time % (3. * dt) == 0.:
            files.append(run.file(len(files)))
            last = files[-1]
            check_seams(last, what)
            for b in last.values():  # the settling part: rain, down, off the walls
                sed = b["sed1_rain"]
                assert (sed[..., 1:-1] < 0).any() and (sed <= 0).all()
                assert (sed[..., [0, -1]] == 0).all() and (b["xfer1_rain"][..., [0, -1]] == 0).all()
                assert not any(b[f"sed1_{row}"].any() for row in ("rho", "vapor", "cloud"))
            hit = ("vapor", "rain") if bad and len(files) == 2 else ()
            assert gated(last) == (not fp32)
            check_boxes(last, bound, what, hit)
            for r, b in last.items():
                assert b["@accepted_steps"] == 3 and b["@accepted_dt_sum"] == 3 * dt
                assert b["@interval_end"] == run.time == b["@interval_start"] + 3. * dt
                for row in oracle.rows(b):
                    assert (b[f"u_start_{row}"] == files[-2][r][f"u_end_{row}"]).all()
                    v = (b["vol"] * b[f"eoscorr_{row}"])
                    whole = oracle.fsum([v])
                    assert abs(whole - b["@amount"][f"eoscorr_{row}"]) <= \
                        1e-13 * np.abs(v).sum(), (what, row, whole)
            bound = Bound(run, fp32)
    report = run.mesh.execution_report() if execution == "cuda-graph" else None
    if report:  # captured once: neither a retry nor a write recaptures
        assert report["eager"] == 0 and report["captures"] == len(run.weights) * len(run.blocks), report
    if implicit and dt > 1.:
        # the implicit solve's donor limits cut species transfers (rain's, but for traces)
        # and no dry one: without a dry mark, the mass moved can miss the mass requested,
        # beyond round-off, only by what the species were cut
        miss = max(b.buffer("hydro.icorr.clamp_residual").item() for b in run.blocks)
        assert dry == 0., (what, "a dry transfer was limited")
        assert miss > 1e-4, (what, "no species transfer was limited", miss)
        print(f"  {what}: the donor limits cut species by up to {miss:.1e} of a face's mass "
              "transfer, dry gas not at all")
    # the positivity limiter cut fluxes, the settling share's included
    assert sum(int(b.buffer("hydro.positivity_hits")) for b in run.blocks) > 0
    final = [owned(b, v["hydro_u"]).cpu() for b, v in zip(run.blocks, state)]
    run.close()
    return files, final


def same(a, b, what):
    """two runs' files hold the same bits"""
    for fa, fb in zip(a, b, strict=True):
        assert fa.keys() == fb.keys()
        for r in fa:
            for name, v in fa[r].items():
                equal = (v == fb[r][name]).all() if isinstance(v, np.ndarray) else v == fb[r][name]
                assert equal, (what, "block", r, name)
    print(f"  {what}: bitwise equal")


def acoustic(device, nb=1, execution="eager", form=None, implicit=0, redo=False, tracer=False,
             bad=False, trace=False, cfl=1.2):
    """with the 3-D acoustic filter: the state is the plain run's at every stage,
    and the filter's transfers are in the files, so the boxes still close"""
    what = f"{device} {execution} nb{nb} filter" + (f" vic{implicit}" if implicit else "") \
        + (f" perturbation {form}" if form else "") + (" tracer" if tracer else "") \
        + (" bad" if bad else "") + (" trace" if trace else "") \
        + (f" cfl{cfl}" if cfl != 1.2 else "")
    fp32 = form == "float32"

    def deck(on):
        d = sphere_deck(nb, execution=execution, face_flux=on, dt=3., cfl=cfl,
                        implicit=implicit, perturbation=bool(form), precision=form or "float64")
        if tracer:  # the filter then runs after the tracers' transport
            d["scalar"] = {"nvar": 1, "names": ["dye"], "reconstruct": {"type": "weno5"},
                           "riemann-solver": {"type": "upwind"}}
        return d

    run, twin = Run(deck(True), device, redo=redo), Run(deck(False), device, redo=redo)
    state, plain = (sphere_state(r, tracer=tracer, trace=trace) for r in (run, twin))
    if bad:
        for r, v in ((run, state), (twin, plain)):
            spoil(r, v)
    run.mesh.make_outputs(state, 0.)
    bound = Bound(run, fp32, twin)
    for n in range(3):
        if redo and n == 1:  # a rejected attempt leaves nothing
            for r, v in ((run, state), (twin, plain)):
                for s in range(3):
                    r.mesh.forward(v, 300., s)
                assert r.mesh.check_redo(v) == 1, "the long step was accepted"
        for s in range(3):
            bound("before", s, 1., state)
            run.mesh.forward(state, 1., s)
            twin.mesh.forward(plain, 1., s)
            assert all(torch.equal(a[k], b[k]) for a, b in zip(state, plain)
                       for k in ("hydro_u", "hydro_w")), (what, "the output changed the state")
            bound("after", s, 1., state)
        assert run.mesh.check_redo(state) == 0 and twin.mesh.check_redo(plain) == 0
        run.time += 1.
        run.mesh.make_outputs(state, run.time)
    blocks = run.file(1)
    check_seams(blocks, what)
    assert gated(blocks) == (not fp32)
    check_boxes(blocks, bound, what, ("vapor", "rain") if bad else ())
    if execution == "cuda-graph":
        report = run.mesh.execution_report()
        assert report["eager"] == 0 and report["captures"] == 3 * len(run.blocks), report
    # the same boxes without the filter's part of xfer miss by far
    least = np.inf
    for name, box in boxes_of(blocks):
        for m, row in enumerate(oracle.rows(blocks[0])):
            lost = oracle.fsum([
                s[s != 0] * (b[f"area{d}"] * bound.moved[r][d - 1][m].cpu().numpy())[s != 0]
                for r, b in blocks.items() for d in (1, 2, 3)
                for s in [oracle.canonical_faces(blocks, box, r, d)]])
            least = min(least, abs(lost) / sum(bound.of(blocks, box, row)))
    # the worst-case FP32 bound can exceed the filter's part of a small box
    assert least > (0 if fp32 else 1e6), (what, least)
    print(f"  {what}: state bitwise equal without the output; every box needs the filter's "
          f"transfer, at least {least:.1e} B of it")
    run.close()
    twin.close()
    return [blocks]


def reached(device):
    """the trace run meets what #464 changed in the solver, the implicit runs above
    CFL 1.2 and in the perturbation form what #450 did; seen without the output"""
    # the filter's changed branch: a cell below TRACE that the transport, here
    # alone, takes more from
    run = Run(sphere_deck(face_flux=False, dt=3.), device)
    state = sphere_state(run, trace=True)
    cloud = [[owned(b, v[k])[6].clone() for k in ("hydro_w", "hydro_u")]
             for b, v in zip(run.blocks, state)]
    run.mesh.forward(state, 1., 0)
    hits = sum(int(((y > 0) & (y < TRACE) & (owned(b, v["hydro_u"])[6] < u)).sum())
               for b, v, (y, u) in zip(run.blocks, state, cloud))
    cells = sum(y.numel() for y, _ in cloud)
    run.close()
    assert hits > 0, "no decreasing cloud below the threshold"
    # above CFL 1.2 the filter's run with the implicit correction caps the
    # horizontal stress: the momentum through x2 and x3 faces, and no mass
    faces = []
    for cfl in (1.2, 1.5):
        run = Run(sphere_deck(face_flux=False, dt=3., implicit=9, cfl=cfl), device)
        run.mesh.forward(sphere_state(run), 1., 0)
        faces.append([owned(b, b.buffer(f"hydro.F{d}"), d).clone()
                      for b in run.blocks for d in (2, 3)])
        run.close()
    assert all(torch.equal(mass_rows(a), mass_rows(b)) for a, b in zip(*faces))
    cap = max(((a - b)[1:4].abs().max() / a[1:4].abs().max()).item() for a, b in zip(*faces))
    assert cap > 0, "the horizontal stress is not capped"
    # in the perturbation form the implicit solve mirrors the state at a
    # reflecting wall. It knows the wall by its function, so it does not behind
    # another callback; the solve's other inputs are the same
    run = Run(sphere_deck(face_flux=False, dt=3., implicit=9, perturbation=True), device)
    state = sphere_state(run)
    run.mesh.forward(state, 1., 0)
    b, w = run.blocks[0], state[0]["hydro_w"]
    solve = b.module("hydro.icorr")
    du, moved = solve.buffer("du0").clone(), []
    for wall in (True, True, False):
        if not wall:
            for side, f in zip((-1, 1), b.options.bfuncs()):
                b.options.set_bfunc(0, 0, side, lambda *a, f=f: f(*a))
        solve.forward(du.clone(), w.clone(), torch.full_like(w[0], 1.4), 1.)
        moved.append(solve.buffer("mass_corr").clone())
    run.close()
    assert torch.equal(moved[0], moved[1])
    mirror = ((moved[0] - moved[2]).abs().max() / moved[0].abs().max()).item()
    assert mirror > 0, "the walls are not mirrored"
    print(f"  {device}: {hits} of {cells} cells lose a cloud below {TRACE:.1e} of the mass")
    print(f"  {device}: the stress cap changes the horizontal momentum fluxes by {cap:.1e} and no "
          f"mass flux, the mirrored walls the implicit mass transfer by {mirror:.1e}")


def polar_deck(face_flux=True, implicit=0, x2="reflecting"):
    """a spherical-polar grid whose first x2 faces lie on the pole, filter on"""
    d = sphere_deck(face_flux=face_flux, budget=True, dt=POLAR_DT, cfl=1.2, implicit=implicit)
    d["geometry"].update({
        "type": "spherical-polar",
        "bounds": {"x1min": 6.0e6, "x1max": 6.02e6, "x2min": 0., "x2max": 1.,
                   "x3min": 0., "x3max": 2 * float(np.pi)},
        "cells": {"nx1": 10, "nx2": 8, "nx3": 24, "nghost": 3}})
    d["distribute"] = {"layout": "slab", "nb2": 1, "nb3": 1, "blocks_per_process": 1,
                       "verbose": False}
    d["boundary-condition"]["external"] = {
        f"x{n}-{side}": kind for n, kind in ((1, "reflecting"), (2, x2), (3, "periodic"))
        for side in ("inner", "outer")}
    return d


def polar_state(run):
    """a pressure that varies in x2 and x3, so the filter acts, and x1 winds"""
    c = dict(run.blocks[0].module("coord").named_buffers())
    x3, x2, x1 = torch.meshgrid(*(c[f"x{d}v"].double().cpu() for d in (3, 2, 1)),
                                indexing="ij")
    w = torch.zeros((ICY + 3,) + tuple(x1.shape), dtype=torch.float64)
    w[0] = 1.16 * torch.exp(-(x1 - 6.0e6) * 1.16 * 10. / 1.0e5) \
        * (1. + 0.01 * torch.cos(3 * x2) * (1. + 0.1 * torch.cos(x3)))
    w[4] = w[0] / 1.16 * 1.0e5
    w[1] = 0.5 * torch.sin(np.pi * (x1 - 6.0e6) / 2.0e4) * torch.cos(2 * x2)
    w[5], w[6], w[7] = 0.01, 0.002, 0.004
    out = run.mesh.initialize([{"hydro_w": w.to(run.device)}])
    return out[0] if isinstance(out, tuple) else out


def pole(device, implicit=0):
    """the filter's transfer through a pole's faces, whose area is exactly zero, is
    zero: the output, the budget of the whole domain and the budget output are finite"""
    import netCDF4

    what = f"{device} pole" + (f" vic{implicit}" if implicit else "")
    run, twin = (Run(polar_deck(on, implicit), device) for on in (True, False))
    state, plain = polar_state(run), polar_state(twin)
    run.mesh.make_outputs(state, 0.)
    twin.mesh.make_outputs(plain, 0.)
    # rounding decides whether the first face lies on the pole exactly
    area = run.file(0)[0]["area2"][:, 0]
    assert (area == 0.).all(), (what, "the pole faces have an area", abs(area).max())
    bound = Bound(run, twin=twin, files=run.file(0))
    for s in range(3):
        bound("before", s, POLAR_DT, state)
        run.mesh.forward(state, POLAR_DT, s)
        twin.mesh.forward(plain, POLAR_DT, s)
        assert all(torch.equal(state[0][k], plain[0][k]) for k in ("hydro_u", "hydro_w")), \
            (what, "the output changed the state")
        bound("after", s, POLAR_DT, state)
    assert run.mesh.check_redo(state) == 0 and twin.mesh.check_redo(plain) == 0
    run.mesh.make_outputs(state, POLAR_DT)
    blocks = run.file(1)
    b, everywhere = blocks[0], {0: np.ones(blocks[0]["vol"].shape, bool)}
    bad = [f"xfer{d}_{row}: {(~np.isfinite(b[f'xfer{d}_{row}'])).sum()}"
           for d in (1, 2, 3) for row in oracle.rows(b)
           if not np.isfinite(b[f"xfer{d}_{row}"]).all()]
    assert not bad, (what, "values that are not finite", bad)
    assert (b["area2"][:, 0] == 0.).all() and all(
        (b[f"xfer2_{row}"][:, 0] == 0.).all() for row in oracle.rows(b))
    worst = 0.
    for row in oracle.rows(b):
        R, _ = oracle.residual(blocks, everywhere, row)
        B = sum(bound.of(blocks, everywhere, row))
        worst = max(worst, abs(R) / B)
        assert np.isfinite(R) and gated(blocks) and abs(R) <= B, (what, row, R, B)
    with netCDF4.Dataset(os.path.join(run.dir, "ff.budget.nc")) as nc:
        nc.set_auto_mask(False)
        assert np.isfinite(nc["boundary"][:]).all(), (what, "budget boundary", nc["boundary"][-1])
    # the filter did act: its transfers through the other x2 faces are in the file
    assert bound.moved[0][1].abs().max() > 0
    run.close()
    twin.close()
    print(f"  {what}: {area.size} faces of zero area record zero; whole-domain worst "
          f"|R|/B {worst:.4f}")


def pole_transfer(device):
    """a periodic x2 boundary moves mass through the pole's faces, which no transfer
    per area can record: the accepted step stops the run, before a file is written"""
    run = Run(polar_deck(x2="periodic"), device)
    state = polar_state(run)
    run.mesh.make_outputs(state, 0.)
    assert (run.file(0)[0]["area2"][:, 0] == 0.).all()
    for s in range(3):
        run.mesh.forward(state, POLAR_DT, s)
    try:
        run.mesh.check_redo(state)
    except RuntimeError as e:
        assert "moved mass through an x2 face of zero area" in str(e), str(e)[:400]
    else:
        raise AssertionError("a transfer through a face of zero area was not refused")
    run.close()
    print(f"  {device}: a transfer through a face of zero area stops the run")


def dry_floor(device):
    """a dry state limits its density only at the later stages' entries and
    after the last combine: the density floor acts there, in the box"""
    d = sphere_deck(dt=3., sed=False)
    dry = load("test_cubed_sphere_cell_volume.yaml")
    d["species"] = dry["species"]
    del d["reactions"]
    d["dynamics"]["equation-of-state"].update({"type": "ideal-gas", "density-floor": 1.0})
    run = Run(d, device)
    state = sphere_state(run, species=0)
    run.mesh.make_outputs(state, 0.)
    bound = Bound(run)
    for _ in range(3):
        advance(run, state, 1., bound)
        run.mesh.make_outputs(state, run.time)
    blocks = run.file(1)
    assert oracle.rows(blocks[0]) == ["rho"] and "sed1_rho" not in blocks[0]
    check_seams(blocks, f"{device} dry floor")
    check_boxes(blocks, bound, f"{device} dry floor", ("rho",))
    run.close()


def retry_leaves_nothing(device, execution="eager"):
    """a rejected attempt with a far too long dt changes no bit of the files"""
    out = []
    for rejected in (False, True):
        run = Run(sphere_deck(execution=execution, dt=3.), device, redo=True)
        state = sphere_state(run)
        run.mesh.make_outputs(state, 0.)
        for n in range(3):
            if rejected and n == 1:
                for s in range(3):
                    run.mesh.forward(state, 300., s)
                assert run.mesh.check_redo(state) == 1, "the long step was accepted"
            assert advance(run, state, 1.) == 0
            run.mesh.make_outputs(state, run.time)
        out.append([run.file(1)])
        run.close()
    same(*out, f"{device} {execution}: a retried and a plain run")


def key_off_state(device, execution="eager", form=None):
    """the output changes no bit of the state"""
    final = []
    for on in (True, False):
        run = Run(sphere_deck(nb=2, execution=execution, face_flux=on, dt=3.,
                              perturbation=bool(form), precision=form or "float64"), device)
        state = sphere_state(run)
        run.mesh.make_outputs(state, 0.)
        for _ in range(4):
            advance(run, state, 1.)
            run.mesh.make_outputs(state, run.time)
        files = os.listdir(run.dir)
        assert bool([f for f in files if f.endswith(".nc")]) == on, files
        final.append([v["hydro_u"].cpu().clone() for v in state])
        run.close()
    assert all(torch.equal(a, b) for a, b in zip(*final))
    print(f"  {device} {execution} {form or ''}: the state with and without the output "
          "is bitwise equal")


def whole_domain(device):
    """the boundary transfer and the domain's change are the budget output's: on
    the closed sphere with limiter hits, and on a slab open along x2"""
    import netCDF4

    for deck, make in ((sphere_deck(dt=3., budget=True), sphere_state),
                       (slab_deck(), slab_state)):
        kind = deck["distribute"]["layout"]
        run = Run(deck, device)
        state = make(run)
        if kind == "cubed-sphere":
            spoil(run, state)
        run.mesh.make_outputs(state, 0.)
        for _ in range(6):
            advance(run, state, 1.)
            run.mesh.make_outputs(state, run.time)
        with netCDF4.Dataset(os.path.join(run.dir, "ff.budget.nc")) as nc:
            nc.set_auto_mask(False)
            times, theirs = nc["time"][:], nc["boundary"][:]
            change, names = nc["change"][:], [
                b"".join(n).rstrip(b"\0").decode() for n in nc["row_name"][:]]
        for n in (1, 2):
            blocks = run.file(n)
            at = list(times).index(blocks[0]["@interval_end"])
            everywhere = {r: np.ones(b["vol"].shape, bool) for r, b in blocks.items()}
            for m, row in enumerate(oracle.rows(blocks[0])):
                k = names.index("mass" if m == 0 else f"species/{m}")
                terms = oracle.face_terms(blocks, everywhere, row)
                ours, faces = oracle.fsum(terms), sum(t.size for t in terms)
                gross = oracle.fsum([abs(t) for t in terms])
                # the budget also counts both copies of the panel edges' faces
                # ("custom" boundaries), which cancel to round-off
                edges = [abs(oracle.plane(b[f"area{2 + s // 2}"] * b[f"xfer{2 + s // 2}_{row}"], s))
                         for b in blocks.values() for s in range(4)
                         if b["@panel"] >= 0 and b["peer_panel"][s] != b["@panel"]]
                # the same products in another order: a rounding per addition
                tol = (faces + sum(e.size for e in edges) + 2 * 3 + 4) * 2.**-53 * (
                    gross + oracle.fsum(edges))
                R, x = oracle.residual(blocks, everywhere, row)
                held = oracle.fsum([b["vol"] * b[f"u_end_{row}"] for b in blocks.values()])
                cells = sum(b["vol"].size for b in blocks.values())
                print(f"  {device} {kind} {row}: boundary {ours:.6e}, budget "
                      f"{theirs[at, k]:.6e}, allowed {tol:.1e}; change {x['change']:.6e}, "
                      f"budget {change[at, k]:.6e}, eoscorr {x['eoscorr']:.3e}")
                assert abs(ours - theirs[at, k]) <= tol
                assert (gross > 0) == (kind == "slab")
                # the budget sums every cell's total twice, a rounding per cell
                assert abs(x["change"] - change[at, k]) <= 2 * (cells + 4) * 2.**-53 * held
        run.close()


def slab_deck():
    d = sphere_deck(dt=3., budget=True, sed=False)
    d["geometry"].update({
        "type": "cartesian",
        "bounds": {"x1min": 0., "x1max": 2.0e4, "x2min": 0., "x2max": 3.0e4,
                   "x3min": 0., "x3max": 1.},
        "cells": {"nx1": 10, "nx2": 12, "nx3": 1, "nghost": 3}})
    d["distribute"] = {"layout": "slab", "nb2": 2, "nb3": 1, "blocks_per_process": 2,
                       "verbose": False}
    d["boundary-condition"]["external"] = {
        "x1-inner": "reflecting", "x1-outer": "reflecting",
        "x2-inner": "outflow", "x2-outer": "outflow"}
    del d["forcing"]
    return d


def slab_state(run):
    state = []
    for b in run.blocks:
        w = b.module("hydro").buffer("D").double().cpu().clone().zero_()
        x2 = b.module("coord").buffer("x2v").double().cpu().view(1, -1, 1)
        w[0], w[2], w[4] = 1.16, 25., 1.0e5
        w[ICY] = 0.01 * (1. + 0.5 * torch.sin(x2 / 3.0e3))
        w[ICY + 1], w[ICY + 2] = 0.001 * (1. + 0.2 * torch.cos(x2 / 2.0e3)), 0.002
        state.append({"hydro_w": w.to(run.device)})
    out = run.mesh.initialize(state)
    return out[0] if isinstance(out, tuple) else out


def means(device):
    """interval_start, interval_end are the prim_stat means' ends: the mean is
    the run's samples weighted by the time since the previous make_outputs"""
    import netCDF4

    d = sphere_deck(dt=3.)
    d["outputs"].append({"type": "netcdf", "dt": 3., "variables": ["prim_stat"],
                         "combine": False, "precision": "float64"})
    run = Run(d, device)
    state = sphere_state(run)
    run.mesh.make_outputs(state, 0.)
    samples, n = [], 1
    for dt in (1., 0.75, 1.25, 0.5, 1.5, 1.):
        advance(run, state, dt)
        samples.append((run.time, dt, [owned(b, v["hydro_w"])[0].cpu().numpy().copy()
                                       for b, v in zip(run.blocks, state)]))
        run.mesh.make_outputs(state, run.time)
        if run.time % 3. == 0.:
            for r, b in run.file(n).items():
                inside = [(w, f[r]) for t, w, f in samples
                          if b["@interval_start"] < t <= b["@interval_end"]]
                assert b["@mean_samples"] == len(inside)
                assert sum(w for w, _ in inside) == b["@accepted_dt_sum"]
                assert len(inside) == b["@accepted_steps"] == 3
                mean = sum(w * f for w, f in inside) / b["@accepted_dt_sum"]
                path = os.path.join(run.dir, f"ff.block{r}.out1.{n:05d}.nc")
                with netCDF4.Dataset(path) as nc:
                    nc.set_auto_mask(False)
                    stored = nc["rho_mean"][0].transpose(1, 2, 0)
                assert np.abs(stored - mean).max() < 1e-14 * mean.max()
            n += 1
    assert n == 3
    run.close()
    print(f"  {device}: two intervals are the means' intervals")


def labels():
    """the file names the implicit solve's precision, and counts the samples of
    a loop that calls make_outputs less often than it steps"""
    for implicit, solve, label in ((0, "auto", "none"), (9, "auto", "float64"),
                                   (9, "float32", "float32, failed columns float64")):
        d = slab_deck()
        d["forcing"] = {"const-gravity": {"grav1": -10.}}
        if implicit:
            d["integration"].update({"implicit-scheme": implicit, "implicit-precision": solve})
        run = Run(d, "cpu")
        state = slab_state(run)
        run.mesh.make_outputs(state, 0.)
        advance(run, state, 1.)
        run.mesh.make_outputs(state, run.time)
        advance(run, state, 1.)
        advance(run, state, 1.)
        run.mesh.make_outputs(state, run.time)
        assert gated(run.file(1)) == (solve != "float32")
        for b in run.file(1).values():
            assert "settling included" in b["@budget"] and "sed1" in b["@xfer_terms"]
            assert b["@implicit_precision"] == label, b["@implicit_precision"]
            assert ("implicit solve in " + label in b["@precision"]) == (implicit > 0)
            assert (b["@accepted_steps"], b["@mean_samples"]) == (3, 2)
        run.close()
    print("  the files name the implicit solve's precision and count the means' samples")


def refusals():
    """what the accounting does not cover stops the setup, by name"""
    def refused(why, change):
        d = sphere_deck()
        change(d)
        try:
            Run(d, "cpu")
        except (RuntimeError, ValueError) as e:
            assert why in str(e), (why, str(e)[:400])
            return
        raise AssertionError(f"not refused: {why}")

    refused("'variables'", lambda d: d["outputs"][0].update(variables=["prim"]))
    refused("does not implement 'precision'",
            lambda d: d["outputs"][0].update(precision="float32"))
    refused("does not combine", lambda d: d["outputs"][0].update(combine=True))

    def plane(d):  # there the filter joins cells two and three apart
        d.update(slab_deck())
        d["dynamics"]["acoustic-filter"] = True

    refused("acoustic-filter on 3-D", plane)
    from snapy import EmbeddedBoundaryGeometry

    run = Run(slab_deck(), "cpu")
    for b in run.blocks:
        x, y, z = (b.module("coord").buffer(f"x{d}f") for d in (1, 2, 3))
        phi = (x - 3.1e3).expand(z.numel(), y.numel(), -1)
        b.set_embedded_boundary(EmbeddedBoundaryGeometry.from_level_set(phi, x, y, z))
    try:
        run.mesh.make_outputs(slab_state(run), 0.)
    except RuntimeError as e:
        assert "does not cover embedded boundaries" in str(e), str(e)[:400]
    else:
        raise AssertionError("not refused: an embedded boundary")
    print("  the uncovered configurations are refused")


SPLIT_TIMEOUT = 300  # seconds for the two processes: a hang fails here


def split_run(case, device, out, per, make_bound=None):
    """three steps of a small deck with a species repair beside a shared face"""
    d = sphere_deck(dt=3.) if case == "sphere" else slab_deck()
    d["outputs"] = [o for o in d["outputs"] if o["type"] == "face_flux"]
    # verbose, a process of two reports its process group
    d["distribute"].update({"blocks_per_process": per, "verbose": "RANK" in os.environ})
    run = Run(d, device, out_dir=out)
    if case == "sphere":  # bad columns along the panel seams
        state = sphere_state(run)
        spoil(run, state)
    else:  # one bad cell of the lower block, against the interface (#474)
        state = slab_state(run)
        for b, v in zip(run.blocks, state):
            if b.get_layout().options.rank() == 0:
                v["hydro_u"][ICY, :, 3 + b.options.coord().nx2() - 1, 3 + 4] *= -0.5
        run.mesh.exchange_ghost_zones(state)
    run.mesh.make_outputs(state, 0.)
    bound = make_bound(run) if make_bound else None
    for _ in range(3):
        advance(run, state, 1., bound)
        run.mesh.make_outputs(state, run.time)
    return run, state, bound


def worker(case, device, out):
    """one of the two processes; says which blocks it held, and where"""
    run, state, _ = split_run(case, device, out, 3 if case == "sphere" else 1)
    where = {b.get_layout().options.rank(): str(v["hydro_u"].device)
             for b, v in zip(run.blocks, state)}
    run.mesh.finalize(state, run.time)
    with open(os.path.join(out, "blocks.json"), "w") as f:
        json.dump(where, f)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def launch(case, device, backend, out):
    """the deck on two processes; {block: process}. Either process's failure, or
    a hang, fails the test and leaves no process behind"""
    from test_rank_capture import kill_tree

    for attempt in range(3):  # another process may take the port first
        dirs = [os.path.join(out, f"{attempt}p{p}") for p in range(2)]
        port, procs, logs = str(free_port()), [], [d + ".log" for d in dirs]
        try:
            for p in range(2):
                os.makedirs(dirs[p])
                # the BACKEND variable selects the backend, not the deck
                env = dict(os.environ, RANK=str(p), LOCAL_RANK=str(p), WORLD_SIZE="2",
                           MASTER_ADDR="127.0.0.1", MASTER_PORT=port, BACKEND=backend,
                           DEVICE=device, OMP_NUM_THREADS="1")
                with open(logs[p], "w") as log:
                    procs.append(subprocess.Popen(
                        [sys.executable, os.path.abspath(__file__), "--device", device,
                         "--worker", case, "--out", dirs[p]],
                        env=env, stdout=log, stderr=subprocess.STDOUT))
            end = time.monotonic() + SPLIT_TIMEOUT
            while (any(q.poll() is None for q in procs) and time.monotonic() < end
                   and not any(q.poll() for q in procs)):
                time.sleep(0.05)
        finally:
            codes = [q.poll() for q in procs]
            for q in procs:
                kill_tree(q.pid) if q.poll() is None else None
                q.wait()
        text = [open(log, errors="replace").read() for log in logs]
        if codes == [0, 0] or "EADDRINUSE" not in "".join(text):
            break
    assert codes == [0, 0], (
        f"{case}: exit codes {codes} of the two processes (None: stopped here, after "
        f"the other failed or after {SPLIT_TIMEOUT} s)", *(x[-3000:] for x in text))
    # what the process group itself reports, so no other backend stood in
    for x in text:
        assert f"initialized with backend={backend}, world_size=2" in x, x[-3000:]
    held = [json.load(open(os.path.join(d, "blocks.json"))) for d in dirs]
    if device == "cuda":
        assert [set(h.values()) for h in held] == [{"cuda:0"}, {"cuda:1"}], held
    return dirs, {int(b): p for p, h in enumerate(held) for b in h}


def with_attributes(pattern):
    """oracle.read, and each variable's own attributes with their types"""
    blocks = oracle.read(pattern)
    for path in glob.glob(pattern):
        with netCDF4.Dataset(path) as nc:
            for n, v in nc.variables.items():
                for key in v.ncattrs():
                    a = np.asarray(v.getncattr(key))
                    blocks[int(nc.rank)][f"@{n}:{key}"] = (a.dtype.str, a.tolist())
    return blocks


def differences(one, two, shared):
    """every variable and attribute of every block that is not the same bits"""
    out = []
    assert one.keys() == two.keys()
    for r in one:
        assert one[r].keys() == two[r].keys(), (r, one[r].keys() ^ two[r].keys())
        for name, v in one[r].items():
            w = two[r][name]
            if not isinstance(v, np.ndarray):
                if v != w:
                    out.append(f"block {r} {name}: {v} and {w}")
            elif (v.dtype, v.shape) != (w.dtype, w.shape):
                out.append(f"block {r} {name}: {v.dtype} {v.shape} and {w.dtype} {w.shape}")
            elif v.tobytes() != w.tobytes():
                at = np.argwhere(v != w)
                sides = [oracle.SIDES[s] for s in shared.get(r, ())
                         if name.startswith(f"xfer{2 + s // 2}")
                         and (oracle.plane(v, s) != oracle.plane(w, s)).any()]
                out.append(f"block {r} {name}: {len(at)} of {v.size} values differ, first at "
                           f"{at[:1].tolist()}, by at most {np.abs(v - w).max():.3e} of "
                           f"{np.abs(v).max():.3e}; on faces shared by the processes: {sides}")
    return out


def count_once(blocks):
    """each shared face has one owner, the block of lower rank (a wrap onto
    itself aside), so the owned faces are the distinct ones"""
    stored = owned_faces = shared = 0
    for r, b in blocks.items():
        for dim, across in ((2, 0), (3, 1)):
            if f"owner{dim}" in b:
                along = b["vol"].shape[across]
                stored += b[f"owner{dim}"].size * along
                owned_faces += int(b[f"owner{dim}"].sum()) * along
        for side in range(4):
            peer = int(b["peer_rank"][side])
            if peer < 0:
                continue
            flag = [int(q[f"owner{2 + s // 2}"][0 if s % 2 == 0 else -1])
                    for q, s in ((b, side), (blocks[peer], int(b["peer_side"][side])))]
            assert flag == [int(r < peer), int(peer < r)], (r, side, peer, flag)
            shared += b["vol"].shape[0 if side < 2 else 1]
    assert owned_faces == stored - shared // 2, (owned_faces, stored, shared)
    return owned_faces, shared // 2


def two_processes(device, backend):
    """one process and two write the same bits, a species repair beside a face
    that they share included"""
    from run_exchange_backend import commux_has_cuda_support

    if device == "cuda":  # each process on its own GPU
        if not build_has_cuda():
            skip("--two-processes --device cuda: CUDA unavailable")
        if torch.cuda.device_count() < 2:
            skip("--two-processes --device cuda needs two visible GPUs, found "
                 f"{torch.cuda.device_count()}")
        if not commux_has_cuda_support():
            skip("--two-processes --device cuda needs UCX: no commux with CUDA support")
    elif backend == "ucx":
        try:
            import commux  # noqa: F401
        except ImportError:
            skip("--backend ucx needs UCX: commux is not installed")
    for case in ("sphere", "slab"):
        what = f"{device} {backend} {case}, one process and two"
        out = tempfile.mkdtemp(prefix="split_", dir=os.getcwd())
        one = os.path.join(out, "one")
        os.makedirs(one)
        run, _, bound = split_run(case, device, one, 6 if case == "sphere" else 2,
                                  Bound if case == "sphere" else None)
        dirs, process = launch(case, device, backend, out)
        alone = [with_attributes(os.path.join(one, f"ff.block*.out0.{n:05d}.nc")) for n in (0, 1)]
        attempt = os.path.basename(dirs[0])[:-1]
        split = [with_attributes(os.path.join(out, attempt + "[01]", f"ff.block*.out0.{n:05d}.nc"))
                 for n in (0, 1)]
        last = split[1]
        assert process.keys() == last.keys() and set(process.values()) == {0, 1}, process
        # the sides whose two blocks were on different processes
        cross = {r: [s for s in range(4) if b["peer_rank"][s] >= 0
                     and process[int(b["peer_rank"][s])] != process[r]] for r, b in last.items()}
        assert any(cross.values()), (what, "no face is shared by the two processes", process)
        off = [d for a, b in zip(alone, split) for d in differences(a, b, cross)]
        assert not off, (what, len(off), "variables differ", *off[:20])
        names = [n for n, v in last[0].items() if isinstance(v, np.ndarray)]
        texts = sum(n.startswith("@") and ":" in n for n in last[0])
        moved = repaired = 0
        for r, sides in cross.items():
            for s in sides:
                for row in oracle.rows(last[r]):
                    f = oracle.plane(last[r][f"xfer{2 + s // 2}_{row}"], s)
                    assert f.any(), (what, r, s, row, "nothing crosses the shared face")
                    moved += int((f != 0).sum())
                repaired += int((oracle.plane(last[r]["eoscorr_vapor"], s) != 0).any(1).sum())
        assert repaired, (what, "no repair beside a face shared by the processes")
        check_seams(last, what)
        faces, shared = count_once(last)
        if case == "sphere":
            # a face counted twice, or not at all, misses the bound; 1B-5R lies
            # between the processes
            panel, side = SEAMS["1B-5R"]
            assert any(side in cross[r] for r, b in last.items() if b["@panel"] == panel), cross
            check_boxes(last, bound, what, ("vapor", "rain"))
        run.close()
        shutil.rmtree(out)
        print(f"  {what}: {len(names)} variables with {texts} attributes of {len(last)} blocks "
              f"in 2 files bitwise equal; "
              f"{sum(map(len, cross.values())) // 2} block sides shared by the processes, {moved} "
              f"nonzero values in their two copies, {repaired} repaired columns beside them; "
              f"{faces} distinct x2 and x3 faces per level, {shared} shared ones counted once")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--two-processes", action="store_true",
                   help="only the comparison of one process with two")
    p.add_argument("--backend", choices=("gloo", "ucx"),
                   help="of the two processes: gloo on the CPU, ucx on CUDA by default")
    p.add_argument("--worker", help=argparse.SUPPRESS)
    p.add_argument("--out", help=argparse.SUPPRESS)
    a = p.parse_args()
    device, backend = a.device, a.backend or ("ucx" if a.device == "cuda" else "gloo")
    if a.worker:
        return worker(a.worker, device, a.out)
    if device == "cuda" and backend == "gloo":
        p.error("--backend gloo exchanges CPU tensors only")
    if a.two_processes:
        where = tempfile.mkdtemp(prefix=f"face_flux_{device}_{backend}_", dir=os.getcwd())
        os.chdir(where)
        try:
            two_processes(device, backend)
        finally:
            os.chdir("..")
            shutil.rmtree(where)
        print("PASSED")
        return
    if device == "cuda" and not build_has_cuda():
        skip("CUDA unavailable")
    where = tempfile.mkdtemp(prefix=f"face_flux_{device}_", dir=os.getcwd())
    os.chdir(where)
    modes = ("eager",) if device == "cpu" else ("cuda-graph", "eager")
    for redo in (False, True):  # the limiter's stage sites, then the restore
        runs = [closure(device, execution=m, bad=True, redo=redo)[0]
                for m in modes + modes[:1]]
        for other in runs[1:]:
            same(runs[0], other, f"{device} redo {redo}: repeated and eager runs")
        closure(device, nb=2, execution=modes[0], bad=True, redo=redo)
    for scheme in ("rk1", "rk2", "rk3s4"):
        closure(device, scheme=scheme, bad=True)
    closure(device, execution=modes[0], implicit=9)  # held to the explicit bound
    closure(device, execution=modes[0], implicit=9, steps=3, dt=150.)  # it limits species
    # the perturbation form (#439): an FP64 state is held to the bound; an FP32
    # state is reported beside its own
    closure(device, nb=2, execution=modes[0], form="float64")
    # with the implicit correction, whose walls #450 changed in this form
    closure(device, execution=modes[0], implicit=9, form="float64", steps=3)
    runs = [closure(device, execution=m, form="float32", bad=True)[0] for m in modes]
    same(runs[0], runs[-1], f"{device} FP32 state: {modes[0]} and {modes[-1]}")
    closure(device, nb=2, execution=modes[0], form="float32")
    closure(device, nb=2, execution=modes[0], form="float32", bad=True)
    key_off_state(device, modes[0], "float32")
    runs = [acoustic(device, execution=m) for m in modes]
    same(runs[0], runs[-1], f"{device} filter: {modes[0]} and {modes[-1]}")
    same(runs[0], acoustic(device, execution=modes[0], redo=True),
         f"{device} filter: a retried and a plain run")
    acoustic(device, nb=2, execution=modes[0])
    acoustic(device, nb=2, execution=modes[0], bad=True)
    acoustic(device, nb=2, execution=modes[0], form="float64")
    acoustic(device, tracer=True)
    acoustic(device, execution=modes[0], trace=True)  # the case #464 changed
    acoustic(device, execution=modes[0], implicit=9)
    acoustic(device, execution=modes[0], implicit=9, cfl=1.5)  # #450 caps a stress
    reached(device)
    for implicit in (0, 9):  # with it the filter moves mass in x2 and x3 only
        pole(device, implicit)
    pole_transfer(device)
    runs = [acoustic(device, execution=m, form="float32") for m in modes]  # reported
    same(runs[0], runs[-1], f"{device} filter, FP32 state: {modes[0]} and {modes[-1]}")
    dry_floor(device)
    whole_domain(device)
    retry_leaves_nothing(device, modes[0])
    key_off_state(device, modes[0])
    if device == "cpu":
        means(device)
        labels()
        refusals()
        two_processes(device, backend)
    os.chdir("..")
    shutil.rmtree(where)
    print("PASSED")


if __name__ == "__main__":
    main()
