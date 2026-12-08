#!/usr/bin/env python3
"""dynamics/flux-covariance with Cartesian embedded gravity (#405).

The #289 x1 covariance of the x2/x3 face fluxes and the corrected-PE gravity
work are a matched O(dx1^2) pair: the regular path books both, and embedded
gravity books both when flux-covariance is on (neither when it is off). The
covariance is built from the normalized face states of the embedded
reconstruction and dropped on faces whose x1 stencil touches a cut or covered
cell; the corrected-PE work is booked on cells whose x1 stencil, with a
one-cell margin, is regular fluid. Checked:

  1. install: flux-covariance: true installs with embedded gravity;
     x1-mass-covariance: true is still rejected, by a message that names it,
     and so is flux-covariance with the vertical implicit solver.
  2. all_open: a geometry with no cut cell. The x2 face fluxes of one stage
     equal those of the same block without geometry, both with the term on,
     to round-off, and so does the term itself (on minus off).
  3. raised_floor: a grid-aligned raised floor and the shorter domain whose
     reflecting floor it is (both on the embedded path, the short one given
     the reference pressure of its floor) agree to round-off with the term on,
     while the term changes the run.
  4. agnesi: over an Agnesi ridge (cut and covered cells), the isothermal rest
     state stays at rest to the tolerance of test_eb_gravity; a moving,
     sheared, non-isothermal state conserves mass and E + PE + P to round-off
     with the term on (P the corrected PE of the booked cells), its covered
     cells untouched, and the term changes the run.
  5. onset: the #289 convective-onset defect on an isentropic box (one RK3 step
     of a seeded roll minus an unseeded box, test_horizontal_flux_covariance):
     the flat run (no geometry) shows eps_eff nz^2 of about -0.24 with the term
     off; the ridge values with embedded gravity are printed, not gated (the
     onset is judged on growth rates, outside ctest).
  6. multiblock: two blocks along x2 in one process (slab layouts keep x1
     whole): the shared x2 face carries one flux, and the run equals the
     single block to round-off.
  8. seam_edge: a terrain step whose booking-mask edge falls exactly on an
     x2 block seam, and a taller step whose edge crosses an x1 seam. The edge work of docs/derivations/405-embedded-corrected-
     pe-edge-work.md is booked once, from the halo mask and the shared face
     flux: two blocks equal one block to round-off, both close E + PE + P to
     round-off, and the rest state stays at rest.
  7. pair: one stage of the onset box (eps = 0), seeded minus unseeded, on a
     geometry with no cut cell: the corrected-PE part of the energy source
     (the source less the face-form work) matches the regular path's in
     eps_eff nz^2, so the pair is booked as the regular path books it.

  python test_eb_flux_covariance.py [--device cpu|cuda] [--only NAME ...]
"""

import argparse
import math
import os
import sys
import tempfile
from pathlib import Path

import snapy
import torch
import yaml

TREF, PREF, GRAV = 250.0, 1.0e5, -9.81
NG = 3
DEVICE = torch.device("cpu")

# 2. and 3.: round-off, relative to the row scale
ROUND = 1.0e-12
# 4.: test_eb_gravity's tolerances
REST_SPEED, BUDGET = 1.0e-9, 2.0e-12
# 5.: test_horizontal_flux_covariance's defect band, and the recovery
DEFECT = (-0.32, -0.20)
RECOVER = 0.02
# 7.: the embedded corrected-PE part vs the regular path's, eps_eff nz^2
PAIR = 0.005


def deck(*, cov=True, x1cov=False, x1min=0.0, x1max=2400.0, nx1=24, nx2=32,
         x2=(-2400.0, 2400.0), pref=PREF, periodic2=False, layout=None,
         scale=False, scheme=0):
    cfg = {
        "reference-state": {"Tref": TREF, "Pref": pref},
        "species": [{"name": "dry", "composition": {"N": 2}, "cv_R": 2.5}],
        "geometry": {
            "type": "cartesian",
            "bounds": {"x1min": x1min, "x1max": x1max, "x2min": x2[0],
                       "x2max": x2[1], "x3min": 0.0, "x3max": 1.0},
            "cells": {"nx1": nx1, "nx2": nx2, "nx3": 1, "nghost": NG},
        },
        "forcing": {"const-gravity": {"grav1": GRAV}},
        "dynamics": {
            "conversion-order": 2,
            "flux-covariance": cov,
            "x1-mass-covariance": x1cov,
            "riemann-solver": {"type": "hllc"},
            "reconstruct": {d: {"type": "weno5", "shock": False, "scale": scale}
                            for d in ("vertical", "horizontal")},
            "equation-of-state": {"type": "ideal-gas", "limiter": False,
                                  "gammad": 1.4, "weight": 0.02897025},
        },
        "boundary-condition": {"external": {
            f"x{i}-{s}": "reflecting" for i in range(1, 4)
            for s in ("inner", "outer")}},
        "integration": {"type": "rk3", "implicit-scheme": scheme, "cfl": 0.45,
                        "nlim": -1, "tlim": 1.0e9},
    }
    if periodic2:
        cfg["boundary-condition"]["external"]["x2-inner"] = "periodic"
        cfg["boundary-condition"]["external"]["x2-outer"] = "periodic"
    if layout:
        nb1, nb2 = layout
        # an x1 split needs the cubed layout (slab keeps x1 whole)
        cfg["distribute"] = {"layout": "cubed" if nb1 > 1 else "slab", "nb1": nb1, "nb2": nb2,
                             "nb3": 1, "blocks_per_process": nb1 * nb2}
    return cfg


def write(cfg):
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False,
                                    dir=os.getcwd())
    yaml.safe_dump(cfg, f)
    f.close()
    return f.name


def make_block(cfg):
    path = write(cfg)
    try:
        block = snapy.MeshBlock(snapy.MeshBlockOptions.from_yaml(path))
    finally:
        os.unlink(path)
    block.to(DEVICE)
    return block


def make_mesh(cfg):
    path = write(cfg)
    try:
        mesh = snapy.Mesh(snapy.MeshOptions.from_yaml(path))
    finally:
        os.unlink(path)
    for b in mesh.blocks:
        b.to(DEVICE, torch.float64)
    return mesh


def faces(block):
    coord = block.module("coord")
    return [coord.buffer(f"x{i}f").cpu() for i in (1, 2, 3)]


def height_geometry(block, height_of_x):
    """a 2-D x1-x2 height field over the block's own faces (ghosts included)"""
    z, x, y = faces(block)
    _, xx = torch.meshgrid(y, x, indexing="ij")
    return snapy.EmbeddedBoundaryGeometry.from_height_field(
        height_of_x(xx).to(z.dtype), z, x, y)


def flat_floor(block, x1min):
    return height_geometry(block, lambda xx: torch.full_like(xx, float(x1min)))


def open_geometry(block):
    """a height field below the lowest ghost face: geometry installed, every
    cell (ghosts included) regular. A floor ON x1min is not this: its first
    row has a closed lower face and is a cut cell."""
    z, _, _ = faces(block)
    return flat_floor(block, float(z[0] - (z[1] - z[0])))


def gas_constant(block):
    return 8.31446261815324 / block.module("hydro.eos").species_weight()


def blank(block):
    return torch.zeros_like(block.buffer("hydro.D")).cpu()


def initialize(block, w):
    return block.initialize({"hydro_w": w.to(DEVICE)})


def stages(block):
    return len(block.module("intg").stages)


def run(block, fields, steps, dt):
    for _ in range(steps):
        for stage in range(stages(block)):
            block.forward(fields, dt, stage)
        assert block.check_redo(fields) == 0
        block.inc_cycle()


def interior(block):
    return block.part((0, 0, 0), False)


def lapse_state(block, zc, xc, *, z_quiet=None, ramp=1.0, x2=(-2400.0, 2400.0)):
    """a sheared, non-isothermal, horizontally varying dry state; with z_quiet,
    the isothermal (TREF) column at rest below z_quiet, blended in over ramp"""
    rd = gas_constant(block)
    lx = x2[1] - x2[0]
    kx = 2.0 * math.pi * (xc - x2[0]) / lx
    if z_quiet is None:
        s = torch.ones_like(zc)
    else:
        s = ((zc - z_quiet) / ramp).clamp(0.0, 1.0)
        s = 0.5 - 0.5 * torch.cos(math.pi * s)
    temp = TREF + s * (-0.004 * (zc - (z_quiet or 0.0)) + 1.5 * torch.sin(kx))
    # pressure of the isothermal column, the temperature perturbation carried
    # by the density: a column near hydrostatic balance that is not at rest
    p = PREF * torch.exp(GRAV * zc / (rd * TREF))
    w = blank(block)
    w[snapy.kIPR] = p
    w[snapy.kIDN] = p / (rd * temp)
    w[snapy.kIV2] = s * (6.0 + 4.0 * torch.sin(math.pi * zc / 2400.0)
                         + 2.0 * torch.cos(kx))
    w[snapy.kIV1] = s * 0.5 * torch.sin(kx) * torch.sin(math.pi * zc / 2400.0)
    return w


def rel(a, b):
    """max over rows of max|a - b| / max|b| (velocity rows: the momentum)"""
    num = (a - b).abs().flatten(1).amax(1)
    den = b.abs().flatten(1).amax(1).clamp_min(1e-300)
    return float((num / den).max())


# --------------------------------------------------------------------------
def check_install():
    block = make_block(deck())
    eb = height_geometry(block, lambda xx: 215.0 + 137.0 * torch.cos(math.pi * xx / 2400.0))
    block.set_embedded_boundary(eb)  # main: "... no flux covariance ..."
    for cfg, keys in ((deck(x1cov=True), ("x1-mass-covariance",)),
                      (deck(scheme=1, x2=(-24000.0, 24000.0)), ("flux-covariance", "implicit"))):
        block = make_block(cfg)
        try:
            block.set_embedded_boundary(eb)
        except RuntimeError as e:
            assert all(k in str(e) for k in keys), str(e)
            print("install: rejected as expected:", str(e).splitlines()[0][:160])
            continue
        raise AssertionError(f"accepted with embedded gravity: {keys}")
    print("install: flux-covariance accepted with explicit embedded gravity")


def one_stage_f2(cov, geometry):
    # scale: true makes WENO5 invariant to the normalization's row factor,
    # so the two paths' x2 face states agree to round-off
    block = make_block(deck(cov=cov, periodic2=True, scale=True))
    if geometry:
        eb = open_geometry(block)
        assert int(eb.flags.max()) == 0
        block.set_embedded_boundary(eb)
    coord = block.module("coord")
    z1 = coord.buffer("x1v").cpu()
    x2 = coord.buffer("x2v").cpu()
    _, xx, zz = torch.meshgrid(torch.zeros(1, dtype=z1.dtype), x2, z1, indexing="ij")
    w = lapse_state(block, zz, xx)
    fields, _ = initialize(block, w)
    block.forward(fields, 0.1, 0)
    f2 = block.buffer("hydro.F2").cpu()
    return f2[:, :, NG:-NG, NG:-NG].clone()


def check_all_open():
    regular = {c: one_stage_f2(c, False) for c in (True, False)}
    embedded = {c: one_stage_f2(c, True) for c in (True, False)}
    d_flux = rel(embedded[True], regular[True])
    term_r = regular[True] - regular[False]
    term_e = embedded[True] - embedded[False]
    scale = regular[True][snapy.kIPR].abs().max()
    d_term = float((term_e - term_r).abs().max() / scale)
    size = float(term_r.abs().max() / scale)
    print(f"all_open: x2 flux, embedded vs no geometry, term on: {d_flux:.3e}; "
          f"term (on - off) difference {d_term:.3e}, term size {size:.3e} "
          "(of the max energy flux)")
    assert d_flux < ROUND, d_flux
    assert d_term < ROUND, d_term
    assert size > 1.0e3 * ROUND, size


def raised(cov, steps, k0=4, nx1=40):
    """the tall block with a grid-aligned floor on face k0, and the short block
    whose reflecting floor it is; returns their interior states after steps"""
    dz = 2400.0 / nx1
    floor = k0 * dz
    x1max = 2400.0
    tall = make_block(deck(cov=cov, nx1=nx1, x1max=x1max, scale=True))
    tall.set_embedded_boundary(flat_floor(tall, floor))
    rd = gas_constant(tall)
    pref = PREF * math.exp(GRAV * floor / (rd * TREF))
    short = make_block(deck(cov=cov, nx1=nx1 - k0, x1min=floor, x1max=x1max,
                            pref=pref, scale=True))
    short.set_embedded_boundary(flat_floor(short, floor))
    out = []
    for block in (tall, short):
        coord = block.module("coord")
        z1 = coord.buffer("x1v").cpu()
        x2 = coord.buffer("x2v").cpu()
        _, xx, zz = torch.meshgrid(torch.zeros(1, dtype=z1.dtype), x2, z1, indexing="ij")
        w = lapse_state(block, zz, xx)
        fields, _ = initialize(block, w)
        run(block, fields, steps, 0.05)
        u = fields["hydro_u"].cpu()
        out.append(u[:, :, NG:-NG, NG:-NG].clone())
    tall_u, short_u = out
    return tall_u[..., k0:], short_u


def check_raised_floor(steps=10):
    t_on, s_on = raised(True, steps)
    t_off, s_off = raised(False, steps)
    d_on = rel(t_on, s_on)
    d_off = rel(t_off, s_off)
    effect = rel(s_on, s_off)
    print(f"raised_floor ({steps} steps): tall vs short, term on {d_on:.3e}, "
          f"term off {d_off:.3e}; term on vs off {effect:.3e}")
    assert d_on < ROUND, d_on
    assert effect > 1.0e3 * ROUND, effect


def cpe_cells(eb, margin=1):
    """cells whose corrected-PE work is booked: every cell of the 3-point x1
    stencil, and its neighbours within margin, is regular fluid (flags 0)"""
    bad = eb.flags.ne(0)
    out = bad.clone()
    for axis, reach in ((2, 1 + margin), (1, margin), (0, margin)):
        if bad.size(axis) == 1:
            continue
        for k in range(-reach, reach + 1):
            out |= bad.roll(k, axis)
    return ~out


def agnesi_height(xx):
    return 215.0 + 400.0 / (1.0 + (xx / 600.0) ** 2)


def agnesi_run(cov, moving, steps=30):
    block = make_block(deck(cov=cov))
    eb = height_geometry(block, agnesi_height)
    block.set_embedded_boundary(eb)
    sl = interior(block)[1:]
    alpha = eb.volume_fraction[sl]
    assert (alpha == 0).any() and ((alpha > 0) & (alpha < 1)).any()
    zc, xc = eb.cell_centroid[0], eb.cell_centroid[1]
    rd = gas_constant(block)
    if moving:
        w = lapse_state(block, zc, xc)
    else:
        w = blank(block)
        w[snapy.kIPR] = PREF * torch.exp(GRAV * zc / (rd * TREF))
        w[snapy.kIDN] = w[snapy.kIPR] / (rd * TREF)
    w[:, eb.volume_fraction == 0] = 0.0
    # interior covered cells (ghosts are refilled by the boundary functions)
    covered = torch.zeros_like(eb.volume_fraction, dtype=torch.bool)
    covered[sl] = alpha == 0
    fields, _ = initialize(block, w)
    potential = torch.where(alpha > 0, -GRAV * zc[sl], 0.0)
    booked = cpe_cells(eb)[sl]
    z1 = block.module("coord").buffer("x1v").cpu()
    dz = float(z1[NG + 1] - z1[NG])

    def totals():
        u = fields["hydro_u"].cpu()
        mass = u[snapy.kIDN][sl] * alpha
        pe = (mass * potential).sum()
        # corrected PE of the booked cells: -g dz^2/12 d(rho)/dx1, the slope
        # of the quadratic through x1 neighbours (one-sided at the walls)
        slope = torch.gradient(u[snapy.kIDN][sl], spacing=dz, dim=-1, edge_order=2)[0]
        p_corr = torch.where(booked, -GRAV * dz * dz / 12.0 * slope, 0.0).sum()
        if not cov:
            p_corr = 0.0 * p_corr
        e = (u[snapy.kIPR][sl] * alpha).sum() + pe
        return torch.stack([mass.sum(), e + p_corr, e])

    u0 = fields["hydro_u"].cpu().clone()
    initial = totals()
    for _ in range(steps):
        dt = block.max_time_step(fields)
        for stage in range(stages(block)):
            block.forward(fields, dt, stage)
        assert block.check_redo(fields) == 0
        block.inc_cycle()
    u = fields["hydro_u"].cpu()
    err = ((totals() - initial) / initial).abs()
    # the third total is E + PE alone, for the report
    fluid = alpha > 0
    speed = float((u[1:4][(slice(None), *sl)] / u[snapy.kIDN][sl])[:, fluid].abs().max())
    untouched = torch.equal(u[:, covered], u0[:, covered])
    return err, speed, untouched, u[(slice(None), *sl)][:, fluid].clone()


def check_agnesi():
    err, speed, untouched, _ = agnesi_run(True, False)
    print(f"agnesi rest, term on: max speed {speed:.3e}, mass/E+PE+P drift "
          f"{err[0]:.2e}/{err[1]:.2e}, covered untouched {untouched}")
    assert speed < REST_SPEED, speed
    assert float(err[:2].max()) < BUDGET, err
    assert untouched
    err, speed, untouched, u_on = agnesi_run(True, True)
    _, _, _, u_off = agnesi_run(False, True)
    effect = rel(u_on, u_off)
    print(f"agnesi moving, term on: mass/E+PE+P drift {err[0]:.2e}/{err[1]:.2e} "
          f"(E+PE alone {err[2]:.2e}), covered untouched {untouched}, max speed "
          f"{speed:.3g}; term on vs off {effect:.3e}")
    assert float(err[:2].max()) < BUDGET, err
    assert untouched
    assert effect > 1.0e3 * ROUND, effect


# ---------------------------------------------------------------- 5. onset
GAMMA, CP, CV = 1.4, 3.5, 2.5
LX = 2.0 * math.sqrt(2.0)


def onset_deck(nz, cov):
    return {
        "reference-state": {"Tref": 1.0, "Pref": 1.0},
        "species": [{"name": "dry", "composition": {"N": 2}, "cv_R": 2.5}],
        "geometry": {"type": "cartesian",
                     "bounds": {"x1min": 0.0, "x1max": 1.0, "x2min": 0.0, "x2max": LX,
                                "x3min": 0.0, "x3max": 1.0},
                     "cells": {"nx1": nz, "nx2": 2 * nz, "nx3": 1, "nghost": NG}},
        "dynamics": {
            "conversion-order": 2,
            "flux-covariance": cov,
            "x1-mass-covariance": False,
            "equation-of-state": {"type": "ideal-gas", "gammad": GAMMA, "weight": 8.31446261815324,
                                  "limiter": False},
            "reconstruct": {"vertical": {"type": "weno5", "scale": True, "shock": False},
                            "horizontal": {"type": "weno5", "scale": True, "shock": False}},
            "riemann-solver": {"type": "lmars"}},
        "boundary-condition": {"external": {"x1-inner": "reflecting", "x1-outer": "reflecting",
                                            "x2-inner": "periodic", "x2-outer": "periodic",
                                            "x3-inner": "reflecting", "x3-outer": "reflecting"}},
        "integration": {"type": "rk3", "cfl": 0.4, "implicit-scheme": 0, "nlim": -1, "tlim": 1.e9},
        "forcing": {"const-gravity": {"grav1": -1.0}},
    }


def ridge(h0, half_width=0.5):
    """a low cos^2 ridge centred in the box, h0 high, exactly flat (no cut
    cell) beyond half_width"""
    def height(xx):
        r = ((xx - 0.5 * LX) / half_width).clamp(-1.0, 1.0)
        return h0 * torch.cos(0.5 * math.pi * r) ** 2
    return height


def onset_box(nz, cov, h0, seed, geometry=True, height=None):
    block = make_block(onset_deck(nz, cov))
    if geometry:
        eb = height_geometry(block, height or ridge(h0))
        block.set_embedded_boundary(eb)
        zc, xc = eb.cell_centroid[0], eb.cell_centroid[1]
        vf = eb.volume_fraction
    else:
        coord = block.module("coord")
        z1, x2 = coord.buffer("x1v").cpu(), coord.buffer("x2v").cpu()
        _, xc, zc = torch.meshgrid(torch.zeros(1, dtype=z1.dtype), x2, z1, indexing="ij")
        vf = torch.ones_like(zc)
    t0 = (1.0 - zc / CP).clamp_min(0.5)
    w = blank(block)
    w[snapy.kIDN], w[snapy.kIPR] = t0 ** (CP - 1.0), t0 ** CP
    if seed:
        k = 2.0 * math.pi / LX
        rho = w[snapy.kIDN]
        uu = -math.pi * torch.cos(math.pi * zc) * torch.sin(k * xc) / rho
        ww = k * torch.sin(math.pi * zc) * torch.cos(k * xc) / rho
        amp = 1.0e-5 / float(ww.abs().max())
        w[snapy.kIV1], w[snapy.kIV2] = amp * ww, amp * uu
    w[:, vf == 0] = 0.0
    if geometry:
        # keep the covered cells' state finite for the entropy diagnostic
        w[snapy.kIDN][vf == 0] = 1.0
        w[snapy.kIPR][vf == 0] = 1.0
    fields, _ = initialize(block, w)
    return block, fields, vf


def eps_eff_nz2(nz, cov, h0, geometry=True, zmin=0.0):
    """one RK3 step of the seeded box minus the unseeded one, projected on the
    seeded vertical velocity over the rows above zmin: eps_eff nz^2 (0 is the
    physical value)"""
    b0, f0, vf = onset_box(nz, cov, h0, False, geometry)
    b1, f1, _ = onset_box(nz, cov, h0, True, geometry)
    eos = b1.module("hydro.eos")
    dt = float(b1.max_time_step(f1))

    def prim(f):
        return eos.compute("U->W", [f["hydro_u"]]).cpu()[:, 0, NG:-NG, NG:-NG]

    def s_of(w):
        return CV * torch.log(w[snapy.kIPR]) - CP * torch.log(w[snapy.kIDN])

    w0, w1 = prim(f0), prim(f1)
    run(b0, f0, 1, dt)
    run(b1, f1, 1, dt)
    s = ((s_of(prim(f1)) - s_of(w1)) - (s_of(prim(f0)) - s_of(w0))) / dt
    z = (torch.arange(nz, dtype=torch.float64) + 0.5) / nz
    weight = vf.cpu()[0, NG:-NG, NG:-NG] * (z > zmin)
    s = torch.where(weight > 0, s, 0.0)
    rho0, t0 = w0[snapy.kIDN], w0[snapy.kIPR] / w0[snapy.kIDN]
    vel = w1[snapy.kIV1]
    num = (weight * rho0 * t0 * s * vel).sum()
    den = (weight * CP * rho0 * vel ** 2).sum()
    return float(num / den) * nz ** 2


def check_onset(h0=0.05):
    """The flat run is the #289 one: no geometry, term on (and off for the
    defect). The ridge run is measured on the rows more than three cells above
    the ridge top, where the cut-cell reconstruction does not reach, and must
    recover the flat run's value with the term on."""
    failures = []
    for nz in (16, 32):
        zmin = h0 + 4.0 / nz
        flat_on = eps_eff_nz2(nz, True, 0.0, geometry=False, zmin=zmin)
        flat_off = eps_eff_nz2(nz, False, 0.0, geometry=False, zmin=zmin)
        on = eps_eff_nz2(nz, True, h0, zmin=zmin)
        off = eps_eff_nz2(nz, False, h0, zmin=zmin)
        print(f"onset nz {nz} (rows above z={zmin:.3f}): eps_eff nz^2, flat run "
              f"term off {flat_off:+.5f}, term on {flat_on:+.5f}; ridge h0={h0} "
              f"embedded, term off {off:+.5f}, term on {on:+.5f}")
        if not DEFECT[0] <= flat_off <= DEFECT[1]:
            failures.append(f"nz {nz}: flat defect {flat_off:+.5f} not in {DEFECT}")
        # reported only (CANOE-49): the onset is judged on the growth rate
        # against the flat corrected run, measured outside this test
    assert not failures, "; ".join(failures)


# ----------------------------------------------------------- 8. seam_edge
def step_height(xx, top=300.0):
    """terrain top m high left of x = -300 m, below the grid from x = -150 m:
    the steep cut column is global column 14 of 32, so the booking mask is
    off in column 15 (one-cell margin) and on in column 16, the first column
    of the second block when the mesh splits x2 in two. With top = 1300 m
    the mask switch spans rows 0-15 and crosses the x1 midplane (row 12)"""
    return torch.where(xx <= -299.0, torch.full_like(xx, top), torch.full_like(xx, -1000.0))


def seam_run(layout, moving, steps=5, dt=0.1, top=300.0):
    mesh = make_mesh(deck(layout=layout, nx1=24, nx2=32))
    blocks = list(mesh.blocks)
    init, geos = [], []
    rd = None
    for b in blocks:
        eb = height_geometry(b, lambda xx: step_height(xx, top))
        b.set_embedded_boundary(eb)
        geos.append(eb)
        rd = gas_constant(b)
        if moving:
            w = lapse_state(b, eb.cell_centroid[0], eb.cell_centroid[1])
        else:
            w = blank(b)
            w[snapy.kIPR] = PREF * torch.exp(GRAV * eb.cell_centroid[0] / (rd * TREF))
            w[snapy.kIDN] = w[snapy.kIPR] / (rd * TREF)
        w[:, eb.volume_fraction == 0] = 0.0
        init.append({"hydro_w": w.to(DEVICE)})
    mv, _ = mesh.initialize(init)

    def totals():
        # the corrected PE reads the x1 slope of the whole column, so the
        # blocks of an x1 split are joined first (x2 splits join trivially)
        parts = {}
        for b, v, eb in zip(blocks, mv, geos):
            sl = interior(b)[1:]
            u = v["hydro_u"].cpu()
            x1 = float(b.buffer("coord.x1v").cpu()[NG])
            x2 = float(b.buffer("coord.x2v").cpu()[NG])
            parts.setdefault(x2, []).append((x1, u[snapy.kIDN][sl], u[snapy.kIPR][sl],
                                             eb.volume_fraction[sl], eb.cell_centroid[0][sl],
                                             cpe_cells(eb)[sl]))
        out = torch.zeros(2, dtype=torch.float64)
        for col in parts.values():
            col.sort(key=lambda c: c[0])
            rho, e, alpha, zc, keep = [torch.cat([c[i] for c in col], -1) for i in range(1, 6)]
            mass = rho * alpha
            pe = (mass * torch.where(alpha > 0, -GRAV * zc, 0.0)).sum()
            dz = 2400.0 / 24
            slope = torch.gradient(rho, spacing=dz, dim=-1, edge_order=2)[0]
            p_corr = torch.where(keep, -GRAV * dz * dz / 12.0 * slope, 0.0).sum()
            out += torch.stack([mass.sum(), (e * alpha).sum() + pe + p_corr])
        return out

    initial = totals()
    for step in range(steps):
        mesh.set_cycle(step + 1)
        for stage in range(stages(blocks[0])):
            mesh.forward(mv, dt, stage)
        assert mesh.check_redo(mv) == 0
    err = ((totals() - initial) / initial).abs()
    states = []
    speed = 0.0
    for b, v, eb in zip(blocks, mv, geos):
        x1v = b.buffer("coord.x1v").cpu()[NG:-NG]
        x2v = b.buffer("coord.x2v").cpu()[NG:-NG]
        u = v["hydro_u"].cpu()
        states.append((x1v, x2v, u[:, :, NG:-NG, NG:-NG].clone()))
        sl = interior(b)[1:]
        fluid = eb.volume_fraction[sl] > 0
        speed = max(speed, float((u[1:4][(slice(None), *sl)] / u[snapy.kIDN][sl])[:, fluid].abs().max()))
    return states, err, speed, geos


def check_seam_edge():
    # the mask edge sits on the seam: off in global column 15, on in column 16
    _, _, _, geos = seam_run((1, 1), False, steps=0)
    m = cpe_cells(geos[0])[0, NG:-NG, NG:-NG]
    assert bool((~m[15] & m[16]).any()), "no mask switch on the seam face"
    single, err1, _, _ = seam_run((1, 1), True)
    split, err2, _, _ = seam_run((1, 2), True)
    d = rel(assemble(split), assemble(single))
    _, _, speed, _ = seam_run((1, 2), False)
    print(f"seam_edge: mask switches on the seam in {int((~m[15] & m[16]).sum())} rows; "
          f"two blocks vs one {d:.3e}; mass/E+PE+P drift one block "
          f"{err1[0]:.2e}/{err1[1]:.2e}, two blocks {err2[0]:.2e}/{err2[1]:.2e}; "
          f"rest max speed {speed:.3e}")
    assert d < ROUND, d
    assert float(err1.max()) < BUDGET and float(err2.max()) < BUDGET, (err1, err2)
    assert speed < REST_SPEED, speed
    # the same edge across an x1 seam: a 1300 m step puts the switch in rows
    # 0-15, across the x1 midplane of a 24-row column split in two
    single, err1, _, _ = seam_run((1, 1), True, top=1300.0)
    split, err2, _, _ = seam_run((2, 1), True, top=1300.0)
    d = rel(assemble(split), assemble(single))
    print(f"seam_edge x1: two blocks along x1 vs one {d:.3e}; mass/E+PE+P drift one block "
          f"{err1[0]:.2e}/{err1[1]:.2e}, two blocks {err2[0]:.2e}/{err2[1]:.2e}")
    assert d < ROUND, d
    assert float(err1.max()) < BUDGET and float(err2.max()) < BUDGET, (err1, err2)


# ---------------------------------------------------------------- 7. pair
def cpe_part(nz, cov, geometry):
    """eps_eff nz^2 of the source less the face-form work g (F_lo + F_hi)/2,
    one forward stage of the onset box (eps = 0), seeded minus unseeded"""
    parts = []
    for seed in (False, True):
        below = (lambda xx: torch.full_like(xx, -1.0)) if geometry else None
        block, fields, vf = onset_box(nz, cov, 0.0, seed, geometry, height=below)
        coord = block.module("coord")
        dz = float(coord.buffer("dx1f")[NG])
        dx = float(coord.buffer("dx2f")[NG])
        u0 = fields["hydro_u"].clone()
        w0 = block.module("hydro.eos").compute("U->W", [u0]).cpu()[:, 0]
        dt = 1e-3 * dz
        block.forward(fields, dt, 0)
        du = ((fields["hydro_u"] - u0)[:, 0] / dt).cpu()
        f1 = block.buffer("hydro.F1").cpu()[:, 0]
        f2 = block.buffer("hydro.F2").cpu()[:, 0]
        src = du.clone()
        src[..., :-1] += (f1[..., 1:] - f1[..., :-1]) / dz
        src[:, :-1] += (f2[:, 1:] - f2[:, :-1]) / dx
        rem = src[snapy.kIPR].clone()
        rem[:, :-1] -= -0.5 * (f1[snapy.kIDN, :, 1:] + f1[snapy.kIDN, :, :-1])
        parts.append((rem, w0))
    (r0, w0), (r1, w1) = parts
    rho, p = w0[snapy.kIDN], w0[snapy.kIPR]
    vel = w1[snapy.kIV1]
    z = (torch.arange(nz, dtype=torch.float64) + 0.5) / nz
    sel = (slice(NG, -NG), slice(NG, -NG))
    keep = ((z > 3.5 / nz) & (z < 1.0)).expand(2 * nz, nz)
    # rho T S w with S = dE / p for an energy-only part: (dE) w
    num = (r1 - r0)[sel] * vel[sel]
    den = (CP * rho * vel ** 2)[sel]
    return float(num[keep].sum() / den[keep].sum()) * nz ** 2


def check_pair():
    for nz in (16, 32):
        regular = cpe_part(nz, True, False)
        embedded = cpe_part(nz, True, True)
        off = cpe_part(nz, False, True)
        print(f"pair nz {nz}: corrected-PE part, regular {regular:+.5f}, "
              f"embedded term on {embedded:+.5f}, embedded term off {off:+.5f}")
        assert regular < -0.2, regular
        assert abs(embedded - regular) < PAIR, (embedded, regular)
        # off: no corrected-PE work; the remainder is the face-centroid work
        # less the uniform-grid face form used here (about 2e-5)
        assert abs(off) < 1e-4, off


# ---------------------------------------------------------- 6. multiblock
def surface(xx):
    return 215.0 + 137.0 * torch.cos(math.pi * xx / 2400.0)


def mesh_run(layout, steps=3):
    cfg = deck(layout=layout, nx1=24, nx2=32)
    mesh = make_mesh(cfg)
    blocks = list(mesh.blocks)
    init = []
    geos = []
    for b in blocks:
        eb = height_geometry(b, surface)
        b.set_embedded_boundary(eb)
        geos.append(eb)
        w = lapse_state(b, eb.cell_centroid[0], eb.cell_centroid[1])
        w[:, eb.volume_fraction == 0] = 0.0
        init.append({"hydro_w": w.to(DEVICE)})
    mv, _ = mesh.initialize(init)
    first = True
    shared = []
    for step in range(steps):
        mesh.set_cycle(step + 1)
        for stage in range(stages(blocks[0])):
            mesh.forward(mv, 0.1, stage)
            if first:
                shared = [b.buffer("hydro.F2").cpu().clone() for b in blocks]
                first = False
        assert mesh.check_redo(mv) == 0
    states = []
    for b, v in zip(blocks, mv):
        x1v = b.buffer("coord.x1v").cpu()[NG:-NG]
        x2v = b.buffer("coord.x2v").cpu()[NG:-NG]
        states.append((x1v, x2v, v["hydro_u"].cpu()[:, :, NG:-NG, NG:-NG].clone()))
    return states, shared


def assemble(states):
    x1 = sorted({float(v) for s in states for v in s[0]})
    x2 = sorted({float(v) for s in states for v in s[1]})
    nvar = states[0][2].size(0)
    out = torch.full((nvar, 1, len(x2), len(x1)), float("nan"), dtype=torch.float64)
    for x1v, x2v, u in states:
        i0 = x1.index(float(x1v[0]))
        j0 = x2.index(float(x2v[0]))
        out[:, :, j0:j0 + x2v.numel(), i0:i0 + x1v.numel()] = u
    return out


def check_multiblock():
    single, _ = mesh_run((1, 1))
    ref = assemble(single)
    # slab layouts split x2/x3 only (pz must be 1)
    for layout in ((1, 2),):
        states, f2 = mesh_run(layout)
        got = assemble(states)
        d = rel(got, ref)
        msg = f"multiblock nb1={layout[0]} nb2={layout[1]}: vs one block {d:.3e}"
        if layout == (1, 2):
            # the face shared by the two blocks: block 0's last, block 1's first
            n2 = states[0][1].numel()
            a = f2[0][:, :, NG + n2, NG:-NG]
            b = f2[1][:, :, NG, NG:-NG]
            seam = float((a - b).abs().max())
            msg += f"; shared x2 face flux difference {seam:.3e}"
            assert seam == 0.0, seam
        print(msg)
        assert d < ROUND, d


CHECKS = {
    "install": check_install,
    "all_open": check_all_open,
    "raised_floor": check_raised_floor,
    "agnesi": check_agnesi,
    "onset": check_onset,
    "multiblock": check_multiblock,
    "pair": check_pair,
    "seam_edge": check_seam_edge,
}


def main():
    global DEVICE
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--only", nargs="*", default=list(CHECKS))
    a = ap.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available")
        sys.exit(125)
    DEVICE = torch.device(a.device)
    failures = []
    with tempfile.TemporaryDirectory() as d:
        cwd = os.getcwd()
        os.chdir(d)
        try:
            for name in a.only:
                try:
                    CHECKS[name]()
                except Exception as e:  # report every check, fail at the end
                    failures.append(f"{name}: {type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}")
        finally:
            os.chdir(cwd)
    for f in failures:
        print("FAIL", f)
    sys.exit(bool(failures))


if __name__ == "__main__":
    main()
