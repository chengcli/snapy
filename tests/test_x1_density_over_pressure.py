"""#494: dynamics/reconstruct/vertical/density-over-reference-pressure, explicit x1 step.

At uniform composition and wind no cell may leave the range of the two starting
temperatures. The default x1 density reference contains a temperature jump, so
the limiter does not see it and cells miss by 11 to 189 K once x1 gravity is on.

  --case jump      moving temperature jumps stay in range; a contact stays at rest.
                   With --without-key the default reference runs, and must fail.
  --case order     smooth wave: the order of convergence is in the RECORDED range
                   below. This is an exception to the rule the form was scored
                   with (order >= default - 0.1), not a pass of that rule.
  --case split     a grid split in x2 (2 and 4 blocks) or x1 equals one block
                   within 1e-9 K and 1e-9 m/s
  --case restart   a run resumed from a restart file equals the uninterrupted
                   run bit for bit; the resuming deck sets the key, not the file
  --case refusals  every configuration that is not tested is refused, when the
                   block is built and when Python changes a built block
  --case cuda      the key is refused on a CUDA device (skips without one)

See docs/derivations/494-density-over-reference-pressure.md.
"""
import argparse
import math
import pathlib
import sys
import tempfile

import torch
import yaml

import snapy
from cuda_build import build_has_cuda, skip

KEY = "density-over-reference-pressure"
DECK = """
reference-state: {Tref: 0., Pref: 100000.}
species:
- {name: H2, composition: {H: 2}, cv_R: 2.5, phase: gas}
- {name: He, composition: {He: 1}, cv_R: 1.5, phase: gas}
- {name: H2O, composition: {H: 2, O: 1}, cv_R: 3., phase: gas}
geometry:
  type: cartesian
  bounds: {x1min: 0., x1max: 192000., x2min: 0., x2max: 6400000., x3min: 0., x3max: 1.}
  cells: {nx1: 384, nx2: 1, nx3: 1, nghost: 3}
distribute: {layout: slab, backend: gloo, nb2: 1, nb3: 1, blocks_per_process: 1}
dynamics:
  precision: float64
  equation-of-state: {type: ideal-moist, density-floor: 1.e-10, pressure-floor: 1.e-10, limiter: true}
  reconstruct:
    vertical: {type: weno5, scale: true, shock: true}
    horizontal: {type: weno5, scale: true, shock: true}
  riemann-solver: {type: hllc}
boundary-condition:
  external: {x1-inner: reflecting, x1-outer: reflecting, x2-inner: periodic, x2-outer: periodic, x3-inner: periodic, x3-outer: periodic}
integration: {type: rk3, cfl: 0.3, implicit-scheme: 0, nlim: -1, tlim: 1.e9, ncycle_out: 0, execution: eager}
forcing: {const-gravity: {grav1: -10.}}
outputs: []
"""
RU = 8.314462618
MU = torch.tensor([0.002016, 0.004002602, 0.018015], dtype=torch.float64)

LIMIT_MOVING = 0.1  # K; at most 0.019 K measured with the key
LIMIT_REST = 0.02  # K, and 1e-3 m/s, after 320 steps
# Order of convergence on the smooth wave, from the finest two grids and fitted
# over all four, for temperature and density. Recorded, not a pass: rule 4 asked
# for the default's order - 0.1.
# The range is also in the amended rule, dated after scoring (see the note).
ORDER_KEY = (1.84, 2.00)
ORDER_DEFAULT = (2.08, 2.24)


def put(cfg, path, value):
    *head, last = path.split("/")
    for name in head:
        cfg = cfg.setdefault(name, {})
    cfg[last] = value


def make_mesh(cfg, blocks=1, folder=None):
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
        yaml.safe_dump(cfg, f)
        f.flush()
        options = snapy.MeshOptions.from_yaml(f.name)
        if blocks > 1:
            options.blocks_per_process(blocks)
        if folder:
            options.block().output_dir(folder)
        return snapy.Mesh(options)


def column(t, y, g, dz, wind):
    """primitives of a discretely balanced column: temperature t, vapour y"""
    n = t.numel()
    w = torch.zeros(7, 1, 1, n, dtype=torch.float64)
    w[6] = y
    w[5] = (1 - w[6]) * (0.15 * MU[1] / (0.85 * MU[0] + 0.15 * MU[1]))
    r = (RU / MU * torch.stack((1 - w[5] - w[6], w[5], w[6]), -1)).sum(-1)[0, 0]
    p = 1e5 * torch.exp(torch.cumsum(g * dz / (r * t), 0))
    w[4, 0, 0], w[0, 0, 0] = p, p / (r * t)
    w = snapy.balance_column(w, torch.full((n,), dz, dtype=torch.float64), -g,
                             rtol=1e-12, max_iter=6000)[0]
    w[1] = wind
    return w


def jump(n, low, high):
    a = torch.full((n,), high, dtype=torch.float64)
    a[: n // 2] = low
    return a


def ghosts(w):
    return torch.nn.functional.pad(w, (3, 3, 0, 0, 0, 0), mode="replicate")


def primitives(block, state):
    """interior primitives and temperature"""
    inner = tuple(block.part((0, 0, 0), False))
    eos = block.module("hydro.eos")
    prim = eos.compute("U->W", (state["hydro_u"].clone(),))
    return prim[inner], eos.compute("W->T", (prim,))[inner[1:]]


def advance(mesh, states, dt, steps, each=None):
    for k in range(steps):
        mesh.set_cycle(k + 1)
        for stage in range(3):
            mesh.forward(states, dt, stage)
        assert not mesh.check_redo(states)
        if each:
            each()


def run_jump(key, g, temps, vapour, wind, steps, n=384, dz=500.0, dt=0.3125, **changes):
    cfg = yaml.safe_load(DECK)
    put(cfg, "forcing/const-gravity/grav1", g)
    if key:
        put(cfg, f"dynamics/reconstruct/vertical/{KEY}", True)
    for path, value in changes.items():
        put(cfg, path, value)
    mesh = make_mesh(cfg)
    block = mesh.blocks[0]
    block.to(torch.device("cpu"))
    w = column(jump(n, *temps), jump(n, *vapour), g, dz, wind)
    states = mesh.initialize([{"hydro_w": ghosts(w)}])[0]
    seen = {"peak": 0.0, "speed": 0.0}

    def look():
        prim, t = primitives(block, states[0])
        t = t[0, 0, n // 2 - 16 : n // 2 + 16]
        assert bool(torch.isfinite(t).all())
        seen["peak"] = max(seen["peak"], float(t.max()) - max(temps), min(temps) - float(t.min()))
        seen["speed"] = float((prim[1] - wind).abs().max())

    advance(mesh, states, dt, steps, look)
    return seen["peak"], seen["speed"], states[0]["hydro_u"].clone()


def report(ok, text):
    print("ok  " if ok else "FAIL", text, flush=True)
    return 0 if ok else 1


def case_jump(key):
    bad = 0
    cases = [(g, t, (0.65, 0.65), -40.0) for g in (-10.0, -1e-3) for t in ((250.0, 348.0), (348.0, 250.0))]
    cases.append((-10.0, (200.0, 500.0), (0.30, 0.30), -80.0))
    for g, t, y, wind in cases:
        peak, _, _ = run_jump(key, g, t, y, wind, 80)
        bad += report(peak <= LIMIT_MOVING, f"moving jump {t[0]:g}/{t[1]:g} K at {wind:g} m/s, g {g:g}: "
                      f"{peak:.4g} K out of range (limit {LIMIT_MOVING})")
    peak, speed, _ = run_jump(key, -10.0, (348.0, 348.0), (0.80, 0.05), 0.0, 320)
    bad += report(peak <= LIMIT_REST and speed <= 1e-3,
                  f"contact at rest: {peak:.4g} K, {speed:.3g} m/s (limits {LIMIT_REST}, 0.001)")
    if key:
        # two settings the runs above leave at one value: neither changes the state
        base = run_jump(True, -10.0, (250.0, 348.0), (0.65, 0.65), -40.0, 40)[2]
        for path, value in (("dynamics/equation-of-state/limiter", False), ("dynamics/face-event-counts", True)):
            u = run_jump(True, -10.0, (250.0, 348.0), (0.65, 0.65), -40.0, 40, **{path: value})[2]
            bad += report(torch.equal(u, base), f"{path} {value}: state bitwise equal")
    return bad


def wave_error(key, wavy_vapour, n):
    """mean error of T and density against the start profile moved 2 km down"""
    dz, dt, steps = 192000.0 / n, 120.0 / n, 40 * n // 192
    cfg = yaml.safe_load(DECK)
    put(cfg, "geometry/cells/nx1", n)
    if key:
        put(cfg, f"dynamics/reconstruct/vertical/{KEY}", True)
    mesh = make_mesh(cfg)
    block = mesh.blocks[0]
    block.to(torch.device("cpu"))
    phase = 2 * math.pi * (torch.arange(n, dtype=torch.float64) + 0.5) * dz / 24000.0
    y = 0.30 + 0.10 * torch.cos(phase) if wavy_vapour else torch.full((n,), 0.30, dtype=torch.float64)
    w = column(300.0 + 30.0 * torch.sin(phase), y, -10.0, dz, -80.0)
    states = mesh.initialize([{"hydro_w": ghosts(w)}])[0]
    prim0, t0 = primitives(block, states[0])
    advance(mesh, states, dt, steps)
    prim, t = primitives(block, states[0])
    shift, mid = round(-80.0 * steps * dt / dz), slice(n // 3, n - n // 3)
    return [float((a - torch.roll(b, shift, -1))[..., mid].abs().mean())
            for a, b in ((t, t0), (prim[0], prim0[0]))]


def case_order():
    bad = 0
    grids = (192, 384, 768, 1536)
    for wavy in (False, True):
        errors = {key: [wave_error(key, wavy, n) for n in grids] for key in (False, True)}
        for q, name in enumerate(("temperature", "density")):
            for key, (low, high) in ((True, ORDER_KEY), (False, ORDER_DEFAULT)):
                e = [-math.log2(row[q]) for row in errors[key]]
                finest = e[3] - e[2]
                fitted = sum((k - 1.5) * v for k, v in enumerate(e)) / 5.0
                ok = all(low - 0.005 <= o <= high + 0.005 for o in (finest, fitted))
                bad += report(ok, f"order of {name}, vapour 0.30{' +- 0.10' if wavy else ''}, "
                              f"{'key' if key else 'default'}: finest two {finest:.3f}, fitted {fitted:.3f} "
                              f"(recorded range {low:.2f} to {high:.2f})")
            ratio = max(a[q] / b[q] for a, b in zip(errors[True], errors[False]))
            bad += report(ratio <= 1.2, f"  largest error ratio, key / default: {ratio:.3g} (limit 1.2)")
    return bad


def split_deck(nb1, nb2, nx1=128, nx2=16):
    cfg = yaml.safe_load(DECK)
    put(cfg, "geometry/cells", {"nx1": nx1, "nx2": nx2, "nx3": 1, "nghost": 3})
    put(cfg, "geometry/bounds/x1max", 500.0 * nx1)
    put(cfg, "geometry/bounds/x2max", 500.0 * nx2)
    put(cfg, "distribute", {"layout": "cubed", "backend": "gloo", "nb1": nb1, "nb2": nb2, "nb3": 1,
                            "blocks_per_process": nb1 * nb2})
    put(cfg, f"dynamics/reconstruct/vertical/{KEY}", True)
    return cfg


def run_split(nb1, nb2, nx1=128, nx2=16, steps=60):
    mesh = make_mesh(split_deck(nb1, nb2, nx1, nx2), nb1 * nb2)
    states, where = start_split(mesh, nb1, nb2, nx1, nx2)
    advance(mesh, states, 0.3125, steps)
    out = torch.full((8, nx2, nx1), math.nan, dtype=torch.float64)
    for block, state, (js, is_) in zip(mesh.blocks, states, where):
        prim, t = primitives(block, state)
        out[:7, js, is_], out[7, js, is_] = prim[:, 0], t[0]
    return out


def start_split(mesh, nb1, nb2, nx1=128, nx2=16):
    """200/500 K jump whose height varies in x2, wind in x1 and x2"""
    w = torch.zeros(7, 1, nx2, nx1, dtype=torch.float64)
    for j in range(nx2):
        h = nx1 // 2 + round(2 * math.sin(2 * math.pi * (j + 0.5) / nx2))
        t = torch.full((nx1,), 500.0, dtype=torch.float64)
        t[:h] = 200.0
        w[:, 0, j] = column(t, 0.30, -10.0, 500.0, -80.0)[:, 0, 0]
    w[2] = 30.0
    full = ghosts(w)
    start, where = [], []
    for block in mesh.blocks:
        block.to(torch.device("cpu"))
        inner = tuple(block.part((0, 0, 0), False))
        coord = block.module("coord")
        i0 = round(float(coord.buffer("x1f")[3]) / 500.0)
        j0 = round(float(coord.buffer("x2v")[inner[2]][0]) / 500.0 - 0.5)
        m1, m2 = nx1 // nb1, nx2 // nb2
        rows = [(j0 + k - 3) % nx2 for k in range(m2 + 6)]
        start.append({"hydro_w": full[:, :, rows, i0 : i0 + m1 + 6].contiguous()})
        where.append((slice(j0, j0 + m2), slice(i0, i0 + m1)))
    return mesh.initialize(start)[0], where


def restart_mesh(blocks, key, folder):
    """1 block: the 1-D 250/348 K jump. 4 blocks: the 2-D jump, split 2 x 2"""
    cfg = split_deck(2, 2) if blocks == 4 else yaml.safe_load(DECK)
    put(cfg, f"dynamics/reconstruct/vertical/{KEY}", key)
    cfg["outputs"] = [{"type": "restart", "dt": 1e9}]
    mesh = make_mesh(cfg, blocks, folder)
    for block in mesh.blocks:
        block.to(torch.device("cpu"))
    return mesh


def start_restart(mesh):
    if len(mesh.blocks) == 4:
        return start_split(mesh, 2, 2)[0]
    w = column(jump(384, 250.0, 348.0), 0.65, -10.0, 500.0, -40.0)
    return mesh.initialize([{"hydro_w": ghosts(w)}])[0]


def snapshot(states):
    return [{name: v.clone() for name, v in state.items() if name in ("hydro_u", "hydro_w")} for state in states]


def continued(mesh, states, steps):
    """the next CFL step, then the interior state and temperature after fixed steps"""
    limit = float(mesh.max_time_step(states))
    advance(mesh, states, 0.3125, steps)
    out = []
    for block, state in zip(mesh.blocks, states):
        inner = tuple(block.part((0, 0, 0), False))
        out += [state["hydro_u"][inner].clone(), primitives(block, state)[1]]
    return limit, out


def same(a, b):
    return a[0] == b[0] and all(torch.equal(x, y) and bool(torch.isfinite(x).all()) for x, y in zip(a[1], b[1]))


def apart(a, b):
    return max(float((x - y).abs().max()) for x, y in zip(a[1][1::2], b[1][1::2]))


def case_restart():
    """Tolerance zero, set before the first run: the file holds the FP64 state
    itself, a stage takes nothing from earlier steps, and each block runs on one
    thread."""
    bad, half = 0, 40
    for blocks in (1, 4):
        for key in (True, False):
            name = f"{blocks} block{'s' if blocks > 1 else ''}, written with the key {'on' if key else 'off'}"
            with tempfile.TemporaryDirectory() as folder:
                mesh = restart_mesh(blocks, key, folder)
                states = start_restart(mesh)
                advance(mesh, states, 0.3125, half)
                straight = continued(mesh, states, half)

                mesh = restart_mesh(blocks, key, folder)
                states = start_restart(mesh)
                advance(mesh, states, 0.3125, half)
                saved, time = snapshot(states), half * 0.3125
                mesh.make_outputs(states, time, final_write=True)
                files = list(pathlib.Path(folder).glob("*.restart"))
                assert len(files) == 1, files

                resumed = {}
                for deck in (key, not key):
                    mesh = restart_mesh(blocks, deck, folder)
                    states, t = mesh.initialize_from_restart(str(files[0]))
                    loaded = t == time and all(torch.equal(a["hydro_u"], b["hydro_u"]) for a, b in zip(states, saved))
                    resumed[deck] = continued(mesh, states, half)
                    bad += report(loaded, f"{name}, resumed {'on' if deck else 'off'}: time and state read back bitwise")
                bad += report(same(resumed[key], straight), f"{name}: resumed equals uninterrupted bitwise, "
                              f"largest difference {apart(resumed[key], straight):.3g} K")

                # the other setting: as a block of that setting given the state in memory
                mesh = restart_mesh(blocks, not key, folder)
                states = start_restart(mesh)
                for state, old in zip(states, saved):
                    for field, value in old.items():
                        state[field].copy_(value)
                other = continued(mesh, states, half)
                gap = apart(other, straight)
                bad += report(same(resumed[not key], other) and gap > 0.1,
                              f"{name}, resumed with the other setting: the deck's setting runs, bitwise; "
                              f"{gap:.3g} K from the uninterrupted run")
    return bad


def case_split():
    bad = 0
    one = run_split(1, 1)
    assert bool(torch.isfinite(one).all())
    spread = float((one[7] - one[7][:1]).abs().max())
    bad += report(spread > 1.0, f"the one-block run varies in x2: {spread:.3g} K")
    for nb1, nb2 in ((1, 2), (1, 4), (2, 1), (2, 2)):
        d = (run_split(nb1, nb2) - one).abs()
        dt, dw = float(d[7].max()), float(d[1:4].max())
        bad += report(dt <= 1e-9 and dw <= 1e-9, f"nb1 {nb1}, nb2 {nb2} against one block: {dt:.3g} K, {dw:.3g} m/s")
    return bad


D, R, G = "dynamics", "dynamics/reconstruct", "forcing/const-gravity"
CLOUD = {"species/3": {"name": "H2O(l)", "composition": {"H": 2, "O": 1}, "cv_R": 9.0, "phase": "liquid"},
         "reactions": [{"equation": "H2O <=> H2O(l)", "type": "nucleation",
                        "rate-constant": {"formula": "h2o_ideal"}}]}
FORCINGS = "a forcing other than const-gravity"
REFUSED = {  # name: (text of the refusal, changes to the deck)
    "implicit-scheme 1": ("requires integration/implicit-scheme 0", {"integration/implicit-scheme": 1}),
    "implicit-scheme 9": ("requires integration/implicit-scheme 0", {"integration/implicit-scheme": 9}),
    "rk2": ("requires integration/type rk3", {"integration/type": "rk2"}),
    "perturbation": ("not available with dynamics/perturbation", {f"{D}/perturbation": True, f"{D}/reference-column": {
        "pressure": [1.1e5, 1.0e3], "temperature": [348.0, 348.0], "height": [0.0, 192000.0]}}),
    "perturbation-flux": ("not available with dynamics/perturbation-flux",
                          {f"{D}/anomaly": True, f"{D}/perturbation-flux": True}),
    "anomaly": ("not available with dynamics/anomaly", {f"{D}/anomaly": True}),
    "float32": ("requires dynamics/precision float64", {f"{D}/precision": "float32"}),
    "conversion-order 4": ("requires dynamics/conversion-order 2", {f"{D}/conversion-order": 4}),
    "wall clamp off": ("requires dynamics/wb-wall-clamp true", {f"{D}/wb-wall-clamp": False}),
    "flux covariance off": ("requires dynamics/flux-covariance true", {f"{D}/flux-covariance": False}),
    "x1 mass covariance": ("not available with dynamics/x1-mass-covariance", {f"{D}/x1-mass-covariance": True}),
    "acoustic filter": ("not available with dynamics/acoustic-filter", {f"{D}/acoustic-filter": True}),
    "x2 flux off": ("not available with dynamics/disable-flux", {f"{D}/disable-flux-x2": True}),
    "sedimentation": ("not available with sedimentation", {**CLOUD, "sedimentation": {
        "radius": {"H2O(l)": 1e-5}, "density": {"H2O(l)": 1e3}, "const-vsed": {"H2O(l)": -5.0}}}),
    "equation of state": ("requires the ideal-moist", {f"{D}/equation-of-state/type": "moist-mixture"}),
    "cloud": ("not available with cloud species", CLOUD),
    "scalar": ("not available with passive scalars",
               {"scalar": {"nvar": 1, "names": ["trace"], "reconstruct": {"type": "weno5"}}}),
    "riemann": ("requires the hllc riemann solver", {f"{D}/riemann-solver/type": "lmars"}),
    "vertical type": ("requires reconstruct/vertical type weno5", {f"{R}/vertical/type": "cp5"}),
    "vertical scale": ("requires reconstruct/vertical scale true", {f"{R}/vertical/scale": False}),
    "vertical shock": ("requires reconstruct/vertical shock true", {f"{R}/vertical/shock": False}),
    "coriolis": (FORCINGS, {"forcing/coriolis": {"omega1": 1e-4}}),
    "diffusion": (FORCINGS, {"forcing/diffusion": {"nu_iso": 1.0, "kappa_iso": 1.0}}),
    "body heat": (FORCINGS, {"forcing/body-heat": {"dTdt": 1e-5, "pmin": 0.0, "pmax": 1e5}}),
    "bottom heat": (FORCINGS, {"forcing/bot-heat": {"flux": 1.0}}),
    "top cooling": (FORCINGS, {"forcing/top-cool": {"flux": -1.0}}),
    "bottom temperature": (FORCINGS, {"forcing/relax-bot-temp": {"tau": 1e5, "btemp": 348.0}}),
    "top sponge": (FORCINGS, {"forcing/top-sponge-lyr": {"tau": 1e5, "width": 5e3}}),
    "upward gravity": ("requires grav1 <= 0", {f"{G}/grav1": 10.0}),
    "horizontal gravity": ("requires grav2 = grav3 = 0", {f"{G}/grav2": 1.0}),
    "hydrostatic": ("requires non-hydrostatic 1", {f"{G}/non-hydrostatic": 0.5}),
    "spherical grid": ("requires a cartesian grid", {
        "geometry": {"type": "spherical-polar", "bounds": {"x1min": 5e7, "x1max": 5.0192e7, "x2min": 1.52,
                                                         "x2max": 1.62, "x3min": 0.0, "x3max": 0.1},
                     "cells": {"nx1": 384, "nx2": 1, "nx3": 1, "nghost": 3}}}),
    "3-D": ("requires one x3 cell", {"geometry/cells/nx2": 8, "geometry/cells/nx3": 8}),
    "periodic x1": ("not available with periodic x1", {
        "boundary-condition/external/x1-inner": "periodic", "boundary-condition/external/x1-outer": "periodic",
        "distribute": {"layout": "cubed", "backend": "gloo", "nb1": 2, "nb2": 1, "nb3": 1, "blocks_per_process": 2}}),
    "open top": ("requires reflecting x1-inner and x1-outer", {"boundary-condition/external/x1-outer": "outflow"}),
    "x2 walls": ("requires periodic x2", {"geometry/cells/nx2": 8, "boundary-condition/external/x2-inner": "reflecting",
                                          "boundary-condition/external/x2-outer": "reflecting"}),
    "horizontal type": ("requires reconstruct/horizontal type weno5",
                        {"geometry/cells/nx2": 8, f"{R}/horizontal/type": "wenoz"}),
}


def try_build(changes, key, section="vertical"):
    cfg = yaml.safe_load(DECK)
    for path, value in changes.items():
        if path == "species/3":
            cfg["species"].append(value)
        else:
            put(cfg, path, value)
    if key:
        put(cfg, f"{R}/{section}/{KEY}", True)
    try:
        make_mesh(cfg, cfg["distribute"]["blocks_per_process"])
        return "built"
    except Exception as error:  # the text is what is tested
        return str(error).split("\n")[0]


def step_after(change, key=True, g=-10.0):
    """build with the deck's settings, change an option from Python, step once"""
    cfg = yaml.safe_load(DECK)
    put(cfg, f"{R}/vertical/{KEY}", key)
    mesh = make_mesh(cfg)
    block = mesh.blocks[0]
    block.to(torch.device("cpu"))
    w = column(jump(384, 348.0, 348.0), 0.30, g, 500.0, 0.0)
    states = mesh.initialize([{"hydro_w": ghosts(w)}])[0]
    change(block)
    try:
        mesh.forward(states, 0.1, 0)
        return "stepped"
    except Exception as error:
        return str(error).split("\n")[0]


class PassForcing(torch.nn.Module):
    def forward(self, variables: "dict[str, torch.Tensor]", dt: float, stage: int) -> "dict[str, torch.Tensor]":
        return {"hydro_du": torch.zeros_like(variables["hydro_u"])}


def user_forcing(block):
    with tempfile.NamedTemporaryFile(suffix=".pt") as f:
        torch.jit.script(PassForcing().eval()).save(f.name)
        block.set_user_stage_forcings([f.name])


def implicit_options():
    options = snapy.ImplicitOptions()
    options.scheme(1)
    return options


def case_refusals():
    bad = 0
    for name, (text, changes) in REFUSED.items():
        off, on = try_build(changes, False), try_build(changes, True)
        bad += report(off == "built" and KEY in on and text in on, f"{name}: off: {off} | on: {on[:150]}")
    on = try_build({}, True, "horizontal")
    bad += report("the key belongs to vertical" in on, f"horizontal section: {on[:150]}")
    bad += report(try_build({}, True) == "built", "the test's own deck builds with the key")

    hydro = lambda block: block.module("hydro").options
    changed = {  # options of a built block changed from Python
        "nothing": ("stepped", lambda b: None),
        "implicit scheme": ("implicit-scheme 0", lambda b: hydro(b).icorr(implicit_options())),
        "conversion order": ("conversion-order 2", lambda b: hydro(b).conversion_order(4)),
        "flux covariance": ("flux-covariance true", lambda b: hydro(b).flux_covariance(False)),
        "acoustic filter": ("acoustic-filter", lambda b: hydro(b).acoustic_filter(True)),
        "vertical type": ("vertical type weno5", lambda b: hydro(b).recon1().interp().type("cp5")),
        "vertical shock": ("vertical shock true", lambda b: hydro(b).recon1().shock(False)),
        "gravity": ("grav1 <= 0", lambda b: hydro(b).grav().grav1(10.0)),
        "user forcing": (FORCINGS, user_forcing),
        "the key": ("was switched after", lambda b: hydro(b).recon1().density_over_reference_pressure(False)),
    }
    for name, (text, change) in changed.items():
        got = step_after(change)
        bad += report(text in got, f"changed on a built block, {name}: {got[:150]}")
    got = step_after(lambda b: hydro(b).recon1().density_over_reference_pressure(True), key=False)
    bad += report("was switched after" in got, f"key switched on after the build: {got[:150]}")
    got = step_after(lambda b: hydro(b).acoustic_filter(False), key=False)
    bad += report(got == "stepped", f"key off, untouched block: {got[:150]}")
    bad += embedded_boundary()
    return bad


def embedded_boundary():
    """an embedded boundary is set on a built block"""
    import test_eb_moist_gravity as eb

    result, dump = {}, yaml.safe_dump
    for key in (False, True):
        def patched(cfg, *args, **kwargs):
            cfg["species"] = cfg["species"][:2]
            cfg.pop("reactions", None)
            for section in cfg["dynamics"]["reconstruct"].values():
                section.update(scale=True, shock=True)
            cfg["dynamics"]["flux-covariance"] = True
            cfg["dynamics"]["equation-of-state"]["limiter"] = True
            cfg["boundary-condition"]["external"].update({"x2-inner": "periodic", "x2-outer": "periodic"})
            if key:
                cfg["dynamics"]["reconstruct"]["vertical"][KEY] = True
            return dump(cfg, *args, **kwargs)

        yaml.safe_dump = patched
        try:
            with tempfile.TemporaryDirectory() as folder:
                block = eb.deck(folder, "ideal-moist", temp=300.0)
        finally:
            yaml.safe_dump = dump
        try:
            eb.terrain(block, 2400.0)
            result[key] = "set"
        except Exception as error:
            result[key] = str(error).split("\n")[0]
    return report(result[False] == "set" and "not available with an embedded boundary" in result[True],
                  f"embedded boundary: off: {result[False][:80]} | on: {result[True][:150]}")


def case_cuda():
    if not build_has_cuda():
        skip("the refusal on CUDA needs a CUDA build and a visible device")
    result = {}
    for key in (False, True):
        cfg = yaml.safe_load(DECK)
        put(cfg, f"{R}/vertical/{KEY}", key)
        mesh = make_mesh(cfg)
        block = mesh.blocks[0]
        block.to(torch.device("cuda:0"))
        w = ghosts(column(jump(384, 250.0, 348.0), 0.65, -10.0, 500.0, -40.0)).to("cuda:0")
        try:
            states = mesh.initialize([{"hydro_w": w}])[0]
            mesh.forward(states, 0.1, 0)
            result[key] = "stepped"
        except Exception as error:
            result[key] = str(error).split("\n")[0]
    return report(result[False] == "stepped" and KEY in result[True] and "on the CPU only" in result[True],
                  f"CUDA: off: {result[False][:150]} | on: {result[True][:200]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, choices=("jump", "order", "split", "restart", "refusals", "cuda"))
    parser.add_argument("--without-key", action="store_true", help="case jump with the default reference: must fail")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    if args.case == "jump":
        bad = case_jump(not args.without_key)
    else:
        cases = {"order": case_order, "split": case_split, "restart": case_restart, "refusals": case_refusals,
                 "cuda": case_cuda}
        bad = cases[args.case]()
    print(f"{args.case}: {bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
