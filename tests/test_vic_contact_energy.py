"""CPU regression for the experimental gas-only partial VIC contact option."""
import math
import tempfile
from pathlib import Path

import snapy
import torch
import yaml

from test_vic_counterflow import CASE


@torch.no_grad()
def measure(
    speed=0.0,
    upper=348.0,
    offset=0.0,
    wave=False,
    steps=20,
    depth=384,
    vapor=(0.65, 0.05),
    dt=1.25,
):
    cfg = yaml.safe_load(CASE)
    cfg["geometry"]["cells"]["nx1"] = depth
    cfg["geometry"]["bounds"]["x1max"] = 500.0 * depth
    cfg["species"][2]["u0_R"] = offset
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "contact.yaml"
        path.write_text(yaml.safe_dump(cfg))
        mesh = snapy.Mesh(snapy.MeshOptions.from_yaml(str(path)))
    block = mesh.blocks[0]
    block.to(torch.device("cpu"))
    sl = tuple(block.part((0, 0, 0), False))
    eos = block.module("hydro.eos")
    w = torch.zeros_like(dict(block.named_buffers())["hydro.D"])[sl].contiguous()
    z = torch.arange(depth, dtype=w.dtype) + 0.5
    low = z < depth / 2
    w[6] = torch.where(low, *vapor)
    md = 0.85 * 0.002016 + 0.15 * 0.004002602
    w[5] = (1.0 - w[6]) * (0.15 * 0.004002602 / md)
    w[4] = 1.0e5
    w[1] = speed
    w[0] = 1.0
    target = torch.where(low, 348.0, upper)
    w[0] = eos.compute("W->T", (w,)) / target
    if wave:
        shape = torch.cos(math.pi * z / depth)
        gamma = 1.0 + (0.65 / md + 0.35 / 0.018015) / (
            0.65 * 2.35 / md + 0.35 * 3.0 / 0.018015
        )
        period = 1000.0 * depth / math.sqrt(gamma * 1.0e5 / float(w[0, 0, 0, 0]))
        dt = period / steps
        w[0] *= 1.0 + 1.0e-4 / gamma * shape
        w[4] += 10.0 * shape
    seed = torch.nn.functional.pad(w, (3, 3, 3, 3, 0, 0), mode="replicate")
    state, _ = mesh.initialize([{"hydro_w": seed}])

    def totals():
        return state[0]["hydro_u"][sl][[0, 5, 6, 4]].sum((1, 2, 3))

    # A vertical wind is incompatible with the reflecting end walls.
    # Only sample the central contact before either end wave arrives.
    mid = slice(depth // 2 - 16, depth // 2 + 16) if speed else slice(None)
    initial = totals()
    t_err = p_err = drift = 0.0
    for i in range(steps):
        mesh.set_cycle(i + 1)
        assert dt <= float(mesh.max_time_step(state))
        for stage in range(3):
            mesh.forward(state, dt, stage)
        assert not mesh.check_redo(state)
        u = state[0]["hydro_u"]
        assert torch.isfinite(u[sl]).all() and u[sl][[0, 5, 6]].min() > 0
        prim = eos.compute("U->W", (u,))
        t = eos.compute("W->T", (prim,))[sl[1:]]
        p = prim[sl][4]
        assert torch.isfinite(t).all() and torch.isfinite(p).all()
        dp = 10.0 * math.cos(2.0 * math.pi * (i + 1) / steps) * shape if wave else 0.0
        exact = 348.0 * (1.0 + (gamma - 1.0) / gamma * dp / 1.0e5) if wave else target
        t_err = max(t_err, float((t - exact)[..., mid].abs().max()))
        p_err = max(p_err, float((p - 1.0e5 - dp)[..., mid].abs().max()))
        drift = max(drift, float((totals() / initial - 1.0).abs().max()))
    print(speed, upper, offset, wave, steps, depth, vapor, t_err, p_err, drift)
    assert drift < 1.0e-12
    return t_err, p_err


def test_vic_contact_energy():
    torch.set_num_threads(1)
    t, p = measure(speed=40.0)
    assert t < 0.1 and p < 3.0
    for other in (measure(speed=40.0, offset=550.0), measure(speed=40.0, depth=768)):
        assert abs(t - other[0]) < 1.0e-5 and abs(p - other[1]) < 0.01
    tr, pr = measure(speed=-40.0)
    assert tr < 1.5 and pr < 5.0
    tn, pn = measure(upper=300.0, depth=48, steps=64, dt=110.0)
    assert tn < 0.01 and pn < 0.05
    amp = [
        measure(depth=48, wave=True, steps=n, vapor=(0.35, 0.35)) for n in (160, 320)
    ]
    assert amp[1][1] < 0.6 * amp[0][1] and amp[0][1] < 1.6


if __name__ == "__main__":
    test_vic_contact_energy()
