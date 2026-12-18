#!/usr/bin/env python3
"""Lane 5 (adios2 output): one stream per process on an uneven decomposition.

The straka example runs two steps on two processes (gloo) with four blocks at
three per process, so process 0 owns three blocks and the tail process one,
writing the same fields through `type: adios2` (BP5) and `type: netcdf` side
by side. Every process must write its own stream, `straka.out0.r<process>.bp`,
with its blocks at their global offsets and the same number of committed steps
on both (the tail process's step completes on its real local block count), and
examples/adios2_reader.py must assemble `rho` from the two streams equal,
bitwise, to the combined NetCDF file of the same step.

    python tests/test_adios2_uneven_python.py --build-dir <build> --build-type release

Skips (exit 125) without ADIOS2 or NetCDF in the build, the example binary,
torchrun, or the adios2 / netCDF4 Python bindings.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

SKIP = 125
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[0]


def skip(why):
    print("SKIP:", why, flush=True)
    sys.exit(SKIP)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--build-type", default="release")
    args = ap.parse_args()
    build = Path(args.build_dir).resolve()
    cfg_h = build / "configure.h"
    text = cfg_h.read_text() if cfg_h.exists() else ""
    if "#define ADIOS2OUTPUT" not in text:
        skip("the build has no ADIOS2 output (ADIOS2=OFF)")
    if "#define NETCDFOUTPUT" not in text:
        skip("the build has no NetCDF output (NETCDF=OFF)")
    exe = build / "bin" / f"straka.{args.build_type}"
    if not exe.exists():
        skip(f"missing executable {exe} (BUILD_EXAMPLES=ON needed)")
    torchrun = shutil.which("torchrun")
    if torchrun is None:
        skip("torchrun not found in PATH")
    try:
        import adios2  # noqa: F401
        import netCDF4
        import yaml
    except ImportError as exc:
        skip(f"python module missing: {exc}")
    sys.path.insert(0, str(ROOT / "examples"))
    import adios2_reader  # noqa: E402

    work = Path(tempfile.mkdtemp(prefix="adios2_uneven_", dir=os.environ.get("TMPDIR", "/tmp")))
    cfg = yaml.safe_load((ROOT / "examples" / "straka.yaml").read_text())
    cfg["distribute"].update({"layout": "slab", "nb2": 4, "nb3": 1,
                              "blocks_per_process": 3, "backend": "gloo"})
    cfg["integration"].update({"nlim": 2, "tlim": 1.0e30, "ncycle_out": 1})
    cfg["outputs"] = [{"type": "adios2", "dt": 1.0e-3, "variables": ["prim"]},
                      {"type": "netcdf", "dt": 1.0e-3, "variables": ["prim"]}]
    deck = work / "straka.yaml"
    deck.write_text(yaml.safe_dump(cfg))
    cmd = [torchrun, "--standalone", "--no-python", "--nproc-per-node=2", str(exe), str(deck)]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=work, check=True)

    bad = []
    bps = sorted(glob.glob(str(work / "straka.out0*.bp")))
    names = [Path(b).name for b in bps]
    if names != ["straka.out0.r0.bp", "straka.out0.r1.bp"]:
        bad.append(f"expected one stream per process, found {names}")
    steps = {}
    if not bad:
        want_blocks = {0: 3, 1: 1}
        for bp in bps:
            proc = int(Path(bp).name.split(".r")[1].split(".")[0])
            idx = json.load(open(bp[:-3] + ".index.json"))
            if idx["process"] != proc or len(idx["blocks"]) != want_blocks[proc]:
                bad.append(f"r{proc}: index process {idx['process']}, blocks {len(idx['blocks'])} != {want_blocks[proc]}")
            with adios2.FileReader(bp) as f:
                steps[proc] = int(f.available_variables()["time"]["AvailableStepsCount"])
                info = f.all_blocks_info("rho")[steps[proc] - 1]
                if len(info) != want_blocks[proc]:
                    bad.append(f"r{proc}: {len(info)} rho blocks in the last step != {want_blocks[proc]}")
                if list(f.inquire_variable("rho").shape()) != [64, 1, 256]:
                    bad.append(f"r{proc}: rho shape {list(f.inquire_variable('rho').shape())}")
            print(f"r{proc}: {steps[proc]} steps, {want_blocks[proc]} block(s)", flush=True)
        if len(set(steps.values())) != 1:
            bad.append(f"committed steps differ between the processes: {steps}")

    ncs = sorted(glob.glob(str(work / "straka.out1.?????.nc")))
    if not ncs:
        bad.append("no combined netcdf file straka.out1.NNNNN.nc")
    if not bad:
        run = adios2_reader.Run(str(work), "straka", "out0")
        if run.steps != steps[0] or len(run.blocks) != 4 or len(run.streams) != 2:
            bad.append(f"reader: steps {run.steps}, blocks {len(run.blocks)}, streams {len(run.streams)}")
        if len(ncs) != run.steps:
            bad.append(f"{len(ncs)} netcdf files for {run.steps} adios2 steps")
    if not bad:
        last = run.steps - 1
        rho = run.read("rho", last)      # [x1, x3, x2]; raises if a cell is written by no block
        t_bp = run.time(last)
        with netCDF4.Dataset(ncs[-1]) as nc:
            rho_nc = np.asarray(nc.variables["rho"][0])   # (time, x1, x3, x2)
            t_nc = float(np.asarray(nc.variables["time"][0]))
        if rho.shape != rho_nc.shape:
            bad.append(f"rho shapes adios2 {rho.shape} netcdf {rho_nc.shape}")
        elif not np.array_equal(rho, rho_nc.astype(rho.dtype)):
            d = np.abs(rho - rho_nc).max()
            bad.append(f"rho differs from the combined netcdf by {d:.3e}")
        if abs(t_bp - t_nc) > 1e-6 * max(1.0, abs(t_bp)):
            bad.append(f"step time adios2 {t_bp} netcdf {t_nc}")
        print(f"reader: rho {rho.shape} from two streams (3 + 1 blocks) equals the combined netcdf "
              f"at step {last} (t = {t_bp:g}) bitwise", flush=True)
    for b in bad:
        print("FAIL", b, flush=True)
    if not bad:
        shutil.rmtree(work, ignore_errors=True)
        print("adios2 uneven decomposition OK", flush=True)
    else:
        print("work dir kept:", work, flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
