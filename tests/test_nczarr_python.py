#!/usr/bin/env python3
"""Lane 2 (nczarr output): per-block Zarr v2 stores, read without netCDF-C.

Each case runs an example with `type: nczarr` and `type: netcdf, combine:
false` side by side at float32, so every block writes one store and one
NetCDF file per step. zarr-python (>= 3) and xarray (engine zarr) open every
store, and every variable, coordinate and the time must equal the block's
NetCDF file bit for bit; the stores are Zarr v2, carry `_ARRAY_DIMENSIONS`
and the units/long_name of the NetCDF variables, and chunk each field as
(1, nx1, <= 256, <= 256) (CANOE-115). Nothing is combined (CANOE-118).

  slab     straka, two processes with two blocks each (x2 split in four)
  wide     straka, one block 600 cells wide in x2 (chunks capped at 256)
  sphere   shallow_splash_mesh6, one process with the six panels

A stale store left at the first step's path (a crashed run) is replaced as a
whole, so a reader sees only the new variables.

The runs use the device in DEVICE (cpu when unset) and the process-group
backend of that device: gloo on cpu, ucx on cuda (gloo carries cpu tensors
only). On cuda without ucx (the build's USE_UCX and commux's CUDA library) the
two-process slab case is skipped by name and the test exits 125.

    python tests/test_nczarr_python.py --build-dir <build> --build-type release

Skips (exit 125) without NCZarr in the build, the example binaries, torchrun,
or zarr / xarray / netCDF4.
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

SKIP = 125
ROOT = Path(__file__).resolve().parents[1]


def skip(why):
    print("SKIP:", why, flush=True)
    sys.exit(SKIP)


def commux_has_cuda_support():
    # as tests/run_exchange_backend.py: commux's CUDA library, linked to c10_cuda
    try:
        import commux
    except Exception:
        return False
    lib = Path(commux.__file__).resolve().parent / "lib" / "libcommux_cuda.so"
    if not lib.exists():
        return False
    out = subprocess.run(["readelf", "-d", str(lib)], text=True, check=False,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return out.returncode == 0 and "libc10_cuda" in out.stdout


def run_case(name, exe, torchrun, deck, edit, nproc, work, bad, device, backend):
    import netCDF4
    import xarray as xr
    import yaml
    import zarr

    cfg = yaml.safe_load((ROOT / "examples" / deck).read_text())
    edit(cfg)
    cfg["distribute"]["backend"] = backend
    cfg["integration"].update({"nlim": 2, "tlim": 1.0e30, "ncycle_out": 1})
    cfg["output_dir"] = "."
    cfg["outputs"] = [
        {"type": "nczarr", "dt": 1.0e-3, "variables": ["prim"]},
        {"type": "netcdf", "dt": 1.0e-3, "variables": ["prim"], "combine": False},
    ]
    case = work / name
    case.mkdir()
    (case / "case.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    # a stale store at the first step's path, as a crashed run would leave it
    stale = case / "case.block0.out0.00000.zarr" / "stale"
    stale.mkdir(parents=True)
    (stale / ".zarray").write_text("{}")
    cmd = [torchrun, "--standalone", "--no-python", f"--nproc-per-node={nproc}",
           str(exe), "case.yaml"]
    print(f"+ [{name}: DEVICE={device} BACKEND={backend}]", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=case, check=True,
                   env=dict(os.environ, DEVICE=device, BACKEND=backend))

    stores = sorted(glob.glob(str(case / "case.block*.out0.*.zarr")))
    ncs = sorted(glob.glob(str(case / "case.block*.out1.*.nc")))
    if not stores or len(stores) != len(ncs):
        bad.append(f"{name}: {len(stores)} stores for {len(ncs)} netcdf files")
        return
    if glob.glob(str(case / "case.out0.*")):
        bad.append(f"{name}: a combined nczarr output exists")
    if (case / "case.block0.out0.00000.zarr" / "stale").exists():
        bad.append(f"{name}: the stale store was not replaced")
    nvalues = nvars = 0
    for store in stores:
        m = re.search(r"\.block(\d+)\.out0\.(\d+)\.zarr$", store)
        nc_path = case / f"case.block{m.group(1)}.out1.{m.group(2)}.nc"
        group = zarr.open_group(store, mode="r")
        ds = xr.open_dataset(store, engine="zarr", consolidated=False,
                             mask_and_scale=False, decode_times=False)
        with netCDF4.Dataset(nc_path) as nc:
            nc.set_auto_mask(False)
            for vname, var in nc.variables.items():
                ref = np.asarray(var[:])
                arr = group[vname]
                if arr.metadata.zarr_format != 2:
                    bad.append(f"{store}: {vname} is not Zarr v2")
                dims = list(arr.attrs.get("_ARRAY_DIMENSIONS", []))
                if dims != list(var.dimensions):
                    bad.append(f"{store}: {vname} dims {dims} != {list(var.dimensions)}")
                for key in ("units", "long_name"):
                    if key in var.ncattrs() and arr.attrs.get(key) != var.getncattr(key):
                        bad.append(f"{store}: {vname}.{key} {arr.attrs.get(key)!r}")
                for got, who in ((np.asarray(arr[...]), "zarr"),
                                 (ds[vname].values, "xarray")):
                    if got.dtype != ref.dtype or got.shape != ref.shape or \
                            not np.array_equal(got.view(np.uint8), ref.view(np.uint8)):
                        bad.append(f"{store}: {vname} ({who}) {got.dtype}{got.shape} "
                                   f"differs from {nc_path.name} {ref.dtype}{ref.shape}")
                if var.ndim == 4:  # a field: (time, x1, x3, x2)
                    want = (1, ref.shape[1], min(ref.shape[2], 256), min(ref.shape[3], 256))
                    if tuple(arr.chunks) != want:
                        bad.append(f"{store}: {vname} chunks {arr.chunks} != {want}")
                nvalues += ref.size
                nvars += 1
        ds.close()
    print(f"{name}: {len(stores)} block stores ({nproc} processes), {nvars} variables, "
          f"{nvalues} values bitwise equal to the per-block netcdf at float32", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--build-type", default="release")
    args = ap.parse_args()
    build = Path(args.build_dir).resolve()
    cfg_h = build / "configure.h"
    if not cfg_h.exists() or "#define NCZARROUTPUT" not in cfg_h.read_text():
        skip("the build has no NCZarr output (NCZARR=OFF)")
    torchrun = shutil.which("torchrun")
    if torchrun is None:
        skip("torchrun not found in PATH")
    try:
        import netCDF4  # noqa: F401
        import xarray  # noqa: F401
        import yaml  # noqa: F401
        import zarr
    except ImportError as exc:
        skip(f"python module missing: {exc}")
    if int(zarr.__version__.split(".")[0]) < 3:
        skip(f"zarr {zarr.__version__}: the reader needs zarr >= 3")
    exes = {p: build / "bin" / f"{p}.{args.build_type}" for p in ("straka", "shallow_splash")}
    for exe in exes.values():
        if not exe.exists():
            skip(f"missing executable {exe} (BUILD_EXAMPLES=ON needed)")

    def slab(cfg):
        cfg["distribute"].update({"layout": "slab", "nb2": 4, "nb3": 1,
                                  "blocks_per_process": 2})

    def wide(cfg):
        cfg["geometry"]["cells"].update({"nx1": 16, "nx2": 600})
        cfg["distribute"].update({"layout": "slab", "nb2": 1, "nb3": 1,
                                  "blocks_per_process": 1})

    def sphere(cfg):
        cfg["distribute"].update({"blocks_per_process": 6})

    device = os.environ.get("DEVICE", "cpu")
    backend = "ucx" if device == "cuda" else "gloo"
    skipped = []
    if device == "cuda" and ("#define USE_UCX" not in cfg_h.read_text()
                             or not commux_has_cuda_support()):
        # the single-process cases exchange nothing between processes
        skipped.append("slab: two processes on cuda need ucx (the build's USE_UCX "
                       "and commux with CUDA support); gloo carries cpu tensors only")
        backend = "gloo"

    work = Path(tempfile.mkdtemp(prefix="nczarr_", dir=os.environ.get("TMPDIR", "/tmp")))
    bad = []
    if not skipped:
        run_case("slab", exes["straka"], torchrun, "straka.yaml", slab, 2, work, bad,
                 device, backend)
    run_case("wide", exes["straka"], torchrun, "straka.yaml", wide, 1, work, bad,
             device, backend)
    run_case("sphere", exes["shallow_splash"], torchrun, "shallow_splash_mesh6.yaml",
             sphere, 1, work, bad, device, backend)
    for b in bad[:40]:
        print("FAIL", b, flush=True)
    if bad:
        print(f"{len(bad)} failures; work dir kept: {work}", flush=True)
        sys.exit(1)
    shutil.rmtree(work, ignore_errors=True)
    if skipped:
        for why in skipped:
            print("SKIP", why, flush=True)
        sys.exit(SKIP)
    print("nczarr per-block stores OK", flush=True)


if __name__ == "__main__":
    main()
