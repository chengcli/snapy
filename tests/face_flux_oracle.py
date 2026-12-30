"""An offline reader of the face_flux files: numpy and netCDF4 only, no snapy.

A box is any set of owned cells, {rank: bool[x3, x2, x1]}. Its budget per row is

  R = sum_B vol (u_end - u_start) + sum_dB outward area xfer - sum_B vol eoscorr

with every shared block face taken once, from the block that owns it (owner2,
owner3), in that block's orientation. Sums are exact (math.fsum of the rounded
products), so R holds no summation error of its own.
"""
import glob
import math

import netCDF4
import numpy as np

SIDES = ("L", "R", "B", "T")


def read(pattern):
    """{rank: {variable: array, "@name": attribute}} of one interval's files"""
    blocks = {}
    for path in sorted(glob.glob(pattern)):
        with netCDF4.Dataset(path) as nc:
            nc.set_auto_mask(False)
            b = {n: v[...] for n, v in nc.variables.items()}
            b.update({"@" + n: nc.getncattr(n) for n in nc.ncattrs()})
            b["@amount"] = {n: v.block_amount_kg for n, v in nc.variables.items()
                            if n.startswith("eoscorr_")}
            b["@dims"] = {n: v.dimensions for n, v in nc.variables.items()}
            b["@units"] = {n: getattr(v, "units", "") for n, v in nc.variables.items()}
            blocks[int(b["@rank"])] = b
    assert blocks, pattern
    return blocks


def rows(block):
    return [n[len("u_end_"):] for n in block if n.startswith("u_end_")]


def plane(a, side):
    """the layer of a [x3, x2, x1] array at a side: [along the edge, x1]"""
    at = 0 if side % 2 == 0 else -1
    return a[:, at, :] if side < 2 else a[at, :, :]


def across(blocks, rank, side, take):
    """take(peer, peer_side) in this block's order along the edge; None: no peer"""
    b = blocks[rank]
    peer = int(b["peer_rank"][side])
    if peer < 0:
        return None
    t = take(blocks[peer], peer, int(b["peer_side"][side]))
    return t[::-1] if b["reversed"][side] else t


def empty_box(blocks):
    return {r: np.zeros(b["vol"].shape, bool) for r, b in blocks.items()}


def outward(blocks, box, rank, dim):
    """+1 / -1 / 0 per x<dim> face of a block: out of, into or not on the box"""
    m, ax = box[rank].astype(int), 3 - dim
    pad = [(0, 0)] * 3
    pad[ax] = (1, 1)
    p = np.pad(m, pad)
    if dim > 1:
        for upper in (0, 1):
            side = 2 * (dim - 2) + upper
            q = across(blocks, rank, side, lambda b, r, s: plane(box[r], s).astype(int))
            if q is not None:
                index = [slice(None)] * 3
                index[ax] = -1 if upper else 0
                p[tuple(index)] = q
    n = p.shape[ax]
    return p.take(range(0, n - 1), ax) - p.take(range(1, n), ax)


def canonical_faces(blocks, box, rank, dim):
    """outward(), zero where another block owns the face: each face of dB once"""
    s = outward(blocks, box, rank, dim)
    if dim == 1:
        return s
    shape = [1, 1, 1]
    shape[3 - dim] = -1
    return s * blocks[rank][f"owner{dim}"].reshape(shape)


def face_terms(blocks, box, row):
    """[outward * (area * xfer)] on the faces of dB, each once"""
    out = []
    for rank, b in blocks.items():
        for dim in (1, 2, 3):
            if f"xfer{dim}_{row}" in b:
                s = canonical_faces(blocks, box, rank, dim)
                on = s != 0
                out.append(s[on] * (b[f"area{dim}"][on] * b[f"xfer{dim}_{row}"][on]))
    return out


def fsum(arrays):
    return math.fsum(x for a in arrays for x in np.ravel(a).tolist())


def residual(blocks, box, row, correction=True):
    """R of the box, and the size of its terms"""
    change, corr = [], []
    for r, b in blocks.items():
        m, v = box[r], b["vol"]
        change += [v[m] * b[f"u_end_{row}"][m], -v[m] * b[f"u_start_{row}"][m]]
        corr.append(v[m] * b[f"eoscorr_{row}"][m])
    flux = face_terms(blocks, box, row)
    terms = change + flux + ([-c for c in corr] if correction else [])
    return fsum(terms), {"change": fsum(change), "outflow": fsum(flux),
                         "eoscorr": fsum(corr),
                         "gross": fsum([abs(f) for f in flux])}


def local_residual(blocks, box, row):
    """R with every block's own copies of its faces: no canonical substitution"""
    terms = []
    for r, b in blocks.items():
        m, v = box[r], b["vol"]
        terms += [v[m] * b[f"u_end_{row}"][m], -v[m] * b[f"u_start_{row}"][m],
                  -v[m] * b[f"eoscorr_{row}"][m]]
        for dim in (1, 2, 3):
            f, ax = b[f"area{dim}"] * b[f"xfer{dim}_{row}"], 3 - dim
            n = f.shape[ax]
            terms += [f.take(range(1, n), ax)[m], -f.take(range(0, n - 1), ax)[m]]
    return fsum(terms)


def seam_copies(blocks, prefix="xfer"):
    """[(kind, rank, side, row, faces that differ, faces, max |difference|, max
    |value|)] of every shared face, both copies as the two blocks stored them"""
    out = []
    for rank, b in blocks.items():
        for side in range(4):
            dim = 2 if side < 2 else 3
            if f"{prefix}{dim}_rho" not in b or b["peer_rank"][side] < 0:
                continue
            panel = b["peer_panel"][side] != b["@panel"]
            for row in rows(b):
                mine = plane(b[f"{prefix}{dim}_{row}"], side)
                theirs = across(
                    blocks, rank, side,
                    lambda p, _, s: plane(p[f"{prefix}{2 if s < 2 else 3}_{row}"], s))
                d = mine - b["sign"][side] * theirs
                out.append(("panel" if panel else "block", rank, SIDES[side], row,
                            int((d != 0).sum()), d.size, np.abs(d).max(),
                            np.abs(mine).max()))
    return out


def seam_box(blocks, panel, side, depth, along, x1):
    """cells within `depth` of a panel side, both sides of the seam: the panel's
    along-edge range `along` (panel-wide index) and the x1 range `x1`"""
    near, far = empty_box(blocks), empty_box(blocks)
    for r, b in blocks.items():
        if b["@panel"] != panel or b["peer_panel"][side] in (-1, panel):
            continue
        nk, nj, _ = b["vol"].shape
        n = nk if side < 2 else nj
        n0 = n * int(b["@x3_block"] if side < 2 else b["@x2_block"])
        lo, hi = max(along[0] - n0, 0), min(along[1] - n0, n)
        if lo >= hi:
            continue
        peer, ps = int(b["peer_rank"][side]), int(b["peer_side"][side])
        ends = (n - hi, n - lo) if b["reversed"][side] else (lo, hi)
        for box, rank, s, (a0, a1) in ((near, r, side, (lo, hi)), (far, peer, ps, ends)):
            deep = slice(0, depth) if s % 2 == 0 else slice(-depth, None)
            e = slice(a0, a1)
            box[rank][(e, deep) if s < 2 else (deep, e)][..., x1[0]:x1[1]] = True
    assert any(m.any() for m in near.values()) and any(m.any() for m in far.values())
    return near, far, {r: near[r] | far[r] for r in blocks}
