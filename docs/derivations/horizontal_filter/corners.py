"""Check symmetry of wide horizontal transfers using SNAPy's panel edge table.

Run with Python 3, e.g.
  python3 corners.py /path/to/snapy --n 3 6 12
Uses only the Python standard library. Each A_lm averages all distinct signed
permutations. The center weight is implicit in the pair differences. We test
the uniform-volume scalar transfer without donor clipping. This is a topology
test, not a full hydrodynamics run, and it does not establish wave stability.
"""

import argparse
import itertools
import json
import re
from collections import Counter
from pathlib import Path

# Individual tap weights with a common denominator of 2048.
# Plane = (49 I + 30 A10 + 17 A11 + 29 A20 + 18 A21 - 15 A33) / 128.
# Wide  = (108 I + 80 A10 + 81 A20 + 17 A22 - 30 A33) / 256.
STENCILS = {
    "plane24": {(1, 0): 120, (1, 1): 68, (2, 0): 116, (2, 1): 36, (3, 3): -60},
    "wide16": {(1, 0): 160, (2, 0): 162, (2, 2): 34, (3, 3): -60},
    "wind32": {
        (1, 0): 158,
        (2, 0): 158,
        (2, 1): 51,
        (3, 0): -16,
        (3, 2): -14,
        (3, 3): -44,
    },
}


def edge_table(repo):
    path = repo / "src/layout/cubed_sphere_layout.cpp"
    body = re.search(
        r"CS_FACE_EDGES\s*\[6\]\[4\]\s*=\s*\{(.*?)\};", path.read_text(), re.DOTALL
    )
    if not body:
        raise ValueError(f"CS_FACE_EDGES definition missing in {path}")
    rows = re.findall(r"\{\s*(\d),\s*SIDE_([LRBT]),\s*([01])\s*\}", body[1])
    if len(rows) != 24:
        raise ValueError(f"Expected 24 edges in {path}, got {len(rows)}")
    edges = {
        (i // 4, i % 4): (int(f), "LRBT".index(s), int(r))
        for i, (f, s, r) in enumerate(rows)
    }
    for (f, s), (peer, side, rev) in edges.items():
        assert edges[peer, side] == (f, s, rev)
    return edges


def endpoint(edges, n, start, dx, dy, first):
    """Follow one axis, then transport the remaining offset across any seam."""
    f, x, y = start
    xy = [x, y]
    step = [dx, dy]
    axis = first
    for _ in range(2):
        tangent = 1 - axis
        xy[axis] += step[axis]
        coord = xy[axis]
        if 0 <= coord < n:
            axis = tangent
            continue
        side = 2 * axis + int(coord >= n)
        f, peer_side, reverse = edges[f, side]
        # Depth zero is the first cell on the receiving panel.
        depth = -1 - coord if coord < 0 else coord - n
        pos, rest = xy[tangent], step[tangent]
        if reverse:
            pos, rest = n - 1 - pos, -rest
        normal = peer_side // 2
        axis = 1 - normal
        xy[normal] = n - 1 - depth if peer_side % 2 else depth
        xy[axis], step[axis] = pos, rest
        step[normal] = 0
    return (f, *xy)


def check(edges, n, weights, split):
    offsets = []
    for dx, dy in itertools.product(range(-3, 4), repeat=2):
        orbit = tuple(sorted((abs(dx), abs(dy)), reverse=True))
        if orbit in weights:
            offsets.append((dx, dy, orbit, weights[orbit]))
    count = ambiguous = depth = 0
    pairs = Counter()
    columns = Counter()
    # Each endpoint gets coefficient w for x-first and w for y-first, in
    # units of 1/4096, or 2w for x-first alone. Integer sums are exact.
    faces = {(f, peer): side for (f, _), (peer, side, _) in edges.items()}
    for src in itertools.product(range(6), range(n), range(n)):
        for dx, dy, orbit, w in offsets:
            a = endpoint(edges, n, src, dx, dy, 0)
            b = endpoint(edges, n, src, dx, dy, 1)
            count += 1
            ambiguous += int(a != b)
            targets = ((a, w), (b, w)) if split and a != b else ((a, 2 * w),)
            for dst, weight in targets:
                f, x, y = dst
                assert 0 <= x < n and 0 <= y < n
                if src[0] != f:
                    side = faces[src[0], f]
                    depth = max(depth, (x + 1, n - x, y + 1, n - y)[side])
                pairs[src, dst, orbit] += weight
                columns[src] -= weight
                columns[dst] += weight
    # Count occupied directed entries whose reverse has a different weight,
    # including a missing reverse. Check each orbit separately.
    asymmetric = sum(pairs[dst, src, o] != v for (src, dst, o), v in pairs.items())
    assert depth <= 3
    if split:
        assert asymmetric == 0 and not any(columns.values())
    return {
        "n": n,
        "paths": "symmetric" if split else "x-first",
        "taps": len(offsets),
        "directed_offsets": count,
        "order_dependent_offsets": ambiguous,
        "asymmetric_directed_entries_by_orbit": asymmetric,
        "nonzero_column_sums": sum(v != 0 for v in columns.values()),
        "max_abs_column_sum": max(map(abs, columns.values())) / 4096,
        "max_peer_strip_depth": depth,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, nargs="?", default=Path.cwd())
    parser.add_argument("--n", nargs="+", type=int, default=[3, 6, 12])
    args = parser.parse_args()
    edges = edge_table(args.repo)
    for N in args.n:
        if N < 3:
            parser.error("panel size must be at least 3")
        for name, weights in STENCILS.items():
            for symmetric in (False, True):
                print(
                    json.dumps(
                        dict(stencil=name, **check(edges, N, weights, symmetric))
                    )
                )
