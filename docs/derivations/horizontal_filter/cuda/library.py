"""Independent two-output conv2d comparison on one dry-sized scalar tile.

The input halo already exists. Measure both packed tensors and the padded
vertical-fast mesh layout, including repacking and output writes for the latter.
"""

import random
import sys

import torch
import torch.nn.functional as F

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.benchmark = True


def run(n, dtype):
    z = 26
    torch.manual_seed(321)
    raw = torch.randn((n + 6, n + 6, z + 6), dtype=dtype, device="cuda")
    # Enforce horizontal periodicity before timing.
    grid = (torch.arange(n + 6, device="cuda") - 3) % n + 3
    raw.copy_(raw[grid][:, grid])
    a = raw[..., 3:-3].permute(2, 0, 1).unsqueeze(1)
    packed = a.contiguous()
    out = raw.new_empty((2, n + 6, n + 6, z + 6))
    view = out[:, 3:-3, 3:-3, 3:-3].permute(3, 0, 1, 2)
    h = torch.tensor(
        [[754, 94, -148, 0], [102, 51, 0, 0], [9, -28, -14, 0], [-160, -102, -44, 0]],
        dtype=dtype,
        device="cuda",
    )
    taps = (torch.arange(7, device="cuda") - 3).abs()
    kx = h[taps][:, taps]
    kernels = torch.stack([kx, kx.T])[:, None].contiguous() / (4096 * 0.9 * 9 / 64)

    def check(r, x, y):
        def sample(i=0, j=0):
            return torch.roll(r, shifts=(i, j), dims=(x, y))

        def tri(j=0):
            return 2 * sample(0, j) + sample(-1, j) + sample(1, j)

        def five(j=0):
            return (
                3 * sample(0, j)
                + 2 * (sample(-1, j) + sample(1, j))
                + sample(-2, j)
                + sample(2, j)
            )

        xy21 = (
            tri() + 0.5 * (tri(1) + tri(-1)) + r + 0.5 * (sample(0, 2) + sample(0, -2))
        )
        xy32 = five() + 0.5 * (five(2) + five(-2)) + tri() + 0.5 * (tri(3) + tri(-3))
        xy33 = five() + 0.5 * (five(3) + five(-3))
        return (
            79 * r + 79 * tri() + 25.5 * xy21 - 8 * five() - 7 * xy32 - 22 * xy33
        ) / (1024 * 0.9 * 9 / 64)

    ref = torch.stack(
        [check(packed[:, 0, 3:-3, 3:-3], 2, 1), check(packed[:, 0, 3:-3, 3:-3], 1, 2)],
        dim=1,
    )

    def call(mesh):
        if mesh:
            view.copy_(F.conv2d(a.contiguous(), kernels))
            return view
        return F.conv2d(packed, kernels)

    graphs = []
    for mesh in [False, True]:
        for _ in range(5):
            call(mesh)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            y = call(mesh)
        graph.replay()
        rel = ((y - ref).norm() / ref.norm()).item()
        assert rel < (3.0e-6 if dtype == torch.float32 else 2.0e-14), rel
        graphs.append((mesh, graph, y, rel))
    rng = random.Random(9)
    for j in range(-5, 23):
        rng.shuffle(graphs)
        for mesh, graph, y, rel in graphs:
            first, last = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            graph.replay()
            reps = 12 if n == 96 else 3
            first.record()
            for _ in range(reps):
                graph.replay()
            last.record()
            last.synchronize()
            if j >= 0:
                print(
                    n,
                    torch.finfo(dtype).bits,
                    "mesh" if mesh else "packed",
                    j,
                    first.elapsed_time(last) * 1000 / reps,
                    rel,
                    sep=",",
                )
    sys.stdout.flush()


if __name__ == "__main__":
    print(
        torch.cuda.get_device_name(0),
        torch.__version__,
        torch.version.cuda,
        torch.backends.cudnn.version(),
        file=sys.stderr,
    )
    print("n,bits,layout,trial,us,relative_l2")
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for n in [96, 192]:
            for dtype in [torch.float32, torch.float64]:
                run(n, dtype)
