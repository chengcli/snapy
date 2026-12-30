# Horizontal acoustic filtering by convolution

The [wide horizontal stencil](../README.md) runs faster in both precisions on the tested uniform Cartesian grid. It produces the same two directional fields in exact arithmetic as the wide (3,3) candidate. A variant needs only one round of input data when diagonal neighbors are directly accessible. The experiment uses the [#480 reference operator](https://github.com/chengcli/snapy/blob/68685e3e9edd50d3a47d7afbe39ffdf3305cc4fc/src/hydro/acoustic_filter.h) with a directional overload of the same donor routine. No changes were made to production SNAPy.

## Why a wide gather could be slower

The previous time for smoothing counted only the three kernels. Halo fills and copies appeared in separate rows. In the new 96² × 26 dry run, the three FP64 kernels took 135.7 µs. Copies took 65.2 µs and halo fills took 19.7 µs. The unoptimized wide gather alone took 238.3 µs, plus 15.1 µs for halos. Local copies use device memory. None of these times include network transfers.

A single stock smoothing sweep reads the center and its four horizontal neighbors for the scalar stencil. The previous wide CUDA implementation formed both directional fields by expanding overlapping expressions separately. Its compiled kernel uses 62 scalar load instructions and 108 floating-point arithmetic instructions per cell. Reusing sums across both directions and four consecutive horizontal output rows brought this down to 66 loads and 156 arithmetic instructions per four cells. That is 16.5 loads and 39 arithmetic instructions per cell. These are static instruction counts, with each FMA counted once. Caches determine actual memory transactions.

## Two different convolution targets

To retain the stock scheme on a uniform horizontal grid, let Q be the five-point operator with center weight 1 − 4μ and four neighbor weights μ = 9/64. The three recurrences g₀ = r and gⱼ₊₁ = r + Qgⱼ collapse to

    g₃ = (I + Q + Q² + Q³) r,      r = δp/c².

Here powers of Q are repeated convolutions. This one 25-point convolution occupies a diamond of radius three. It is called fold. The last face transfer needs the first ghost layer of g₃. Computing that layer from r alone would reach four cells.

To retain the wide candidate, define κ = 0.9μ. The directional inputs to the four conservative face transfers are

    U = (K ⋆ r) / (4096κ),     V = (Kᵀ ⋆ r) / (4096κ).

The kernel is even in each index. Its entries by absolute horizontal offset are

| abs(y) / abs(x) | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| 0 | 754 | 94 | −148 | 0 |
| 1 | 102 | 51 | 0 | 0 |
| 2 | 9 | −28 | −14 | 0 |
| 3 | −160 | −102 | −44 | 0 |

The two kernels have 45 distinct input positions in their union. They act independently at each vertical level. Each CUDA thread forms symmetric sums in x and reuses them for four outputs along y. The limiter, donor choice, momentum, energy and tracer updates stay in the face kernel. Applying a single linear pressure convolution to all conserved variables would change those updates. The wide candidate has a different pressure response from stock. This optimization leaves its earlier oblique-mode stability limitations in place.

## CUDA results

The isolated benchmark uses the strength corresponding to CFL 1.7. Production SNAPy caps the configured CFL at 1.5. Times are medians in µs on a Quadro RTX 4000 with CUDA 12.9 and a dry 96 × 96 × 26 tile. A separate PyTorch 2.10.0 run used CUDA 12.8 and cuDNN 9.10.2 with FP32 and FP64. The library test starts with a valid halo. Packed timing gives conv2d the expected contiguous layout. Mesh timing also packs the vertical-fast input and writes both results back to the padded mesh. The library test covers only the directional fields.

| Method | Scalar FP32 | Scalar FP64 | Whole filter FP32 | Whole filter FP64 |
|---|---:|---:|---:|---:|
| Three stock sweeps | 81.7 | 135.7 | 311.0 | 618.7 |
| Folded stock convolution | 19.9 | 59.6 | 218.6 | 551.3 |
| Previous wide gather | 37.5 | 238.3 | 239.8 | 733.1 |
| PyTorch conv2d, packed | 127.5 | 209.9 | — | — |
| PyTorch conv2d, mesh | 173.7 | 256.1 | — | — |
| Wide CUDA convolution, four rows | 16.4 | 90.8 | 219.5 | 585.4 |
| Same with local ghost reconstruction | 15.8 | 90.8 | 219.5 | 588.5 |

Whole times include zeroing, projection, local periodic halo fills, any copies and ghost reconstruction, and conservative face transfers. They exclude the vertical implicit solves, the rest of the RK stage and network time. Whole times use separate graphs without internal event markers. Component medians include marker overhead and should not be summed to reconstruct whole times. The FP64 face kernel still takes about 336 µs for the wide method versus 270 µs for stock. Removing loop unrolling made little difference. The cause of this remaining gap has not been isolated.

| Grid and payload | FP32 stock → roll4 | FP64 stock → roll4 |
|---|---:|---:|
| 48² × 26 dry | 90.7 → 66.1 | 192.8 → 170.5 |
| 96² × 26 dry | 311.0 → 219.5 | 618.7 → 585.4 |
| 192² × 26 dry | 1224.0 → 813.4 | 2252.3 → 2152.4 |
| 96² × 26 synthetic moist | 421.9 → 336.1 | 1075.4 → 1038.2 |

The moist case adds two species and one passive tracer. No reaction or equilibrium solve is timed. The custom CUDA runs use 23 shuffled measured batches after six warmups, with 12 graph replays per whole measurement, or three at 192². The library runs use 23 shuffled batches after five warmups. The dry FP64 speedup of roll4 over stock was 1.05× in the preliminary 96² trial and 1.06× on the repeat.

## Communication and verification

The current local or captured schedule fills a donor halo and then three scalar halos. SNAPy's eager distributed 3D path already groups them into two communication rounds, reproducing some work in neighboring cells. See src/hydro/acoustic_filter.cpp around smooth_pair and docs/user_guide/acoustic_filter.rst under “Two filter exchanges per stage”.

For a dry n × n tile at a single level the local benchmark writes the following numbers of ghost values. The counts do not include full-array copies. They describe the benchmark buffers. Actual network traffic depends on the packing and decomposition.

| Schedule | Ghost values filled from neighbors | At n = 96 |
|---|---:|---:|
| Stock | 4n(8+1+1+1) | 4,224 |
| Previous wide or roll4 | 4n(7+3+2)+36 | 4,644 |
| Wide with reconstructed normal potentials | 4n(7+3)+36 | 3,876 |

The 36 values are four 3 × 3 corners of r. Local ghost reconstruction uses the fact that U only reaches two cells in x and V only reaches two cells in y. U at the first x ghost therefore needs at most three input layers in x. The y face uses V in the same way. The first halo contains r to depth three including corners and other donor rows to depth one without corners. There is no second dependence on remote potentials. In a distributed implementation all input data could arrive in one round if direct diagonal routes are available. The CUDA graph here uses two independent local input fills. A face-only network topology may require forwarding corner data.

The exact impulse check in verify.py covers all 49 offsets for both outputs. Across the GPU cases, roll4 and the previous wide formulation differ by at most 5.0 × 10⁻⁷ in FP32 and 9.2 × 10⁻¹⁶ in FP64 in relative L2 norm per correction field. Summation order differs. In tiles.cuh a separate GPU test splits each periodic mesh into four rectangular subdomains. Each receives only its input packet from the global projected fields. Other input slots are poisoned with NaNs. The comparison against one unsplit roll4 evaluation with exchanged potentials was bitwise identical for 19,408,896 correction values, including mass, all fluid fields and available tracers. This is a one-GPU decomposition check. Inter-host speed, nonperiodic walls, variable volumes and cubed-sphere vertices remain untested. The production smoothing weights depend on the volume ratio. A fixed convolution cannot generally reproduce them on varying-volume panels.

## Reproduction

Run the exact impulse check from this directory with Python 3. The summaries in [summary.csv](summary.csv), [checks.csv](checks.csv) and [tiles.csv](tiles.csv) record the GPU run.

    python3 verify.py

To regenerate the summaries, select a CUDA device and a matching CUDA toolkit and PyTorch installation. The preparation script reads the acoustic filter header from this checkout and generates a local header for the CUDA harness.

    python3 prepare.py
    nvcc -std=c++17 --expt-relaxed-constexpr -O3 -arch=sm_75 convolution.cu -o bench
    ./bench > trace.csv 2> resources.txt
    cuobjdump --dump-sass bench > asm.txt
    python3 instructions.py
    python3 library.py > library.csv 2> torch.txt
    python3 summarize.py

The square test sizes are multiples of eight so each half tile can be processed in four-row groups. In the CSV files, wind32 is the previous wide expression, sparse uses one output row per thread, and roll2 and roll4 reuse work across two and four rows. The loop suffix disables automatic loop unrolling for face transfers. The ghost suffix reconstructs normal ghost values from the input halo. Checks compare fold variants to stock and wide variants to wind32. The final checks column is applicable only to the ghost variants.
