# Stability of the two-output horizontal convolution

The convolution and the previous wide gather have the same linear stability limit. Their calculated scalar multipliers agree to 8.9 × 10⁻¹⁶ over 28,561 angle pairs. The folded convolution similarly preserves the three-sweep response on a uniform grid. The wide and three-sweep filters are distinct numerical schemes.

![Sampled limits by grid, flux and Mach number](limits.png)

## Scope

This is a dry linear Fourier calculation using the second vertical implicit solve in the [SNAPy #480](https://github.com/chengcli/snapy/pull/480) model. The earlier CUDA timings evaluated an isolated kernel. Here the periodic model specifies a grid aspect and a vertical spectrum separately. No integration of a nonlinear SNAPy deck was used. Assume equal Cartesian horizontal spacing, optimal linear fifth-order traces, constant sound speed, γ = 1.4 and a uniform horizontal wind at 45°. Mach number M denotes total speed divided by sound speed. Gravity, shear, clipping, nonlinear reconstruction, sources, phase changes and panel geometry are absent. No precision-dependent stability margin is inferred.

With A = Δh/Δz and t = cΔt/Δh, the configured CFL is C = t(1 + M/√2). **The production [CFL limit](../../user_guide/acoustic_filter.rst#limit-on-the-configured-cfl) is 1.5.** The 1.8 in the strength ramp is the full-strength reference. Values above 1.5 are diagnostics in this standalone model. The search varies the strength and horizontal stress cap with C as in src/hydro/acoustic_filter.cpp and src/riemann/riemann.cpp. Only the pressure filter is horizontal. The wave may vary in all three directions.

For stage coefficient b in (1, 1/4, 2/3), let V_b = (I + btJ_z)⁻¹ denote the column solve, L the dimensionless explicit flux derivative, P the pressure projection and T the full-strength horizontal pressure multiplier. The stage increment and step matrix are

    X_b = −t V_b L
    a(C) = max(0, 1 − (0.7/C)²) / (1 − (0.7/1.8)²)
    U_b = X_b + V_b a(C) (T − 1) P X_b
    R₀ = I
    Rⱼ = (1 − bⱼ) I + bⱼ (I + U_bⱼ) Rⱼ₋₁.

The growth factor is the spectral radius of R₃. Growth above one occurs per full time step. The full coupled matrix, including vertical dependence, is in coupled.py.

## What fits the benchmark grid

For a 96 × 96 × 26 periodic box with A = 50, the first nonzero vertical angle is 2π/26 ≈ 0.242 rad per level. The following estimates include all discrete modes on that grid. A value of 1.800 without a detected crossing means the scan reached the scan endpoint. Roundoff in the last quoted digit is possible.

| M | HLLC three sweeps | HLLC wide | LMARS three sweeps | LMARS wide |
|---|---:|---:|---:|---:|
| 0 to 0.4, sampled | 1.800 | 1.800 | 1.800 | 1.800 |
| 0.5 | 1.794 | 1.800 | 1.795 | 1.800 |
| 0.6 | 1.726 | 1.800 | 1.729 | 1.765 |
| 0.7 | 1.657 | 1.787 | 1.664 | 1.690 |
| 0.8 | 1.586 | 1.739 | 1.598 | 1.625 |

The discrete search uses horizontal angles in multiples of 2π/96 and vertical angles in multiples of 2π/26. Horizontal permutation, simultaneous sign reversal and vertical reflection reduce the grid to 33,614 angle triples including redundant endpoints. The script scans C = 1.4 to 1.8 in steps of 0.1, narrows the first detected crossing by bisection, then checks both ends against the entire grid. At rest HLLC and LMARS coincide in this model.

## Why another grid can fail earlier

A separate scan allows continuous vertical angles and restricts the horizontal spectrum to max(|θx|, |θy|) ≥ π/4. This selects wavelengths of at most eight cells in at least one horizontal direction. It separates rapid grid-scale growth from the weak long-wave effect discussed below. The search starts on a grid in θx, θy and Aθz, refines multiple candidate maxima and verifies the brackets on a denser grid. These are sampled crossings, not bounds over every angle.

| M | A | HLLC wide | LMARS wide |
|---|---:|---:|---:|
| 0 | 50 | 1.800 | 1.800 |
| 0.3 | 5 | 1.784 | 1.786 |
| 0.5 | 50 | 1.715 | 1.670 |
| 0.6 | 50 | 1.676 | 1.611 |
| 0.8 | 50 | 1.613 | 1.516 |
| 0.8 | 5 | 1.587 | 1.520 |
| 0.8 | 1 | 1.487 | 1.489 |

At M = 0.8 and A = 50 the HLLC wide filter first loses short-wave stability near (2.519, 2.519, 0.0319) rad per cell. The vertical wavelength is about 197 levels, absent from the 26-level periodic example. At CFL 1.7 the peak sampled gains are about 1.148 for HLLC and 1.389 for LMARS. The broad scan therefore gives a different answer from the shallow finite box. At rest with A = 50, the original three sweeps cross near 1.720 while the wide response reaches 1.8.

## Strict long-wave stability

The original coarse moving-flow scan missed a weakly growing branch. A mode with zero pressure to leading order advects with the wind. Its leading vertical and along-wave horizontal velocities are proportional to (1, −q), where the horizontal phase magnitude is ε and θz = q ε / A. Write d for the component of the wind Mach number along the horizontal wave. The perpendicular horizontal velocity decouples through fourth order. Expanding the three coupled stage matrices gives the following gain for this advected mode.

    |λ| = 1 + B ε⁴ + O(ε⁵)
    B = d² t³ / [186624 (1+q²)²] ×
        { t [4410 q² − 7105 q⁴ − 7776 d²(1+q²)²]
          − (1296 q² + 80820 q⁴)/A }.

The leading term is independent of the quadratic pressure-filter coefficient. It applies to both horizontal filters in this linear model. For A = 50, d = 0.1, q = 0.4 it simplifies to

    B = t³ (102314 t − 11115) / 6130890000.

This is positive throughout the diagnostic range 0.7 ≤ C ≤ 1.8 for M = 0.1 aligned with the wave. For C = 1.8 and ε = 0.3, the exact matrix calculation gives HLLC gains of 1.000000360 for the wide scheme and 1.000000389 for the original filter. That wave spans about 2,618 vertical levels. At C = 0.7 and ε = 0.05 both operators give growth of 1.015 × 10⁻¹¹ per step even with the pressure filter bypassed. The effect is small but rules out a universal strict stability claim for arbitrary vertical wavelengths. These are model predictions. No inference is made that the long-wave mode drives a particular nonlinear failure.

## Data and reproduction

Use crossings.csv for the plot and the reported thresholds. A blank first_fail denotes the scan endpoint of 1.8. The tile rows include all discrete angles. The full rows in this file restrict only the horizontal angle as specified above. Both use a spectral-radius tolerance of 10⁻¹⁰. In the optional outputs full50.csv and full1.csv the exploratory search includes long waves and uses a larger 10⁻⁵ detection threshold to locate strong instabilities. Those files do not establish strict stability. The flat50 files use θz = 0. The tile50 files give gains at four test CFLs. Series coefficients and the independent 65-digit eigensolutions are in series.log and long.csv.

Run from this directory with Python, NumPy, Matplotlib, SymPy and mpmath. The full searches use three processes.

    export OPENBLAS_NUM_THREADS=1
    python3 short.py
    python3 plot_limits.py
    python3 series.py > series.log
    python3 high_precision.py
    python3 limits.py full 50
    python3 limits.py flat 50
    python3 limits.py tile 50
    python3 limits.py full 1
