# A horizontal acoustic filter using three ghost layers

This directory contains a standalone experiment for SNAPy. Two horizontal convolutions followed by four local face transfers implement a pressure response reaching the corners at (±3, ±3). Computing the normal potential at each halo face locally allows one round of input exchange on a uniform Cartesian grid with direct corner access.

* [CUDA prototype, timings and conservation checks](cuda/README.md) compare the three sweeps, their algebraic expansion and the new wide response in FP32 and FP64.
* [Stability analysis](stability.md) compares the two pressure responses with the second vertical implicit solve from [#480](https://github.com/chengcli/snapy/pull/480).

**Production SNAPy limits the acoustic filter to CFL 1.5.** The experiments extend to 1.8 to study the onset of instability. The [user guide](../../user_guide/acoustic_filter.rst#limit-on-the-configured-cfl) describes the tested range and additional growing modes in stratified flows. This experiment leaves the production solver and CFL limit unchanged.

## Scope and baseline

All offsets are horizontal at a single vertical level. Vertical implicit correction (VIC) retains the vertical operator. A horizontally uniform column receives no pressure correction, even with vertical structure. The stability calculation varies the vertical wavelength because the horizontal correction enters the coupled pressure and vertical momentum update.

Let $r=\delta p/c^2$, with the existing frozen-phase pressure derivative including changes in species densities. On a uniform horizontal plane let $L_d$ be the one-cell shift and $\Delta_d=L_d+L_d^{-1}-2I$. The current recurrence is

$$
Q=I+\frac9{64}(\Delta_x+\Delta_y),\quad g_0=r,\quad
g_{j+1}=r+Qg_j,\quad j=0,1,2 .
$$

Without clipping, the last local transfer supplies $0.9(Q-I)g_3$, so the full-strength pressure response is $T_0=0.1I+0.9Q^4$. This has 41 nonzero entries. The coefficient at $(4,0)$ is $0.9(9/64)^4$ and the one at $(3,3)$ vanishes. No radius-three pressure stencil can reproduce it exactly. An algebraic alternative is to evaluate $g_3=(I+Q+Q^2+Q^3)r$ in one 25-point gather and keep a final neighbor exchange. That control is called **fold** below. It assumes uniform volumes.

At configured CFL $C$ every candidate uses the same gain $S=I+a(T-I)$, with $a=\max(0,1-(0.7/C)^2)/(1-(0.7/1.8)^2)$. The 1.8 in this expression is a strength reference. The 1.8 experiments here are diagnostic.

## Candidate with 32 off-center samples

Define $C_l^d=(L_d^l+L_d^{-l})/2$ and $A_{lm}=(C_l^x C_m^y+C_m^x C_l^y)/2$. Each orbit averages all distinct signed permutations. The candidate labelled **wind32** in the data is

$$
T_w=\frac{91 I+79 A_{10}+79 A_{20}+51 A_{21}
                  -8 A_{30}-14 A_{32}-22 A_{33}}{256}.
$$

The integers are orbit totals. For example each corner $(\pm3,\pm3)$ has weight $-22/1024$. There are no vertical offsets. The coefficients sum to one and the second moment is exactly zero because $79+316+255-72-182-396=0$. The uniform-grid responses near zero grid angle obey

$$
\begin{aligned}
\widehat T_0&=1-\frac{81}{160}(\theta_x^2+\theta_y^2)+O(|\theta|^4),\\
\widehat T_w&=1-\frac{35}{128}(\theta_x^4+\theta_y^4)
                -\frac{1041}{512}\theta_x^2\theta_y^2+O(|\theta|^6).
\end{aligned}
$$

Thus the filter perturbs long waves at fourth order. There is fourth-order anisotropy. Exact rational Bernstein subdivision bounds the scalar response between $1/250$ and 1 over all horizontal angles. This bound concerns only the unlimited pressure multiplier. At the diagonal three-cell wave the full response falls from 0.100536 to 0.006836.

The search used a finite family of signed-permutation orbits and integer weights. [fit.py](fit.py) checks the measured candidate against 861 design points. Its upper bounds come from sampled neutral pressure gains in a resting column and diagonal winds at Mach 0.62 with CFL 1.7 and Mach 0.50 with CFL 1.8. The search uses the low-gain stability interval as a heuristic. It does not prove optimality. A simpler 16-neighbor design fitted at rest reduced the diagonal-wind stability margin substantially, including a gain of 1.019 at Mach 0.4, CFL 1.7, for purely horizontal HLLC modes.

## Computing the same scalar response with four donor pairs

The fast implementation uses two directional potentials. Define $D_l^d=(1-C_l^d)/(1-C_1^d)$ as a polynomial, including its continuous value at zero. For $l=0,1,2,3$ the polynomials in one direction are $0,I,2I+2C_1,3I+4C_1+2C_2$. With $w_{lm}$ the normalized orbit weights above,

$$
G_x = \sum_{lm}\frac{w_{lm}}8
   [D_l^x(I+C_m^y)+D_m^x(I+C_l^y)],\qquad G_y=G_x(x\leftrightarrow y).
$$

Expanding the differences gives

$$
(T_w-I)r=\Delta_x(G_x r)+\Delta_y(G_y r).
$$

The first kernel forms $G_xr$ and $G_yr$ with extents $(2,3)$ and $(3,2)$. The next kernel takes differences at the four faces. With $\kappa=0.9(9/64)$ it passes $G_dr/\kappa$ and weight $\kappa$ into the existing donor calculation. The active donor, dry-air tracer ratios, enthalpy and centered velocities remain local to the face. The volume-weighted transfers on opposite sides of an interior face cancel when both use identical endpoint data. The existing per-cell outgoing bound is $4a\kappa\le0.50625$.


The scalar identity assumes equal cell volumes and no clipping. Transport over 32 distant donor pairs would change the nonlinear updates to composition and energy. The CUDA prototype retains the four local donors.

## Accuracy on a periodic plane

A horizontal 160 × 160 periodic linear acoustic system starts with a Gaussian pressure pulse, zero velocity and unit sound speed. [pulse.py](pulse.py) advances the real-space optimal linear reconstruction and RK3, including the horizontal jump-stress cap. The reference is the analytic evolution of the sampled Fourier modes. Results are for CFL 1.7 after 30 steps.

| Pressure or wave measure | Current | 32-neighbor response |
|---|---:|---:|
| Relative pressure L2 error, Gaussian width 6 cells | 12.30% | 3.20% |
| Relative pressure L2 error, Gaussian width 3 cells | 53.56% | 23.05% |
| Axial phase-speed error, wavelength 16 cells | -3.20% | +0.32% |
| Diagonal phase-speed error, wavelength 16 cells | -3.22% | -0.072% |
| Axial amplitude after one step, 16 cells | 0.99377 | 0.99292 |
| Retained quadratic acoustic energy, width 6 | 98.05% | 97.28% |

Pressure propagation improves despite slightly greater attenuation. The quadratic acoustic diagnostic measures the wave perturbation. It differs from the conservative total energy budget. The synthetic pulse excludes nonlinear WENO weights, boundaries, gravity and moisture.


## Panel boundaries

A cube vertex has three panels and two possible orders for crossing the adjoining edges. In the direct scalar topology check at C48, 600 of 442,368 ordered offsets had two different endpoints. Always crossing x first gave 200 asymmetric directed entries and 144 nonzero column sums of the increment. Giving equal weight to both paths removed those defects at C3, C6, C12 and C48.

This check covers the direct stencil on uniform volumes. Using the two directional potentials on a cubed sphere still requires consistent face orientation, rotation of the directional pair, variable-volume weights and seam tests.

## Reproduction

Run from this directory with Python 3, NumPy and SciPy. The coefficient search caches neutral gains in `limits.npz`. The exact bound on the scalar response and the pulse test work independently of that cache.

```sh
export OPENBLAS_NUM_THREADS=1
python3 fit.py
python3 certificate.py
python3 waves.py
python3 pulse.py
python3 corners.py ../../.. --n 3 6 12 48
python3 cuda/verify.py
```
