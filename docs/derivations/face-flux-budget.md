# Round-off in the budget of the `face_flux` output

The `face_flux` output ([user guide](../user_guide/output.rst)) stores, per block and interval, the
accumulated face transports $X_f$ (`xfer1..3`), the EOS limiter's corrections $C_c$ (`eoscorr`) and the
states at both ends. For a set $B$ of cells with boundary faces $\partial B$, outward sign
$\sigma_f=\pm1$, areas $A_f$ and volumes $V_c$, each mass or species row leaves

$$R=\sum_{c\in B}V_c\,(u^{\rm end}_c-u^{\rm start}_c)+\sum_{f\in\partial B}\sigma_fA_fX_f-\sum_{c\in B}V_cC_c .$$

In exact arithmetic $R=0$. This page derives how far rounding can move it, $|R|\le B_{\rm state}+B_{\rm
register}+B_{\rm sum}$, plus $B_{\rm filter}$ with the acoustic filter. `tests/test_face_flux.py` forms the three terms beside a run and holds $R$ to them.
They are worst-case bounds: every rounding is counted with its largest size and one sign.

**Notation.** $\mathsf u=\varepsilon/2$ is the unit round-off, $\mathsf u_{64}=2^{-53}$, $\mathsf
u_{32}=2^{-24}$. A step has $n$ stages with weights $w_{0,s},w_{1,s},w_{2,s}$ and
$c_s=\prod_{t>s}w_{1,t}$. $T_f$ is the stage's face total in the flux register, $P_c=\Sigma_fA_f|T_f|$ over the
faces of cell $c$, and $G_f=\sum_{\rm steps}\sum_sc_sw_{2,s}\,\Delta t\,|T_f|$ the gross transport per area. Products of
round-offs are dropped.

## 1. Why the exact budget closes

A stage limits the state on entry ($u\to u+e_s$), advances it, and limits the result ($u\to u+d_s$):

$$u_{s+1}=w_{0,s}u_0+w_{1,s}(u_s+e_s)-w_{2,s}\,\Delta t\,V^{-1}\textstyle\sum_f\pm A_fT_f+d_s .$$

With $w_0+w_1=1$ the difference $u_s-u_0$ obeys a linear recursion, whose end value is

$$u_n-u_0=-V^{-1}\sum_f\pm A_fS_f+\sum_s\Big(c_sw_{1,s}\,e_s+c_s\,d_s\Big),\qquad S_f=\sum_sc_sw_{2,s}\,\Delta t\,T_f .$$

$S_f$ is the register's stored accepted-step field, per unit area, and the bracket is what `eoscorr` adds per
step. A redo's restore limits $u_0$ itself before the next attempt: weight 1. Two blocks that share a face
hold the same $T_f$, so interior faces of $B$ cancel. The state weights must sum to one exactly:
`LimiterLedger` refuses a stage with $w_0\ne1-w_1$ in floating point. $1-w_1$ is exact for the weights
in use (Sterbenz for $w_1\ge1/2$; $w_1=1/4$ and $1-2/3$ by construction in the pinned pyharp, 2.7.17 or newer).

## 2. State update, $B_{\rm state}$

Per cell, row and stage. The divergence multiplies ($A_fT_f$, 1), subtracts (1), adds the three directions
(at most 2) and divides by $V$ (1); $\Delta t$ multiplies (1): 6 roundings of at most $\mathsf
u\,\Delta t\,P_c$.

**FP64 state** (weighted combine, `rk_stage.cu` and pyharp): $(w_0u_0+w_1u_s)+w_2\delta u$ rounds each product
once, the state terms twice more and $w_2\delta u$ once more. The registered weights are the ones used, so
they add nothing.

$$B_{\rm state}=\mathsf u_{64}\sum_{\rm steps}\sum_sc_s\sum_{c\in B}\Big[3V_c\big(w_{0,s}|u_0|+w_{1,s}|u_s|\big)+8\,w_{2,s}\,\Delta t\,P_c\Big].$$

**FP32 state** (`dynamics.perturbation`, `precision: float32`; $u$ is then the stored departure): the areas, the
volume and $\Delta t$ are rounded to FP32 first, 3 more on the divergence. The combine is the delta form
$u_0+w_1(u_s-u_0)+w_2\delta u$. On either backend its terms take at most 2 roundings on $u_0$, 5 on
$w_1(u_s-u_0)$ (the difference, the weight's cast, the product, two sums) and 4 on $w_2\delta u$. With
$|u_s-u_0|\le|u_s|+|u_0|$:

$$B_{\rm state}=\mathsf u_{32}\sum_{\rm steps}\sum_sc_s\sum_{c\in B}\Big[V_c\big((2+5w_{1,s})|u_0|+5w_{1,s}|u_s|\big)+13\,w_{2,s}\,\Delta t\,P_c\Big].$$

## 3. Register fold, $B_{\rm register}$

$S\leftarrow w_1S+(w_2\Delta t)T$ rounds a stage's term three times when it enters ($w_2\Delta t$, the product, the
sum) and twice in each later stage: at most $2n+1$. In the FP32 perturbation mode the register also books in
FP32, where the casts of $w_2\Delta t$ and $w_1$ make it $3n+1$:

$$B_{\rm register}=(2n+1)\,\mathsf u_{64}\sum_{f\in\partial B}A_fG_f\qquad\text{or}\qquad(3n+1)\,\mathsf u_{32}\sum_{f\in\partial B}A_fG_f .$$

The output cannot remove this term: it widens the stored $S_f$ exactly and leaves the register's precision
alone.

## 4. FP64 sums, $B_{\rm sum}$

Over $N$ accepted steps each face adds $N$ times and is multiplied by $A_f$ once. Each end state adds
its reference (perturbation form) and is multiplied by $V_c$. A correction is a difference (1), a weight (at most
$n$), a sum over the $2n+1$ call sites and $N$ steps, and a product. The reader's own sum is exact
(`math.fsum`). With $D_c=\sum|\text{weighted corrections}|$:

$$B_{\rm sum}=\mathsf u_{64}\Big[(N+1)\sum_{f\in\partial B}A_fG_f+2\sum_{c\in B}V_c\big(|u^{\rm end}_c|+|u^{\rm start}_c|\big)+(3n+3+N)\sum_{c\in B}V_cD_c\Big].$$

The test's corrections have one sign per cell and row (a deficit is filled, its donors pay), so there
$D_c=|C_c|$.

**Vertical implicit correction in FP64.** The test holds a run with an FP64 implicit solve to the same $B$. The
species transfers of the correction enter the register as a prefix sum over the column, whose rounding the terms above
do not count. It is small where the species is present in the box: the posted transfers, prefix sum included, gave at
most $2\times10^{-6}$ of $R$ with 1 s steps and 0.15% with 60 s steps (CPU). $R$ then stays near 0.03 of $B$, as in the
explicit runs, because the Runge-Kutta combine dominates. Exception: where a species has almost left the box but
remains lower in the column, the rounding of the implicit correction's species prefix sum can dominate the residual and
exceed this bound. For settled rain with 60 s steps it reached tens of times the bound, which is an example and not a
limit. This is round-off, not a missing transfer.

## 5. Acoustic filter, 3-D grids

`dynamics.acoustic-filter` changes $\delta u$ after the transport. On a 3-D grid it joins only cells that share a
face. Cell $i$ receives from its neighbour $j$

$$f_{ij}=\lambda\,\mu'\,\mathrm{clamp}(r_j-r_i)\,\min(1,V_j/V_i),\qquad
V_if_{ij}=-V_jf_{ji}=\lambda\mu'\,\mathrm{clamp}(r_j-r_i)\,\min(V_i,V_j)\equiv m_f ,$$

split into dry air and species by the donor's mass fractions. $r$, the donor limits and $V$ in the ghosts are the
neighbour's own values, so $m_f$ is one number per face. The register's total takes $m_f/(A_f\Delta t)$, or 0 where
$A_f=0$ and so $m_f=0$ (a pole), and the fold of section 1 weighs it as it weighs the transport. With
$q_f=|m_f|/(A_f\Delta t)$ per row, $n_s$ species,
$Q_c=\Sigma_fA_fq_f$ over the faces of cell $c$, and $P_c$ now the transport alone:

- **In the cell.** The kernel forms $f_{ij}$ with 5 roundings and a species share with 6. The dry share subtracts
  the $n_s$ species shares, at most $11+n_s$. Adding the six pairs takes 5 more, adding to $\delta u$ one, and
  $w_2\delta u$ two: $19+n_s$. In FP32 the two volumes and $\lambda$ are rounded first and $w_2\delta u$ takes
  two more: $24+n_s$.
- **On the face.** The post forms $m_f/(A_f\Delta t)$ with 6 roundings, the species share with 7 and the dry
  share with at most $14+n_s$. In FP32 the area, the volume, $\lambda\mu'$ and $\Delta t$ are rounded first: $18+n_s$. Adding
  it to the total rounds $|T_f|$ once.

$$B_{\rm filter}=\mathsf u\sum_{\rm steps}\sum_sc_sw_{2,s}\,\Delta t\Big[k_c\sum_{c\in B}Q_c+\sum_{f\in\partial
B}A_f\big(k_fq_f+|T_f|\big)\Big],\quad (k_c,k_f)=(19+n_s,14+n_s)\ \text{or}\ (24+n_s,18+n_s).$$

The test takes $q_f$ from the difference of the register totals of two runs, with and without the output. In a plane
or a column the filter also joins cells two and three apart and across diagonals. No single face carries those
transfers, and the output refuses the combination.

## 6. The sum over many intervals

The bound holds for one output interval, and `tests/test_face_flux.py` applies it to each interval separately. A
residual can fail the test only when the state and the implicit solve, if there is one, are both FP64. For an FP32 state
it is printed and fails nothing. The running sum of the residual over several intervals is documented here and fails
nothing either.

The FP32 running sum grows like random rounding. The FP64 running sum has a small steady bias and grows close to
linearly. For rain two measurements differ, see below the table. Measured over 200 intervals of three 1 s steps on the
closed sphere, for the six boxes of the test and one block per panel: the residual of one interval does not grow, and
the running sum grows as $n^p$ with the number $n$ of intervals, $p=1/2$ for independent roundings and $1$ for a steady one,

| $p$, CPU / CUDA | `rho` | vapor | cloud | rain |
|---|---|---|---|---|
| FP64, explicit | 0.99 / 0.97 | 0.96 / 0.97 | 0.95 / 0.95 | 0.76 / 0.75 |
| FP64, vertical implicit correction | 0.94 / 1.07 | 0.97 / 1.02 | 0.90 / 0.91 | 0.77 / 0.78 |
| FP32 state | 0.42 / 0.75 | 0.57 / 0.47 | 0.73 / 0.27 | 0.63 / 0.35 |

For rain in FP64 our runs gave $p$ = 0.75 to 0.78 over 200 intervals. Linfeng's review runs gave 1.02 explicit and 0.96
with the implicit correction, over 150 intervals on CPU at commit `99f5e8c1`.

One run gives a scattered $p$ for a random sum. The mean FP64 residual is 2 to 16 standard errors from zero in every box
and row, always positive. The FP32 means reach 3.1 standard errors at most and have either sign.

## 7. What the bound does not cover

- **Changes the output does not record:** forcing, saturation adjustment, chemistry, changes made outside snapy.
- **A vertical implicit solve in FP32** (`implicit-precision: float32`) on an FP64 state. Its round-off is FP32's, far
  above the FP64 bound. Measured residuals over an interval, relative to a row's mass in the box:

  | Run | Step | Residual / mass in the box |
  |---|---|---|
  | Ours: two-block Cartesian slab, 10 x 12 and 40 x 48 cells, 3 steps per interval, CPU and CUDA | 1 s | $5\times10^{-12}$ to $5\times10^{-11}$ |
  | Linfeng's review: 3-D Cartesian, 20 x 12 x 12 cells in 2 x 2 blocks, 3 steps per interval, 10 intervals | 5 s | $1.0\times10^{-12}$ to $3.4\times10^{-11}$ |
  | Jiheng's review | 1 s | $1.7\times10^{-11}$ |
  | Jiheng's review | 10 s | $1.5\times10^{-9}$ |

  The range of Linfeng's runs is over the rows, each with its worst interval, so $1.0\times10^{-12}$ is the smallest row
  maximum and not the smallest single interval. The step alone does not set the size: the 5 s runs are no larger than our
  1 s runs. The grid and the state may matter, which is untested. These are measured values, not an upper limit.
- **Two copies of a shared face.** The bound assumes they are equal. The test compares them bit for bit
  first, before the canonical copy replaces the other. One case differs: the periodic x3 wrap of a spherical-polar
  grid, after a limiter repair within reach of it. The ghost cell widths there (`dx3f`, differences of the rounded face
  angles) are rounded apart from the owner's, the repair weighs the column with them, and the two repaired columns
  differ by round-off. The fluxes built from them can then differ in any row. In our stages with random negative
  cells the copies differed in up to 2% of the wrap values. The difference is a few $10^{-15}$ of the row's largest flux
  at most, but many units in the last place (ulp) where the flux itself is close to zero:

  | Run | Largest difference, relative | Largest difference in ulp of the face |
  |---|---|---|
  | Ours, 1 and 2 x 2 blocks, 12 and 48 cells in x2, 24 in x3, CPU and CUDA | $9.3\times10^{-16}$ of the row's largest flux | 104, in one stage |
  | Jiheng's review | $2.4\times10^{-15}$ of the row's largest flux | 79 |
  | Linfeng's review, setup below | $1.1\times10^{-16}$ of the row's largest flux | $1.3\times10^4$, in one stage |

  Linfeng's setup: one block with nx1 = 10, nx2 = 12, nx3 = 24, radius $6.00\times10^6$ to $6.02\times10^6$ m, colatitude
  $0.3\pi$ to $0.7\pi$ and the full circle in x3. Three rk3 steps of a fixed $10^{-3}$ s, FP64 state, no implicit solve,
  CPU, with a species repair forced in every column. 4 of 120 values differed, in the first stage of the first step. The
  setup of Jiheng's runs is not recorded here.

  With a ring whose cell width is exact in binary (24 cells of 0.25) no value differs.
