.. _acoustic-filter:

Conservative acoustic filtering in FP32
=======================================

Use this option to take longer RK3 steps in low-Mach atmospheric
flows when grid-scale sound limits the step. It reduces the pressure response
to short waves by moving mass, momentum and energy between cells. Long waves
still propagate. If the result depends on acoustic arrival times, shocks or
small-scale symmetry, check the error against an unfiltered run.

The filter is **off by default**. In two dimensions, a configured CFL of
0.9 or less bypasses the correction. At 1.8 the correction has full strength.
This doubles the requested acoustic step relative to a run at 0.9 for the
same state. Explicit diffusion and particle transport retain their own limits.
The linear stability limit, the number of accepted steps and elapsed
time are separate measurements.

Configuration
-------------

This fragment assumes a Cartesian dry-air deck with the dry species defined
under ``species``. Keep the problem's full geometry, initial conditions and
boundary conditions. The benchmark commands below generate complete decks.

.. code-block:: yaml

   dynamics:
     precision: float32
     perturbation: true
     acoustic-filter: true
     conversion-order: 2
     reference-column: {pressure: 1.e5, potential-temperature: [300.]}
     equation-of-state: {type: ideal-moist, limiter: true}
     reconstruct:
       vertical:   {type: wenoz, scale: false, shock: false}
       horizontal: {type: wenoz, scale: false, shock: false}
     riemann-solver: {type: hllc}
   integration:
     type: rk3
     implicit-scheme: 0
     execution: eager
     redo: true
     cfl: 1.8
   forcing:
     const-gravity: {grav1: -9.8}

* Choose ``hllc`` or ``lmars`` and ``weno5`` or ``wenoz`` independently.
  With ``shock: false`` the pressure and velocity traces use CP5. The
  nonlinear WENO choice still affects density and composition.
* Use ``ideal-moist`` even for dry air. For a moist column add the vapor and
  condensate species and supply the reference composition. For example,
  ``temperature: [300.]`` with ``mass-fractions: {H2O: [0.01]}`` describes an
  isothermal column with one percent vapor by mass. Use ``temperature`` in
  place of ``potential-temperature``. Constant potential temperature in the
  dry example gives a stratified temperature profile. Bryan's driver
  supplies its own bubble-free moist column.
* Set ``geometry.cells.nghost`` to 3 and keep at least three owned cells
  per active direction in each block. Use ``cartesian`` or
  ``gnomonic-equiangle`` with the ``cubed-sphere`` layout. On the sphere
  leave axial momentum conservation off.
* Use full gravity along negative :math:`x_1` and all active flux directions.
  Omit the separate ``anomaly`` and ``perturbation-flux`` options. Embedded
  boundaries are unsupported. Use eager execution for Cartesian or
  distributed meshes. A cubed sphere on one GPU can also use strict CUDA
  graph replay as described below.

Vertical implicit correction, diffusion, settling and tracers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These options can be enabled separately or together. For a moist deck
with dry air, water vapor, liquid water and the corresponding reaction,
merge the following settings with the configuration above. See
``tests/test_reference_column.yaml`` and ``tests/test_acoustic_coupling.py``
for a complete example with a nonuniform reference profile.

.. code-block:: yaml

   integration:
     type: rk3
     cfl: 1.2
     implicit-scheme: 9
     implicit-precision: auto
     execution: eager
     redo: true
   forcing:
     const-gravity: {grav1: -9.8}
     diffusion: {nu_iso: 100.0, kappa_iso: 100.0}
   sedimentation:
     radius: {}
     density: {}
     const-vsed: {H2O(l): -2.0}
   scalar: {nvar: 2, names: [uniform, dye]}

* Use ``implicit-scheme: 1`` for partial or ``9`` for full vertical
  implicit correction (VIC). Each block must own a complete column
  (``nb1: 1``). Horizontal blocks can be local or distributed. With
  ``implicit-precision: auto``, the cubed sphere uses a double-precision
  column solve. Prognostic departures and tracers remain in FP32.
  This precision selection also applies with the filter off. In a wide
  solve, both the primitive input and the right-hand side use the solve
  dtype. An explicit FP32 column solve still requires Cartesian ideal-moist.
* ``nu_iso`` and ``kappa_iso`` control explicit viscosity and thermal
  diffusion. VIC treats vertical acoustics. The separate radial diffusion
  solve (``implicit_radial``) requires the dry ideal-gas EOS on a cubed
  sphere and is outside this ideal-moist configuration.
* A negative fall speed moves liquid toward the lower wall. The native
  Stokes law can also supply the velocity from particle radius and density.
  Supply passive tracer mixing ratios per unit dry air as ``scalar_r``
  at initialization. Advance the coupled state through ``Mesh`` or
  ``MeshBlock`` so that hydro and tracer transfers share an RK stage.

From the conservative stage to a pressure increment
---------------------------------------------------

Let :math:`U=(\rho_s,\boldsymbol m,E)` collect the partial densities of
dry air and all other species, momentum density and gas energy density
(including kinetic energy). Write :math:`U=U_0(x_1)+U'`, where the prescribed
hydrostatic reference is fixed in time. Thus :math:`\delta U'=\delta U`.
The standard hydro stage computes its Euler increment from face fluxes
and source terms, including the balanced pressure force and gravity work,

.. math::

   \delta U_i = -\frac{\Delta t}{V_i}
       \sum_{f\in\partial i} A_f F_{if} + \Delta t\,S_i .

Here :math:`F_{if}` is outward and includes the usual face corrections.
The filter reads the completed native increment after flux limiting,
diffusion, sedimentation and any vertical implicit correction. With
tracers it waits for the matching scalar increment. User stage forcings,
RK combination and final saturation adjustment follow the filter.
Each RK stage uses its own current primitive state.
The stage's Euler candidate becomes :math:`U'_i+\delta U_i+\Delta U_i`,
with the additional exchange :math:`\Delta U_i` defined below. The method
uses no elliptic solve. It leaves registered face fluxes unchanged, so a
regional budget based only on face fluxes misses the extra transfers.

For the ideal-moist EOS, let :math:`Y_s=\rho_s/\rho`,
:math:`\rho=\sum_s\rho_s`, :math:`\boldsymbol u=\boldsymbol m/\rho`
and :math:`K=|\boldsymbol u|^2/2` in an orthonormal frame.
Write :math:`(c_v,R,b)=\sum_sY_s(c_{v,s},R_s,b_s)` for the mixture heat
capacity, gas constant and energy offset. Condensed species have
:math:`R_s=0`. The stage EOS supplies the coefficients. At fixed composition,

.. math::

   p=\rho R T,\qquad E=\rho(c_v T+b+K),\qquad
   H=(c_v+R)T+b+K,\qquad c^2=(1+R/c_v)R T .

The derivative allows each partial density to vary independently. Differentiate
the internal energy and pressure before eliminating :math:`\delta T`,

.. math::

   \begin{aligned}
   \rho c_v\delta T &=
   \delta E-\boldsymbol u\cdot\delta\boldsymbol m + K\delta\rho
   -\sum_s (b_s+T c_{v,s})\delta\rho_s,\\
   \delta p &= \rho R\delta T+T\sum_s R_s\delta\rho_s .
   \end{aligned}

The scalar to exchange has units of density,

.. math::

   r=\frac{\delta p}{c^2} =
   \frac{\delta E-\boldsymbol u\cdot\delta\boldsymbol m+K\delta\rho
   -\sum_s b_s\delta\rho_s+
   T\left[(c_v/R)\sum_s R_s\delta\rho_s-\sum_s c_{v,s}\delta\rho_s\right]}
   {(c_v+R)T} .

This is a frozen-phase derivative. The normal phase adjustment still runs.
Dropping the composition terms would interpret changes of species or binding
energy as compression. In a uniform state the direction
:math:`(Y_s,\boldsymbol u,H)\,d\rho` preserves velocity, composition and
specific entropy to first order, with :math:`dp=c^2 d\rho`. Moving mass
along that direction changes the pressure increment while leaving the linear
contact and shear modes alone. In a stratified or condensing flow the
decomposition is approximate. The filter responds to any source in the
hydro increment that changes the projected pressure.


Riemann flux and pressure precision
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

HLLC and LMARS both use the existing face reconstruction. For FP32 LMARS
let :math:`p'_L,p'_R` be departures from a common face pressure
:math:`p_0` and :math:`Z=\bar\rho\bar c` the acoustic impedance.
The face velocity and pressure contribution are

.. math::

   u_* = \frac{u_L+u_R}{2}+\frac{p'_L-p'_R}{2Z},\qquad
   p'_* = \frac{p'_L+p'_R}{2}+\frac{Z}{2}(u_L-u_R).

Computing the jump from departures preserves pressure differences smaller
than one FP32 spacing at :math:`p_0`. The sound speed uses total pressure.
The dry Cartesian energy split transports the common reference enthalpy
density :math:`\gamma p_0/(\gamma-1)` at :math:`u_*` in the high-precision
part of the flux. Moist and spherical runs use the full enthalpy flux.

Spatial response
----------------

Let :math:`C` be the configured CFL, :math:`C_0=0.9` for a vertical plane
and :math:`C_0=0.7` for three active directions. The strength multiplies
the conservative exchange. The ideal uniform-grid operator on :math:`r` is

.. math::

   a(C)=\begin{cases}
      0 & 0<C\le C_0,\\
      \dfrac{1-(C_0/C)^2}{1-(C_0/1.8)^2} & C_0<C\le1.8,
   \end{cases}
   \qquad \mathcal S=I+a(\mathcal T-I).

The ramp follows the inverse square of the desired step since the wave
frequency scales as the square root of the pressure response. A shorter
last step or a retry retains the configured strength. The code rejects a
configured CFL above 1.8. Reduce the CFL if retries or solution differences
grow. Set ``acoustic-filter: false`` for an unfiltered control.

Vertical plane
~~~~~~~~~~~~~~

Let :math:`A_{lm}` average the distinct signed permutations of offset
:math:`(l,m)` in cells. With uniform volumes and no limiting,

.. math::

   \mathcal T_2=\frac{49 I +30 A_{10}+17 A_{11}+29 A_{20}
                     +18 A_{21}-15 A_{33}}{128} .

There are four points in each orbit except :math:`A_{21}`, which has eight.
The central coefficient follows from the neighbor differences. The sum is
one and the radial second moment cancels,

.. math::

   30+2(17)+4(29)+5(18)-18(15)=0.

By symmetry :math:`\widehat{\mathcal T}_2=1+O(|\boldsymbol\theta|^4)` at
small grid angle. To evaluate it, replace :math:`A_{lm}` by

.. math::

   \frac{\cos(l\theta_1)\cos(m\theta_2)
        +\cos(m\theta_1)\cos(l\theta_2)}{2} .

The radius is three cells **on the increment**. Reconstruction reads its
own halos first. The combined dependency on the initial state can extend
farther than three cells, so exchanging the newly computed increment is
essential. In a single vertical column the absent horizontal offset collapses
to zero.

Three dimensions and the cubed sphere
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use only face neighbors :math:`j\sim i`, with volume :math:`V_i`. Define

.. math::

   (Q f)_i=f_i+\mu\sum_{j\sim i}
     \frac{\min(V_i,V_j)}{V_i}(f_j-f_i),\qquad \mu=\frac9{64}.

Start with :math:`g=r` and repeat :math:`g\leftarrow r+Qg` three times.
The final transfer uses :math:`0.9(Q-I)g`, giving

.. math::

   \mathcal T_3=0.1I+0.9Q^4,\qquad
   \widehat{\mathcal T}_3=0.1+0.9
   \left(1-\frac9{16}\sum_{d=1}^{3}\sin^2(\theta_d/2)\right)^4 .

The Fourier expression assumes a periodic uniform cube. The leading
long-wave change is quadratic in grid angle. This is a larger modification
of resolved sound than in a vertical plane. Four successive nearest-neighbor
operations reach four graph edges while requiring only one halo layer per
exchange. A panel corner needs no choice of diagonal neighbor.

.. figure:: ../_static/acoustic/response.png
   :alt: Signed stencil coefficients and pressure response versus grid angle.
   :width: 100%

   Full-strength response for a uniform background. Each nonzero component
   of the grid angle is the same along a given cut. Unity preserves the
   pressure tendency of main. This multiplier acts on one equation of
   the linear system and differs from a wave-speed ratio.


Horizontal filtering with VIC
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The column solve already treats the vertical pressure response. Let
:math:`J_1` be its vertical flux Jacobian in divergence form.
For an RK3 stage with weight :math:`b\in\{1,1/4,2/3\}`, the
linearized column update is

.. math::

   \delta U_{\rm VIC} =
     (I+b\Delta t\,J_1)^{-1}\delta U_{\rm explicit}.

Only the matrix uses the weighted time step. The filter projects the
completed increment, including the column update and subsequent native
sources, and exchanges mass **at fixed height**. The RK combination
then weights the result. This ordering preserves the native vertical
transport, its work and its tracer correction.

In a vertical plane, sum the coefficients over the vertical offsets.
Writing :math:`L` for a shift by one horizontal cell gives

.. math::

   \mathcal T_{2,h} =
    \frac{314 I+82(L+L^{-1})+47(L^2+L^{-2})-30(L^3+L^{-3})}{512}.

In 3D, restrict :math:`Q` and the final pair transfers to the four
horizontal face neighbors. The original strength ramp still applies.
The response to any purely vertical wave is unity, and a single
column bypasses the filter. No vertical packet exchange or additional
vertical gravity work is needed in this mode.


Pairwise transfer and energy balance
-------------------------------------

Each pair uses the same volume factor and the same donor on both sides.
For a plane take :math:`g=r` and divide each off-center coefficient of
:math:`\mathcal T_2` by its orbit size to obtain :math:`w_{ij}`. In 3D
use the accumulated :math:`g` and :math:`w_{ij}=0.9\mu`. Define the
available density and the signed mass entering :math:`i` from :math:`j` by

.. math::

   \begin{aligned}
   B_i&=\max\left(0,\min\left[\rho_i,
     \min_{s:Y_{s,i}>0}\frac{\rho_{s,i}+\delta\rho_{s,i}}{Y_{s,i}}\right]\right),\\
   M_{ij}&=a\,|w_{ij}|\min(V_i,V_j)\,
      \operatorname{clip}\left(\operatorname{sgn}(w_{ij})(g_j-g_i),
                              -B_i,B_j\right).
   \end{aligned}

Take the sign of the weight **before** selecting the donor. A positive
:math:`M_{ij}` uses donor :math:`d=j`, a negative one uses :math:`d=i`.
The sum of the absolute outgoing weights is at most :math:`109/128` in a
plane and :math:`6(0.9)\mu` in 3D. Since both bounds are below one, even
simultaneous outflows cannot exhaust a species that had a nonnegative
provisional density. This bound assumes physical mass fractions. It cannot
repair a negative provisional state or guarantee positive internal energy.

For each partner add the following densities, with
:math:`\Phi_i=-g_1(x_{1v,i}-x_{1,\min})` and :math:`g_1<0`,

.. math::

   \begin{aligned}
   V_i\Delta\rho_{s,i} &= \sum_j M_{ij}Y_{s,d},\\
   V_i\Delta\boldsymbol m_i &= \sum_j M_{ij}
                    \frac{\boldsymbol u_i+\boldsymbol u_j}{2},\\
   V_i\Delta E_i^{\rm pair} &= \sum_j M_{ij}
                    \left(H_{ij}+\frac{\Phi_j-\Phi_i}{2}\right).
   \end{aligned}

Dry air receives the residual after all explicit species. For a dry fluid
:math:`H_{ij}=(H_i+H_j)/2`. With additional species use :math:`H_d` so
their offsets travel with their mass. The mean velocity makes the transfer
of momentum consistent with the first variation of kinetic energy at both
ends. In exact arithmetic :math:`M_{ji}=-M_{ij}`. The two gas-energy changes
sum to :math:`M_{ij}(\Phi_j-\Phi_i)`, exactly the negative of the change in
cell-center potential energy.

When the filter includes vertical transfers, SNAPy also accounts for
the variation of density inside a vertical cell.
For the extra density :math:`\Delta\rho_i=\sum_j M_{ij}/V_i`, add the same
moment correction used by gravity,

.. math::

   \Delta E_i=\Delta E_i^{\rm pair}+g_1
      \left[\sigma_i^2 D_1(\Delta\rho)_i+
             (\bar x_{1,i}-x_{1v,i})\Delta\rho_i\right].

Here :math:`D_1` is the centroid slope, and :math:`\bar x_1,\sigma^2` are
the centroid and variance under the cell measure. A uniform Cartesian cell
has variance :math:`\Delta x_1^2/12` and zero centroid shift. On the sphere
the radial measure is :math:`x_1^2\,dx_1`. This term balances the corresponding
subcell contribution to potential energy. The invariant is gas plus
gravitational energy. Pairwise conservation alone says little about the
accuracy of buoyancy, phase changes or the resolved wave spectrum.


Passive transport and limits on the step
----------------------------------------

The scalar solver first transports tracer density :math:`s_\ell` on
the limited dry-air flux. It then applies the implicit dry transfer
and the native dry source carry, if present. Use the **provisional**
mixing ratio per unit dry air for the extra acoustic exchange,

.. math::

   R_{\ell,i}^* =
   \frac{s_{\ell,i}+\delta s_{\ell,i}}
        {\rho_{{\rm dry},i}+\delta\rho_{{\rm dry},i}},\qquad
   V_i\Delta s_{\ell,i} =
     \sum_j M_{ij}\left(1-\sum_{s\ne{\rm dry}}Y_{s,d}\right)R_{\ell,d}^* .

Here the denominator uses total dry density including its reference.
Set the ratio to zero for a nonpositive carrier. Both ends use the same
donor and signed residual dry mass. Consequently a uniform mixing ratio
is preserved by the correction, and every transfer conserves tracer mass
even across a panel seam. If the provisional ratio lies within bounds,
the dry donor limit also bounds the amount of tracer removed. The passive
tracer contributes no pressure, momentum or energy. At reflecting vertical
walls both FP32 and FP64 perturbation runs mirror the mixing ratio and
multiply by the local ghost dry density. For a ghost cell :math:`g` and its
reflected interior partner :math:`i` the boundary condition is

.. math::

   s_{\ell,g} = \rho_{{\rm dry},g}
       \frac{s_{\ell,i}}{\rho_{{\rm dry},i}} .

The dry density departure is reflected while the reference varies through
the ghost layers. Copying total tracer density would therefore introduce
an artificial gradient in the mixing ratio. This boundary condition
applies independently of acoustic filtering.

The native viscous stress, conductive heat flux and particle fluxes of
species, momentum and energy enter the original hydro update once. The
filter acts on their contribution to the pressure increment. It cannot
relax their explicit stability limits. With the option enabled, the
automatic step additionally satisfies

.. math::

   \Delta t \le \min(C,C_0)\min\left[
     \Delta t_{\rm sources},
     \min_i\frac{\Delta x_{1,i}}
      {|u_{1,i}|+\max_s |v_{{\rm sed},s,i}|}\right].

The source bound is the native limit before applying the CFL, including
the geometry correction for diffusion. Omit the second term without
settling. For Stokes settling the bound uses the same slip correction
and speed cap as the face flux, evaluated before upwinding. The particle
limit applies even at a bypass CFL. At fixed step the bypass leaves both
increments unchanged. The usual advective, shear and retry checks still
apply. Drivers supplying a fixed step should check it against
``max_time_step``.


Communication and panel geometry
---------------------------------

The filter has its own message tags. It uses the existing mesh exchange,
panel orientation table and vector transformations. With the option off
there are no filter allocations, exchanges or changes to the panel fluxes.
In particular the existing JW06 mixed-precision anomaly configuration and
its CUDA graph eligibility are independent of this option.

#. Each block projects owned cells and packs :math:`r`, velocity, enthalpy,
   mass fractions, available density, volume, potential and any tracer
   ratios. In 2D with explicit vertical transport the
   vertical exchange precedes the horizontal one. The latter carries the
   newly filled vertical ghosts, including diagonal partners in a different
   block. Local periodic faces wrap. Physical faces extend the **partner
   index** by reflection, without reversing the partner velocity. This is
   a closed correction at the boundary. The physical flux still uses the
   problem's normal boundary condition.
#. The default 3D schedule exchanges one layer of this packet and one
   scalar layer after each recurrence. All horizontal sends are posted
   before waiting for any receives. Across a panel seam the direction may
   switch from :math:`x_2` to :math:`x_3` and the index along the edge may
   reverse. These are direct face partners, with no interpolation at panel
   corners.
#. Form momentum transfers in global Cartesian components. On a panel,
   convert the local contravariant velocity to Cartesian before exchange
   and return the correction to the local covariant momentum basis. In
   the EOS projection contract contravariant velocity with covariant
   momentum. This keeps the work independent of the panel frame.
#. For a vertical partition exchange the extra density row needed by the
   gravity slope. Every exchange uses the mesh's local block transport
   for same-process peers and the process group for remote peers. Run all
   blocks of a mesh together so their stage exchanges can complete.

For example, a Cartesian slab with four blocks uses the following layout
on two processes. Set ``blocks_per_process: 4`` for a single process with
the same global partition.

.. code-block:: yaml

   distribute: {layout: slab, nb2: 4, nb3: 1, blocks_per_process: 2}

For a six-panel grid set ``geometry.type: gnomonic-equiangle``, use the
angular bounds and custom horizontal boundaries of the sphere examples,
and select the following layout for two processes. Use six blocks per
process for a single process.

.. code-block:: yaml

   distribute: {layout: cubed-sphere, nb2: 1, nb3: 1, blocks_per_process: 3}

On two processes, the default assigns faces 0, 1, 2 to process 0 and
3, 4, 5 to process 1. To reduce communication between hosts, give each
process the three faces that meet at a cube vertex.

.. code-block:: yaml

   distribute:
     layout: cubed-sphere
     nb2: 1
     nb3: 1
     blocks_per_process: 3
     group_adjacent_faces: true

Use the same setting on both processes. The groups become (0, 1, 3)
and (2, 4, 5), so six of the twelve panel edges cross processes instead
of eight. Each face has two local and two remote neighbors. This option
requires two processes and one block per face. Omit it for a single
process or subdivided panels. It works independently of the filter.

The global face numbers stay fixed. In Python, identify each block by
its physical face when initializing fields or assembling results.

.. code-block:: python

   for block in mesh.blocks:
       layout = block.get_layout()
       face = layout.loc_of(layout.options.rank())[2]

Overlapping communication and computation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To run independent calculations while messages travel, set
``overlap_panel_exchange: true`` under ``distribute`` on every process.
It defaults to false and works with either panel assignment. For example,
the following configuration combines it with adjacent-face grouping.

.. code-block:: yaml

   distribute:
     layout: cubed-sphere
     nb2: 1
     nb3: 1
     blocks_per_process: 3
     group_adjacent_faces: true
     overlap_panel_exchange: true

The optimized schedule requires distributed FP32 perturbations and one
whole block per panel. Local meshes, subdivided panels and other precision
modes retain their usual schedule.

* Each stage reconstructs and packs both horizontal face directions
  before posting either exchange. This matters because a panel's x2 edge
  can meet its neighbor's x3 edge. While both exchanges are outstanding,
  the solver computes the vertical flux from the same stage primitives.
  The vertical reconstruction has its own scratch space and needs no
  remote column. Both exchanges finish before the horizontal flux solves.
* In the default four-round schedule, each smoothing pass and the
  final transfer need only the nearest horizontal neighbors. After
  filling the radial ghosts and posting the outgoing and incoming panel
  data, the solver evaluates the interior columns. It unpacks the halos
  before processing the one-cell perimeter, counting corners once.
  Each pass finishes before the next pass uses its output.

The stencil, message payloads and RK3 timestep rule stay the same.
The horizontal face states remain live during the vertical sweep, which
can raise peak memory. Measure wall time on the target interconnect.
Distributed filtering still requires eager execution. With the filter
off, the vertical sweep can run between the existing CUDA graph exchanges.

Batching filter messages
~~~~~~~~~~~~~~~~~~~~~~~~

On two ranks with three adjacent whole panels each, add
``aggregate_panel_messages: true`` under ``distribute`` on **both** ranks.
This option defaults to false. It requires ``group_adjacent_faces: true``
to take effect and works with or without communication overlap. The
filter must be active and the distributed run must use eager execution.
The option leaves the exchange of reconstructed face states and the
conserved state unchanged.

Each panel has two local neighbors and two remote neighbors. With UCX
and ``COMMUX_GROUP=1``, each panel independently submits its two remote
sends and two receives in one batch. The four requests share one CUDA
stream synchronization.
Each edge keeps its own message tag and the usual index reversal where
the two panel axes differ. Local neighbors exchange strips directly.
Gloo uses the same compact strips with individual requests.

The box stencil moves along one coordinate at a time. A horizontal
neighbor therefore has the same radial level and an owned position
along the edge, even at a panel corner. For a panel with :math:`N`
cells per edge, :math:`L` levels and :math:`g` ghost cells, a strip
needs :math:`NL` values per channel instead of
:math:`(N+2g)(L+2g)`. At C96 with 26 levels and three ghost cells this
saves 23.5% of the filter payload. The first exchange carries all donor
data, including any tracer ratios. The next three carry one scalar each.
With four rounds per stage, each rank submits :math:`3\times4\times3=36` UCX
batches covering 72 sends and 72 receives. The number of messages on
the wire and the four successive exchanges per stage stay the same.

Two filter exchanges per stage
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``distribute.reduce_filter_rounds`` to true on every rank to reduce the
number of times the filter waits for neighboring panels. This option is
off by default and applies to eager distributed runs with one whole block
per cubed-sphere face. It works with either panel assignment and with or
without overlap or batching. The following example enables all four
optimizations on two ranks.

.. code-block:: yaml

   distribute:
     layout: cubed-sphere
     nb2: 1
     nb3: 1
     blocks_per_process: 3
     group_adjacent_faces: true
     overlap_panel_exchange: true
     aggregate_panel_messages: true
     reduce_filter_rounds: true

At full strength and without donor clipping, the three smoothing
iterations and the final transfer are

.. math::

   g_0=r,\qquad g_{k+1}=r+Qg_k\quad(k=0,1,2),\qquad
   \delta r=0.9(Q-I)g_3 .

Each application of :math:`Q` reaches only the next cell. With two
layers of input, a block can reproduce its neighbor's first layer of
output. That gives the next operation all the inputs it needs.

#. **First exchange.** Send the donor data for the nearest layer, plus
   :math:`r` and cell volume for the second layer. Save :math:`r` on the
   owned cells and the first ghost layer. Compute :math:`g_1` on both,
   then :math:`g_2` on owned cells.
#. **Second exchange.** Send two layers of :math:`g_2`. Use the saved
   :math:`r` and volumes to compute :math:`g_3` on owned cells and the
   first ghost layer. Apply the conservative transfer on owned cells
   only. Donor selection, tracer transport and gravity work stay unchanged.

The extra smoothing follows the sending panel's coordinate order so
FP32 additions occur in the same order on both panels. Where three
panels meet, the neighbor beyond the end of a strip is the first ghost
on the perpendicular edge of the receiving panel. No diagonal corner
value is required. The radial stencil uses the same reflected or periodic
values as the owning block. VIC omits radial terms as usual.

Whole panels share the radial grid and potential at each height. The
receiver already has that potential, so its slot can carry the second
layer's :math:`r`. The second layer's volume adds one channel. For dry
flow without tracers, the compact messages therefore carry
:math:`9+2=11` values per edge cell per stage, the same total as
:math:`8+1+1+1` in four rounds. Two grouped ranks each send 36 remote
filter messages per RK3 step instead of 72. The two extra smoothing
passes over the first ghost layer use existing storage within the
three-cell halo.

Linear RK3 stability and long waves
------------------------------------

Consider a uniform resting fluid in one direction. Write
:math:`\theta=k\Delta x`, :math:`x=\sin^2(\theta/2)`. In the smooth limit
the centered derivative and the dissipative part of the upwind derivative
have symbols

.. math::

   \kappa=\sin\theta\left(1+\frac23 x+\frac8{15}x^2\right),
   \qquad \sigma=\frac{16}{15}x^3 .

For variables :math:`(p'/(\rho c),u')` and time measured in units of
:math:`\Delta x/c`, the pressure row is scaled by
:math:`S=\widehat{\mathcal S}`. The eigenvalues solve

.. math::

   \lambda^2+(1+S)\sigma\lambda+S(\sigma^2+\kappa^2)=0.

Away from strong dissipation the oscillation frequency is approximately
:math:`\sqrt S\,|\kappa|`. Thus the pressure filter slows short acoustic
waves. Its effect on damping also depends on the Riemann flux and the
RK polynomial. A spatially constant increment has :math:`S=1`. Both
operators recover the unmodified long-wave sound speed in the limit.

The script ``docs/derivations/check_acoustic_filter.py`` builds the coupled
pressure and velocity matrix for all directions, adds the contact modes,
and bisects the largest step satisfying

.. math::

   \max_{\boldsymbol\theta,j}
   \left|1+z_j+\frac{z_j^2}{2}+\frac{z_j^3}{6}\right|\le 1,\qquad
   z_j=\lambda_j\Delta t .

The table gives sampled limits in axis CFL :math:`(1+M)c\Delta t/\Delta x`
on a square or cube with equal Mach component :math:`M` in every direction,
:math:`\gamma=1.4` and optimal linear reconstruction. Angle increments are
:math:`\pi/96` in 2D and :math:`\pi/40` in 3D. Each column holds the
operator fixed as the step varies. Main's unfiltered LMARS symbol corresponds
to its FP64 perturbation solver. The nonlinear FP32 benchmarks below use HLLC.

.. csv-table:: Sampled RK3 stability ceilings
   :header: "Grid", "Flux", "M", "Main", "Full strength"

   2D, HLLC, 0.00, 1.0230, 1.9251
   2D, HLLC, 0.05, 1.0023, 1.9184
   2D, HLLC, 0.10, 0.9841, 1.9053
   2D, HLLC, 0.15, 0.9682, 1.8892
   2D, LMARS, 0.00, 1.0230, 1.9251
   2D, LMARS, 0.05, 1.0032, 1.9183
   2D, LMARS, 0.10, 0.9859, 1.9051
   2D, LMARS, 0.15, 0.9706, 1.8890
   3D, HLLC, 0.00, 0.7852, 2.0782
   3D, HLLC, 0.05, 0.8151, 1.9885
   3D, HLLC, 0.10, 0.7892, 1.9091
   3D, HLLC, 0.15, 0.7670, 1.8364
   3D, LMARS, 0.00, 0.7852, 2.0782
   3D, LMARS, 0.05, 0.7706, 1.9885
   3D, LMARS, 0.10, 0.7577, 1.9091
   3D, LMARS, 0.15, 0.7463, 1.8364

At rest in 2D the ratio of the sampled ceilings is 1.88. The target
of 1.8 uses margin relative to the unfiltered working CFL of 0.9. The
script also samples intermediate configured CFLs along the ramp. These
periodic estimates omit gravity, unequal spacing, panel geometry, nonlinear
weights, clipping and phase changes. They give no universal stability bound
for realistic meshes.

With VIC, the three stage matrices differ. The script evaluates their
RK combination directly for a dry resting fluid. It samples 44,928
combinations of wave angles, horizontal CFL and grid aspect ratio in
2D and 3D. For horizontal to vertical cell-width ratios from 0.1 to 100
and CFL values of :math:`C_0`, 1.2 and 1.8, the maximum spectral radius
was one to within :math:`10^{-11}`. This separate calculation omits
wind, explicit diffusion, particle transport and passive tracers.


Benchmarks against main
-----------------------

The reference is ``main`` at ``0a080867``. Both builds used the same example
drivers for the Robert initial condition and exact final step. The reference
library was built from main without any filter changes. The runs used FP32
perturbations, ideal-moist, HLLC, WENO-Z, explicit eager RK3 with retry
enabled, three ghosts and one Cartesian block. Output was written in FP64.
Each comparison requires identical initial fields, coordinates and final
time. All six runs reached the requested stop with **zero retries**.

.. csv-table:: Accepted steps and mean step size
   :header: "Case", "Horizontal × vertical", "Stop (s)", "Main steps", "Filtered steps", "Main dt (s)", "Filtered dt (s)"

   Straka, 256 × 64, 900, 3751, 1876, 0.239936, 0.479744
   Robert, 200 × 300, 1080, 83817, 41909, 0.012885, 0.025770
   Bryan, 400 × 200, 1000, 7570, 3785, 0.132100, 0.264201

Main used CFL 0.9 and the filtered runs used 1.8. As a separate bypass
check, Straka with the option enabled at 0.9 took 3751 steps and matched
all 18 final NetCDF variables on main exactly. In 3D the bypass ends at
0.7, so a 3D run at 0.9 already applies a correction.

The single-run wall times for main and filtered were 36.47 and 18.20 s
for Straka, 792.86 and 373.14 s for Robert, and 215.94 and 100.63 s for
Bryan. These include initialization and output. Main ran on dart11 and
the filtered version on dart10, both with Quadro RTX 4000 GPUs and other
work running concurrently. The step counts measure the reduction in work
cycles directly. The elapsed times cannot isolate a same-device speedup.

Field differences
~~~~~~~~~~~~~~~~~

For a field :math:`q` the relative difference is
:math:`\|q_{\mathrm{filt}}-q_{\mathrm{main}}\|_2/\|q_{\mathrm{main}}\|_2`.
RMS divides the norm of the difference by the square root of the number
of cells. For Straka and Robert use dry potential temperature minus 300 K
and 303.15 K, respectively. For Bryan use equivalent potential temperature
minus the initial undisturbed edge column at each height. The pressure
comparison uses the change since initialization in pascals.

.. csv-table:: Final differences relative to main at the same physical time
   :header: "Case", "Thermal L2", "Thermal RMS (K)", "Vertical velocity L2", "Velocity RMS (m/s)", "Pressure RMS (Pa)"

   Straka, 0.0306%, 0.000390, 0.268%, 0.01029, 3.099
   Robert, 8.59%, 0.006042, 2.30%, 0.01851, 0.0282
   Bryan, 1.79%, 0.009104, 0.699%, 0.02382, 0.597

.. figure:: ../_static/acoustic/temperature.png
   :alt: Thermal departures on main and with filtering, and their signed differences.
   :width: 100%

   Dry potential temperature departure in the first two rows and moist
   equivalent potential temperature departure in the third. The two
   solutions share a scale. The signed difference has its own scale.

**Robert is the most sensitive case.** Its 0.5 K warm perturbation has a
50 m core and a Gaussian tail of width 100 m. The positive-temperature
centroid rose to 852.68 m on main and 853.06 m with filtering. The small
centroid shift hides local differences up to 0.118 K along the rolled-up
edges. Both solutions have some left-right asymmetry. The norm of the
difference from the reflected field, relative to the field itself, is
7.54% on main and 7.38% with filtering. Check the unfiltered result before
using the larger step for fine structure.

.. figure:: ../_static/acoustic/velocity.png
   :alt: Vertical velocity and signed differences for Straka, Robert and Bryan.
   :width: 100%

   Vertical velocity at the same stops. The Straka difference extends
   across the domain, while the strongest Robert and Bryan differences
   occur near sharp gradients in the rising bubbles.

Straka's cold front reached 15.35 km in both runs. The diagnostic takes
the furthest cell center below or at 1 km with a potential temperature
departure below −1 K. Bryan's maximum updraft changed from 16.067 to
16.043 m/s. Its integrated liquid mass per meter changed from 2,146,597.8
to 2,146,595.0 kg/m. The relative total water drift was
:math:`1.77\times10^{-9}` on main and :math:`7.38\times10^{-10}` with
filtering. The comparison checks that vapor and liquid sum to total water.

.. csv-table:: Signed relative drift from each run's initial integral
   :header: "Case", "Mass on main", "Mass filtered", "Energy on main", "Energy filtered"

   Straka, 2.45e-10, 5.31e-11, 1.05e-7, 1.05e-7
   Robert, 4.96e-11, -7.90e-11, -2.27e-11, 6.08e-11
   Bryan, 5.48e-9, 5.74e-9, 1.42e-9, 1.52e-9

These are cell-area integrals of the output fields, with
:math:`E+\rho\Phi` evaluated at cell centers. The mesh test separately
checks the subcell potential-energy term in the stage correction. The
benchmark differences reflect both the larger RK3 step and the modified
spatial operator. These measurements establish agreement with
main within the reported differences. They do not measure absolute error.

Mesh and solver verification
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* The scalar kernel tests check the dry and moist pressure derivative,
  vanishing species at a cloud edge, conservative transfers and cosine waves.
* At CFL 1.2 the native mesh test exercises HLLC and LMARS with WENO5 and
  WENO-Z on four layouts. It covers two horizontal blocks in a vertical
  plane, four blocks split vertically and horizontally, four blocks in a
  3D Cartesian box and the six panels of a cubed sphere. All 16 combinations
  passed on one process and on two CPU Gloo ranks on one host. The test
  compares owned states after stage one and a complete step. It checks dry
  mass, total water and gas plus corrected potential energy. A pulse on
  panel 1 at edge index 2 must appear on panel 5 at index 5 of eight.
  For the energy exchange :math:`q=\Delta E+\Delta E_{\rm potential}`,
  the test bounds :math:`|\sum Vq|/\sum V|q|` by one FP32 epsilon
  (:math:`1.19\times10^{-7}`) in explicit runs and four with VIC. The
  explicit bound detects omission of either the pair potential difference
  or the subcell moment correction. Dry air and water have separate
  tolerances of eight and 32 epsilons because their increments are read
  back from rounded states.
* At fixed physical step a 3D box must match the unfiltered state
  exactly at CFL 0.65 and 0.7, and differ at 0.8 and 1.2. Separate
  checks use a purely vertical wave in a plane and a box. The explicit
  filter changes the wave. With either VIC scheme the change stays within
  four FP32 epsilons of each row's maximum magnitude. A horizontally
  varying control must still respond with VIC enabled.
* Three additional configurations use full VIC, diffusion, settling
  and a dye tracer together with HLLC and WENO-Z. The horizontal strip,
  Cartesian box and six-panel sphere passed on local blocks and two
  Gloo ranks. The reversed panel impulse tests tracer transfer directly.
* The coupled moist strip test uses 16 horizontal and 32 vertical cells,
  two tracers, viscosity and thermal diffusivity of 100 m²/s and a
  2 m/s fall speed. It advances 20 adaptive steps with partial and full
  VIC at CFL 1.2 and 1.8 on CPU and CUDA. All eight runs completed
  without a retry. The largest relative drift in integrated dry air,
  total water or either tracer was :math:`2.97\times10^{-8}`. The largest
  relative deviation of the uniform mixing ratio was
  :math:`6.59\times10^{-7}`. Separate tests make diffusion, constant
  terminal speed and Stokes settling each control the step.
* The filtered six-panel rest and edge-pulse tests passed on CPU and CUDA
  with all four explicit solver combinations, partial VIC with LMARS and
  WENO5, and full VIC with HLLC and WENO-Z. A moist six-panel test with
  LMARS, WENO5, full VIC, diffusion and settling also conserved dry air,
  water and two tracers within a relative tolerance of :math:`2\times10^{-6}`
  over three 1 s steps on both devices. The two-block CUDA Straka and Bryan
  runs also passed all combinations through 8 s at CFL 1.8. These are
  short integration checks. Only HLLC with WENO-Z has full-duration
  field comparisons here. The distributed mesh tests used Gloo. At commit
  ``a49593d4`` a reviewer also verified the eager Straka and Bryan runs on
  two GPU ranks over UCX against one rank. The two-host timings below
  cover JW06 only.


CUDA graphs with the filter enabled
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use a local cubed sphere on one GPU with all panels in one process.
For a deck meeting the other capture requirements, set the integration
options as follows. The 3D filter is active above CFL 0.7.

.. code-block:: yaml

   integration:
     type: rk3
     implicit-scheme: 0
     cfl: 1.2
     execution: cuda-graph
     execution-strict: true
     redo: true

The device graphs pack and unpack the panel edges. Each stage runs four
host exchanges between graphs, one for the projected packet and one per
smoothing pass. The executor retains distinct send and receive tensors for
each exchange. A changing physical step uses the device time step. After
changing the configured CFL or the filter switch, call
``block.bump_config_generation()`` before advancing.

The graph regression uses a pressure pulse crossing a panel seam and
four different time steps. It compares every owned primitive and conserved
value against eager execution after each step, checks that the filter
changes the result, and counts the exchanges. Six blocks require 18 stage
captures and 72 replays. A 24-block mesh requires 72 captures and 288
replays. Both must report zero eager stages. The EOS limiter with passive
tracers still requires eager execution.

JW06 timings with the filter enabled
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The disturbed JW06 case used six panels, 26 levels, FP32 perturbations,
HLLC and WENO5 on Quadro RTX 4000 GPUs. The two grids ran on different
GPUs on the same host. Each mode ran three times in fresh processes,
rotating the order within each trial. The table gives median wall seconds
for model time 60 to 300 s. The first 60 s included graph capture and
warm-up and were excluded from timing. All runs finished without retries.

.. csv-table:: Time to advance 240 simulated seconds
   :header: "Grid", "Main graph at 0.9 (s)", "Filtered eager at 1.8 (s)", "Filtered graph at 1.8 (s)", "Speedup over main"

   C48, 3.163, 3.026, 2.042, 1.55×
   C96, 10.661, 7.228, 6.257, 1.70×

The filtered runs took 41 timed steps and main took 82. The last column
therefore includes the effect of increasing the CFL. At the same filtered
CFL, graph replay sped up eager execution by 1.48× at C48 and 1.16× at
C96. Each filtered graph run recorded 18 captures, 936 replays including
warm-up and zero eager stages. The first trial saved every owned conserved
field at 300 s. Filtered eager and graph values were bitwise equal on
both grids. Against main at ``0a080867``, the volume-weighted RMS difference
in lowest-level pressure was 0.258 Pa at C48 and 0.079 Pa at C96. These
short runs do not establish long-time accuracy.


Two-host JW06 timings with panel overlap
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each rank used one Quadro RTX 4000 GPU and three adjacent panels, with
UCX over 1 Gb/s Ethernet between dart10 and dart11. The disturbed JW06
case used 26 levels, FP32 perturbations, HLLC, WENO5 and the acoustic
filter in eager mode at CFL 1.8. Each run warmed up for 60 simulated
seconds, then timed 41 RK3 steps over the next 240 simulated seconds.
The table gives the median of three runs, using the slower rank's time.
The order of the three two-host schedules rotated between trials.

.. csv-table:: Wall seconds and reduction relative to grouped exchange without overlap
   :header: "Grid", "One GPU", "Overlap off", "Vertical only", "Full overlap", "Time saved"

   C48, 2.409, 2.959, 2.848, 2.845, 3.8%
   C96, 6.066, 5.277, 5.124, 5.013, 5.0%
   C192, 21.444, 14.396, 14.043, 13.902, 3.4%

The vertical-only column uses an intermediate build to isolate the
effect of overlapping the vertical flux. The full and off columns use
the same binary with ``overlap_panel_exchange`` enabled and disabled.
Every run reproduced the one-GPU timestep sequence and the initial
and final owned conserved fields on each physical face bit for bit.

At C96 the two hosts reached 1.21× the throughput of one GPU, with
about 7.32 MB sent per host per step in both schedules. At C48, the
vertical sweep accounted for nearly all of the improvement and one
GPU still finished first. With the filter off and strict CUDA graph
execution at CFL 0.9, overlapping the vertical sweep reduced wall time
by 4.5% at C48 and 3.1% at C96. Timings depend on the interconnect and
the work available between posting an exchange and waiting for it.


Two-host JW06 timings with compact filter strips
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A separate test on dart10 and dart11 kept grouping and overlap on and
varied only ``aggregate_panel_messages``. This measures the combined effect
of compact strips and per-panel batching. The test used the same filtered
JW06 case and timing window as above. Each row reports three fresh pairs
with alternating execution order. Time saved compares the two-host
medians. Traffic is the mean of the two hosts' outgoing interface byte
counts per step, reported as a median across runs in decimal MB. It
includes the other exchanges and network protocol overhead.

.. csv-table:: Wall seconds and outgoing MB per host per RK3 step
   :header: "Grid", "One GPU", "Batch off", "Batch on", "Time saved", "MB off", "MB on"

   C48, 2.333, 2.904, 2.793, 3.8%, 3.831, 3.434
   C96, 6.043, 5.070, 4.905, 3.2%, 7.325, 6.693
   C192, 21.301, 13.897, 13.533, 2.6%, 14.304, 13.191

All 18 two-host trials reproduced the one-GPU timestep sequence and
initial and final owned conserved fields bit for bit. Batching reduced
elapsed time in eight of nine pairs. C48 had overlapping ranges of
2.819–2.907 s without batching and 2.755–2.836 s with batching. One
GPU still finished first there. At C96 and C192 the two hosts delivered
1.23× and 1.57× the throughput of one GPU.


Two-host JW06 timings with two filter exchanges
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On dart10 and dart11, three alternating pairs per grid used the same
binary, with face grouping, overlap and batching enabled in both runs.
Only ``reduce_filter_rounds`` varied. The workload and timing window were
the same as in the compact-strip experiment. Times are medians over
41 timed steps, taking the slower rank in each trial.

.. csv-table:: Wall seconds for 240 simulated seconds and speedup over one GPU
   :header: "Grid", "One GPU", "Four rounds", "Two rounds", "Time saved", "Speedup"

   C48, 2.288, 2.809, 2.564, 8.7%, 0.89×
   C96, 6.027, 4.895, 4.720, 3.6%, 1.28×
   C192, 21.305, 13.529, 13.499, 0.2%, 1.58×

All 18 distributed trials matched the single-GPU timestep sequence and
initial and final owned conserved fields bit for bit. All three pairs
improved at C48 and C96. At C192 the median difference was smaller than
the run-to-run variation, and one of the three pairs was slower.

A separate C48 counting run recorded 72 outgoing filter messages per
rank per RK3 step with four exchanges per stage and 36 with two. Both
sent exactly 988,416 bytes of filter data per rank. The smaller grid
benefited most from fewer synchronization points, although one GPU
still finished first at C48.

With both GPUs on dart11, the same paired experiment saved 0.4% at C48
and 0.1% at C96. C192 took 0.1% longer. These differences were within
the spread of the timings. The clearest benefit was on the two smaller
grids when messages crossed the Ethernet link.


Default cubed-sphere safeguards
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The default panel ownership and exchange order, panel flux reconciliation,
geometry and rotation kernels are unchanged. The unfiltered sphere tests
passed all nine cases, including exact rest for 100 steps with HLLC and
LMARS on CPU and CUDA at both panel interpolation orders. The existing
JW06 C48/L26 speed gate passed all nine pairs in strict CUDA graph mode
with the filter off.

A separate check compared every owned conserved component of the default
JW06 FP32 mode with main after ten 1 s RK3 steps. The results were bitwise
equal at C48/L26 with six blocks and C16/L26 with 24 blocks. Each used
strict CUDA graph replay. These checks protect the existing solver.
They do not establish a speedup for the optional three-dimensional filter.

To check for overhead when filtering is off, the default FP32 benchmark
also ran in nine alternating main and branch pairs on dart11 GPU 0. Each
process used C48/L26, ten warm-ups, 100 timed 1 s RK3 steps, and strict
CUDA graph replay. The medians were 5.9923 s on main and 5.9843 s on this
branch. The difference of 0.13% lies within the observed variation across
runs (5.895–6.017 s on main and 5.923–6.011 s on the branch).

Reproduction
------------

Use the repository build prerequisites, a compatible CUDA toolkit, and
NetCDF. The Python analysis needs PyYAML, NumPy, netCDF4 and Matplotlib.
Use fresh directories for both builds. To reproduce the reference with
identical initial conditions and stopping logic, extract main and copy
only the two example drivers into that scratch tree. Run these commands
from the checkout containing the filter.

.. code-block:: bash

   reference=$(mktemp -d)
   git archive 0a080867 | tar -x -C "$reference"
   cp examples/{straka,bryan}.cpp "$reference/examples/"
   flags=(-DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=ON -DCUDA=ON
          -DNETCDF=ON -DPNETCDF=OFF -DUCX=OFF)
   cmake -S "$reference" -B build-main "${flags[@]}" -DBUILD_TESTS=OFF
   cmake -S . -B build "${flags[@]}" -DBUILD_TESTS=ON
   cmake --build build-main --target straka.release bryan.release
   cmake --build build --target straka.release bryan.release \
       test_acoustic_filter test_acoustic_mesh.release test_riemann.release

.. code-block:: bash

   for c in straka robert bryan; do
       python docs/derivations/acoustic_cases.py --case "$c" --build build-main \
           --cfl 0.9 --output "runs/main/$c/$c.yaml"
       python docs/derivations/acoustic_cases.py --case "$c" --build build \
           --cfl 1.8 --acoustic-filter --output "runs/filtered/$c/$c.yaml"
       python docs/derivations/compare_acoustic.py --case "$c" \
           --reference runs/main/"$c"/*.00001.nc \
           --candidate runs/filtered/"$c"/*.00001.nc
   done
   python docs/derivations/plot_acoustic.py --runs runs --output docs/_static/acoustic
   python docs/derivations/check_acoustic_filter.py
   python docs/derivations/plot_acoustic_filter.py

Each run writes the deck, ``run.log``, ``run.json`` and the initial and
final snapshots together. To repeat the bypass check, run the filtered
Straka command at ``--cfl 0.9`` in a separate folder. To repeat the short
two-block tests add ``--blocks 2 --tlim 8`` and select ``--solver lmars``
or ``--solver hllc`` together with ``--recon weno5`` or ``--recon wenoz``.
The field comparison script expects one snapshot per time on a single
global grid. Use the mesh tests for distributed comparisons.

Run the native checks and, with the matching Python extension installed,
the panel regressions and default speed gate.

.. code-block:: bash

   ctest --test-dir build --output-on-failure \
       -R '^(test_acoustic_filter_.*|test_acoustic_mesh.*|test_riemann.release|test_options_pyi)$'
   python tests/test_acoustic_coupling.py
   python tests/test_acoustic_coupling.py --case tracer_walls
   python tests/test_acoustic_sphere.py
   python tests/test_acoustic_sphere.py --case graph
   python tests/test_pert_sphere.py --case rest
   python tests/bench_jw06.py --device cuda --resolution 48

The two-process CTests launch ``torchrun`` with Gloo. A distributed CUDA
deployment needs a UCX-enabled build and environment. The example builds
above intentionally exercise local CUDA and distributed CPU separately.

Implementation map
------------------

* ``src/hydro/hydro_forward.cpp`` applies the correction at the end of
  the hydro stage for tracer-free runs. With tracers,
  ``src/mesh/meshblock_advance.cpp`` applies it once both increments
  are complete. ``src/hydro/acoustic_filter.cpp`` selects the
  operator, exchanges fields, transforms velocities and adds gravity work.
* ``src/hydro/hydro.cpp`` combines the acoustic and source step limits.
  ``src/sedimentation/sed_hydro.cpp`` supplies the terminal speed bound.
* ``src/hydro/acoustic_filter.h`` implements the shared CPU and CUDA arithmetic.
  ``src/hydro/acoustic_filter.cu`` launches it on the current device stream.
* ``src/eos/ideal_moist.cpp`` supplies the species coefficients.
  ``src/riemann/riemann.cpp`` and ``src/riemann/riemann_kernels.h`` implement
  pressure departures and reference energy transport.
* ``tests/test_acoustic_filter.cpp`` checks the local algebra.
  ``tests/test_acoustic_mesh.cpp`` compares partitions and conserved budgets.
  ``tests/test_acoustic_coupling.py`` checks coupled transport and step limits.
  ``tests/test_acoustic_sphere.py`` exercises the active six-panel path.
