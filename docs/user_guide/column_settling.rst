Split column settling
=====================

For a prescribed, constant downward particle speed, a Python driver can
advance just the fall relative to the gas after each accepted hydro step.
The resolved wind continues to advect all species in the usual hydro solve.
Omit the native ``sedimentation`` section from the input deck. The split
operator rejects blocks with native particles to avoid applying the fall twice.
Use it for falls longer than one layer per step or for surface export.
Even a native particle list with zero gravity must be omitted.

After mesh initialization, construct an operator for each block. Replace
``rain`` with the exact name of a condensate in the thermodynamic deck.

.. code-block:: python

   from snapy.sedimentation import ColumnSettling

   fall = [ColumnSettling(block, "rain", speed=5.8,
                          method="semi-lagrangian", bottom="outflow")
           for block in mesh.blocks]

   # Inside the time loop, once all RK stages have passed the redo check:
   exports = [op.advance(v["hydro_u"], dt) for op, v in zip(fall, state)]
   mesh.exchange_ghost_zones([{"hydro_u": v["hydro_u"]} for v in state])
   for block, v in zip(mesh.blocks, state):
       eos = block.module("hydro.eos")
       v["hydro_w"].copy_(eos.compute("U->W", (v["hydro_u"],)))

Use the accepted interval in seconds. The speed is a positive downward
magnitude in m/s, unlike the signed native velocity. Refresh any physical
boundary data and derived caches required by your driver. The operator
changes only active cells of ``hydro_u`` and does not register native RK
fluxes, call chemistry or adjust the dynamics timestep.
When comparing with flux-register budgets, account for the redistribution
and surface exports separately. Negative condensate densities, including
round-off negatives, raise an error. Use the EOS limiter if needed.

* ``semi-lagrangian`` translates the receiver edges back into donor space
  and integrates piecewise constant donor densities. Each packet carries
  condensate mass, three covariant momenta and energy. The overlap matrix
  uses O(N²) storage for N layers. It permits crossing multiple layers.
* ``substep`` uses first-order donor fluxes and enough equal substeps to
  bound speed times substep times lower-face area divided by volume by
  ``cfl`` (default 0.9). The gas velocity and temperature are recomputed
  from the current mixture at each substep. Only settling is subcycled.
  On a sphere this lower-face approximation differs from the exact shell
  overlap at first order in layer thickness divided by radius.

Both methods assume zero top inflow. The default ``closed`` floor retains
material in the bottom cell. With ``outflow``, use the returned five rows
as integrated exports per unit bottom area, in order of mass, three
momenta and energy. Divide by the elapsed time to obtain rates. Energy
includes species reference energy, sensible internal energy, kinetic
energy and cell-center potential relative to the bottom. Released potential
energy is deposited in the receiving cell or exported at the floor.
Use this same convention for budgets. It omits higher-order corrections
to the potential used by some hydro discretizations. For a fall across
several layers the remap deposits the heat at the destination. Choose
``substep`` to distribute the heating along the path.

Use total-state ideal-moist columns with constant heat capacities,
fixed gravity, no cut cells, no vertical decomposition or periodic x1,
and Cartesian or gnomonic equiangular geometry. The stored ``hydro_u``
and grid must be FP64 even if the flux precision is FP32.
Recreate operators after moving a block or
changing the grid. This path is intended for eager drivers, with local
CPU validation. Use native settling for Stokes speeds or embedded geometry.
A large fall Courant number can still bias residence times and evaporation
when species are created or destroyed between calls. Test convergence of
the coupled solution separately.
