Reconstruction Module
=====================

.. module:: snapy

Fifth-order WENO
----------------

Select WENO-Z with ``wenoz`` or Jiang–Shu WENO with ``weno5``. Both need
three ghost cells. For a shock problem, apply nonlinear reconstruction to
density, velocity, pressure and species in both directions.

.. code-block:: yaml

   dynamics:
     reconstruct:
       vertical:   {type: wenoz, shock: true}
       horizontal: {type: wenoz, shock: true}

With ``shock: false``, velocity and pressure use the fifth-order linear
scheme and density and species use the selected WENO weights. On uniform
CPU and CUDA grids, WENO-Z computes the two face states together. Stretched
x1 grids and cubed-sphere radial columns use the local finite-volume
coefficients for each face.

Temperature jumps in a column with gravity
------------------------------------------

With x1 gravity on, density is reconstructed about a hydrostatic reference
that contains any jump in temperature or composition, so the limiter does not
see the jump. Carried by a wind, such a jump leaves temperature errors of
several to more than 100 K (#494). An explicit run can limit density over the
reference pressure instead:

.. code-block:: yaml

   dynamics:
     reconstruct:
       vertical: {type: weno5, scale: true, shock: true,
                  density-over-reference-pressure: true}

The key is off by default and belongs to ``vertical``. It is tested on the CPU
in FP64, with ``implicit-scheme: 0``, HLLC, RK3 and ``ideal-moist`` gas without
clouds, on Cartesian 1-D and x1-x2 grids between reflecting x1 walls. Other
configurations are refused with an error that names the setting, including every
CUDA run and the vertical implicit solve, where this form is worse than the
default. On smooth profiles its measured order of convergence is 1.84 to 2.00,
against 2.08 to 2.24 for the default, from a smaller error. A composition jump
in a drifting column keeps an error of several K. A restart file does not
record the key: the deck that resumes the run must set it again. See
``docs/derivations/494-density-over-reference-pressure.md``.

Classes
-------

ReconstructOptions
~~~~~~~~~~~~~~~~~~

.. class:: ReconstructOptions

   Reconstruction scheme configuration options.

   .. method:: interp() -> InterpOptions
               interp(value: InterpOptions) -> ReconstructOptions

      Get or set the interpolation options. For example, in Python use
      ``ReconstructOptions().interp(InterpOptions("wenoz")).shock(True)``.

   .. method:: shock() -> bool
               shock(value: bool) -> ReconstructOptions

      Apply the selected nonlinear scheme to velocity and pressure as well
      as density and species when enabled.

   .. method:: density_over_reference_pressure() -> bool
               density_over_reference_pressure(value: bool) -> ReconstructOptions

      Limit density over the hydrostatic reference pressure in the explicit x1
      sweep (off by default). Set it before the block is built.
