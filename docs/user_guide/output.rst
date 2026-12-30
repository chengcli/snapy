Output and Postprocessing
=========================

Snapy provides flexible output options for simulation results.

Output Formats
--------------

NetCDF Output
~~~~~~~~~~~~~

The default output format is NetCDF4:

.. code-block:: python

    import snapy

    options = snapy.MeshBlockOptions.from_yaml("config.yaml")
    block = snapy.MeshBlock(options)
    vars, time = block.initialize({})

    # Generate output
    block.make_outputs(vars, time)

Output files are named::

    <basename>.out<id>.<timestamp>.nc

For example::

    simulation.out1.00001.nc
    simulation.out2.00001.nc

Reading NetCDF Output
~~~~~~~~~~~~~~~~~~~~~

Read output files using netCDF4-python:

.. code-block:: python

    from netCDF4 import Dataset
    import numpy as np

    # Open output file
    nc = Dataset("simulation.out1.00001.nc", "r")

    # Read variables
    time = nc.variables["time"][:]
    density = nc.variables["rho"][:]
    velocity = nc.variables["vel1"][:]
    pressure = nc.variables["press"][:]

    # Print dimensions
    print(f"Time steps: {len(time)}")
    print(f"Density shape: {density.shape}")

    nc.close()

NCZarr Output
~~~~~~~~~~~~~

``type: nczarr`` writes Zarr v2 stores through netCDF-C, so zarr and xarray can
read them without netCDF-C. It is a build option, off by default, and needs
netCDF-C 4.8.1 or later built with NCZarr:

.. code-block:: bash

    nc-config --version --has-nczarr   # must say yes
    cmake -B build -DNCZARR=ON

A deck that asks for ``nczarr`` in a build without it is refused at setup.

.. code-block:: yaml

    outputs:
      - type: nczarr
        variables: [prim]
        dt: 300.

Every block writes one store (a directory) per output time::

    <basename>.block<rank>.out<id>.<number>.zarr

The stores hold the variables, coordinates and attributes of the per-block
NetCDF files, in single precision by default (``precision: float64`` writes
double). ``time`` has length 1 and is always float64. The stores are never
combined: ``combine: true`` is refused. A field is stored uncompressed, in
chunks that span all of x1 and at most 256 x 256 cells in x3 and x2.
``x1_slice``, ``x2_slice`` and ``x3_slice`` work as for ``netcdf``; a block that
holds none of the selected cells writes no store.

Open a store with zarr-python or xarray. The stores carry no consolidated
metadata:

.. code-block:: python

    import xarray as xr
    import zarr

    store = "simulation.block0.out0.00000.zarr"

    group = zarr.open_group(store, mode="r")
    rho = group["rho"][0]          # (x1, x3, x2)

    ds = xr.open_dataset(store, engine="zarr", consolidated=False,
                         decode_times=False)

The absolute output path must not contain ``#``, neither in a directory nor in
the deck's file name, which gives the basename: netCDF-C opens the store through
a URL and would end the path there. Such an ``nczarr`` entry is refused at
setup, with the path in the message. Spaces and ``%`` are fine, and the other
formats accept ``#``.

``tests/test_nczarr_python.py`` checks the stores against the NetCDF output of
the same run; its header says how to run it on a machine with one GPU.

TorchScript Output
~~~~~~~~~~~~~~~~~~

For internal use, Snapy can save tensors in TorchScript format:

.. code-block:: python

    import torch

    # Save tensors
    class TensorModule(torch.nn.Module):
        def __init__(self, tensors):
            super().__init__()
            for name, tensor in tensors.items():
                self.register_buffer(name, tensor)

    module = TensorModule({"hydro_w": vars["hydro_w"]})
    scripted = torch.jit.script(module)
    scripted.save("output.pt")

    # Load tensors
    loaded = torch.jit.load("output.pt")
    hydro_w = loaded.hydro_w

ADIOS2 Output
~~~~~~~~~~~~~

With the build option ``ADIOS2=ON`` (off by default; point ``CMAKE_PREFIX_PATH``
or ``ADIOS2_ROOT`` at an ADIOS2 2.10 install built with SST and, for CUDA
builds, CUDA), an output block can write BP5 files or an SST stream:

.. code-block:: yaml

    outputs:
      - type: adios2
        variables: [prim]
        dt: 300.
        engine: BP5          # BP5 (file, default) or SST (live stream)
        precision: float32   # or float64
        engine_params: {}    # the engine's own parameters, by name

Every process writes one stream, ``<basename>.<fileid>[.r<process>].bp`` (no
suffix when the run has one process), shared by its local blocks, with the
ADIOS2 step as the time axis: each write is one step carrying ``time`` and
``file_number``, every local block Put at its global offset, and the step
committed once every local block of the process has checked in (the tail
process of an uneven decomposition included). Beside the stream the writer
puts ``<basename>.<fileid>[.r<process>].index.json`` after the first step
commits, with the process, the layout, the precision, every variable's global
shape and, per local block, its rank, local index, face and the start and
count the block wrote. The same values sit on the stream as attributes
(``layout``, ``time_axis``, ``precision``, ``process``, ``block_ranks``,
``faces``; per variable ``<name>/global_shape``; per block
``<name>/r<rank>/start`` and ``<name>/r<rank>/count``). A step of the output
is committed when every process stream has it, so a reader takes the minimum
step count over the streams. The single shared dataset of an MPI build is a
follow-up; until then readers assemble the process streams from the index
files.

Layout. Cells are one global array ``[x1, x3, x2]`` per step (``[time, x1, x3,
x2]`` across steps), each block at its global offset, with the coordinates
``x1``, ``x2``, ``x3`` written once per block. On the cubed sphere every global
array carries a face axis, ``[x1, face, x3, x2]``, with each panel's block at
``(x1, face, x3, x2)``; ``x2`` and ``x3`` are then the panel-local angles, the
same on every face, and ``lon`` and ``lat`` are written once as ``[face, x3,
x2]`` arrays. The 3 x 2 panel mosaic of the combined NetCDF and PNetCDF files
is not used by the ADIOS2 output. Refused at setup, by name: ``include_ghost_zones``
(the ghost rows of neighbouring blocks would overlap in the global array), an
``engine`` other than ``BP5`` or ``SST``, and, on the cubed sphere, the
horizontal face grids (``x2`` and ``x3`` face axes) until a per-panel face axis
is designed. ``precision: float64`` writes every variable, the coordinates
included, as float64; the default is float32; ``time`` is always float64.

Device-resident fields. The sink takes the fields where the model holds them:
on a CUDA run with an ADIOS2 built with CUDA every field is Put from device
memory (no host copy); with an ADIOS2 built without CUDA the sink copies the
field to the host first. Nothing in the deck selects this. ADIOS2 copies a
device buffer on the CUDA default stream, which does not wait for torch's
streams, so the sink synchronizes the device before each device Put; a
``StatsLevel: "0"`` case in ``tests/test_adios2_sst.cpp`` guards that
ordering (with the default statistics ADIOS2's own min/max pass happens to
synchronize the device as well, which would hide a missing wait).

Restart. A BP5 stream appends on a restart. The writer numbers every record
it emits (``file_number``) and the restart file restores that counter, so the
store keeps exactly the first ``file_number`` records and the run appends
after them: records written past the last restart dump by the run that died
are overwritten by the replay, as the NetCDF file numbering overwrites them. A
store with fewer steps than the restart counter is refused by name. SST is a
live stream and always starts fresh.

SST. The stream is opened with ``RendezvousReaderCount 0``, ``QueueLimit 3``,
``QueueFullPolicy Discard``, ``ReserveQueueLimit 1`` and ``MarshalMethod BP5``
(``engine_params`` overrides any of them): the model never waits for a reader,
a reader may attach late, and a slow reader cannot stall the model (it loses
steps instead). The queue holds at most three steps of the output payload per
process stream. A reader that attaches while the stream is open is admitted
by the writer inside its next output step (SST services late registrations in
``EndStep``), so it joins at the next output, at the earliest with the newest
kept step; a reader that must see the first step asks for it with
``engine_params: {RendezvousReaderCount: "1"}``, which holds the first output
until a reader is attached. With a reader attached, the step that would
overfill the queue is the one dropped (ADIOS2 discards the newest step then,
the oldest when no reader is attached); closing the stream delivers the
queued steps to an attached reader first. A reader that dies without closing
(killed) leaves the writer to finish on its own. ``tests/test_adios2_sst.cpp``
holds one test per promise, with a C++ reader in a child process linked to
the same ADIOS2 as the writer (SST serves one control manager per process, so
the reader cannot share the writer's process): no reader; a rendezvous reader
from ``engine_params`` receiving every step bitwise; a late reader joining at
the next step; a slow reader losing steps while the writer never waits; the
reader killed mid-stream; and, on a CUDA build, a field produced on a
non-default torch stream read back bitwise from BP5.

Reading. ``examples/adios2_reader.py`` assembles a BP5 output from its process
streams and ``examples/adios2_sst_reader.py`` follows a running SST output;
both use the adios2 Python bindings:

.. code-block:: python

    import sys; sys.path.insert(0, "examples")
    from adios2_reader import Run

    run = Run("out", "simulation", "out1")
    print(run.steps, run.variables())
    rho = run.read("rho")        # [x1, x3, x2] or [x1, face, x3, x2]
    lon = run.read("lon")        # [face, x3, x2] on the cubed sphere

.. code-block:: bash

    python examples/adios2_reader.py out simulation out1 rho
    python examples/adios2_sst_reader.py out simulation out1 --timeout 60

The SST reader must use the adios2 Python bindings of the ADIOS2 version the
writer links: BP5 files read across versions, an SST stream does not.

Accumulated Face Fluxes
~~~~~~~~~~~~~~~~~~~~~~~

``type: face_flux`` accumulates what the solver carried through every cell face,
for the mass and each species, so that the budget of any set of cells can be
closed from the files alone:

.. code-block:: yaml

    outputs:
      - type: face_flux
        dt: 3600.

It takes ``type``, ``dt`` and ``combine: false`` and refuses every other key.
Each block writes one NetCDF file per interval,
``<basename>.block<rank>.<fileid>.<n>.nc``, never combined, with every field in
float64. ``<row>`` is ``rho`` or a species, named as the other NetCDF outputs
name it.

.. list-table::
   :header-rows: 1

   * - Variable
     - Dimensions
     - Units
     - Content
   * - ``xfer1_<row>``, ``xfer2_<row>``, ``xfer3_<row>``
     - ``(x3, x2, x1f)``, ``(x3, x2f, x1)``, ``(x3f, x2, x1)``
     - kg m\ :sup:`-2`
     - transport through the faces in the interval, per unit area, positive
       toward +x of the block
   * - ``sed1_<row>``
     - ``(x3, x2, x1f)``
     - kg m\ :sup:`-2`
     - the part of ``xfer1_<row>`` due to settling, already inside it; only
       with sedimentation
   * - ``eoscorr_<row>``
     - ``(x3, x2, x1)``
     - kg m\ :sup:`-3`
     - what the EOS limiter added to the cell
   * - ``u_start_<row>``, ``u_end_<row>``
     - ``(x3, x2, x1)``
     - kg m\ :sup:`-3`
     - the density at the two ends of the interval
   * - ``area1``, ``area2``, ``area3``, ``vol``
     - as ``xfer1`` to ``xfer3``; cells
     - m\ :sup:`2`, m\ :sup:`3`
     - the solver's face areas and cell volumes
   * - ``owner2``, ``owner3``
     - ``(x2f)``, ``(x3f)``
     -
     - 1 where this block holds the canonical copy of the faces, 0 where the
       block across does
   * - ``peer_rank``, ``peer_panel``, ``peer_side``, ``reversed``,
       ``opposite``, ``sign``
     - ``(side)``
     -
     - the block across each side, in the order x2 lower, x2 upper, x3 lower,
       x3 upper

With species rows, ``rho`` is the conserved density row: the dry air. The total
mass is ``rho`` plus the species. For a set of cells,

.. code-block:: text

    sum vol (u_end - u_start) = - sum outward area xfer + sum vol eoscorr

over its cells and its boundary faces, with ``outward`` +1 on a cell's upper
face and -1 on its lower one. The residual is round-off;
``docs/derivations/face-flux-budget.md`` bounds it, for one output interval,
for an FP64 and for an FP32 state. Exception: where a species has almost left
the box but remains lower in the column, the rounding of the implicit
correction's species prefix sum can dominate the residual and exceed this bound.
For settled rain with 60 s steps it reached tens of times the bound, which is an
example and not a limit. This is round-off, not a missing transfer. With
``implicit-precision: float32`` on an
FP64 state it is the round-off of that FP32 solve. Measured, relative to the
mass in the box: 5e-12 to 5e-11 with 1 s steps in our tests, and in review runs
1.7e-11 with 1 s steps, 1.0e-12 to 3.4e-11 with 5 s steps and 1.5e-9 with 10 s
steps. The step alone does not set the size. These are measured values, not an
upper limit. The default, ``auto``, solves in FP64 there.

**What xfer contains.** ``xfer1`` is the full x1 transfer, settling included, so
a budget closes from ``xfer1`` alone. ``sed1`` is the part of ``xfer1`` due to
settling. It is already inside and must not be added again; ``xfer1 - sed1`` is
the rest. The terms, each only where its process is on:

* the advective flux, after the positivity limiter: every row, ``xfer1`` to
  ``xfer3``;
* the acoustic filter's exchange on a 3-D grid: every row, ``xfer1`` to
  ``xfer3``, but not ``xfer1`` with the vertical implicit correction, where the
  filter acts in x2 and x3 only. On a face of zero area, as at a pole, this
  part is zero. If the filter moves mass through such a face, as with a periodic
  x2 boundary there, the run stops with an error;
* the vertical implicit correction: every row, ``xfer1``;
* settling: the rows of the settling species, ``xfer1``. It moves no dry air, so
  ``sed1_rho`` is zero.

**Precision.** The attributes ``precision`` and ``implicit_precision`` name the
precision of the state, of the step fields and of the vertical implicit solve.
``implicit_precision`` is one of

* ``none``: no vertical implicit correction;
* ``float64``: every column is solved in FP64;
* ``float32, failed columns float64``: every column is solved in FP32, and a
  column whose FP32 solve fails (a singular matrix, or an input or a result that
  is not finite) is solved again in FP64. This is the default for an FP32 solve;
* ``float32``: every column is solved in FP32 and none again, with
  ``implicit-fallback-fp64: false``.

With an FP32 state
(``dynamics.perturbation`` and ``precision: float32``) the stages of a step are
summed in FP32, and only the sum over the steps is FP64.

**Shared faces.** Two blocks that share a face both store it. Take it once, from
the block whose ``owner`` is 1. Across side ``s`` the value here is ``sign[s]``
times the value on side ``peer_side[s]`` of block ``peer_rank[s]``, with the
index along the edge reversed when ``reversed[s]`` is 1. On the cubed sphere an
x3 face can meet an x2 face. ``tests/face_flux_oracle.py`` is a complete reader
that does this without snapy. Blocks split in x1 both store the face between
them too. There is no ``owner1``: the two copies are equal, so count that face
once.

The two copies are equal bit for bit, with one exception. On a spherical-polar
grid the ghost cell widths across the periodic x3 wrap are rounded apart from
the owner's. After an EOS limiter repair near the wrap the two copies can then
differ by round-off, in any row: a few 1e-15 of the row's largest flux in the
runs so far, which is many units in the last place where the flux itself is
close to zero.

**Interval.** The attributes ``interval_start``, ``interval_end``,
``accepted_dt_sum`` and ``accepted_steps`` describe it. It begins at the first
``make_outputs`` call and at each write, like the ``prim_stat`` and
``scalar_stat`` means of an output with the same ``dt``. As for the means, a
partial last interval is not written, and a restart begins a new interval at its
first ``make_outputs`` call. The means weight each sample by the time since the
previous ``make_outputs`` call, so they weight every accepted step only when the
run loop calls ``make_outputs`` after each one. ``mean_samples`` is the number of
samples in the interval; it then equals ``accepted_steps``. The fluxes include
every accepted step either way.

**Not recorded:** forcing, the saturation adjustment, chemistry (with the
limiter call inside it), passive scalars, and changes made to the state outside
snapy. With those active the budget is off by what they did.

**Acoustic filter.** With ``dynamics.acoustic-filter`` on a 3-D grid, ``xfer``
contains the mass and species the filter exchanges between neighbouring cells.
In a plane or a column the filter also moves mass between cells that share no
face, and the output refuses to run with it.

**Memory.** The output roughly doubles the GPU memory held between steps: from
2,486 to 5,149 MiB for six FP64 blocks of 40 x 96 x 96 cells with three species.
Without the output nothing is added.

**Refused at setup:** embedded boundaries (at the first ``make_outputs``),
``dynamics.acoustic-filter`` in a plane or a column (set it to ``false`` or
remove the output), integrators other than ``rk1``, ``rk2``, ``rk3`` and
``rk3s4``, and a device without float64.


Output Variables
----------------

Standard Variables
~~~~~~~~~~~~~~~~~~

Snapy outputs these standard hydrodynamic variables:

* ``rho``: Density (kg/m³)
* ``vel1``: Velocity in x1 direction (m/s)
* ``vel2``: Velocity in x2 direction (m/s)
* ``vel3``: Velocity in x3 direction (m/s)
* ``press``: Pressure (Pa)
* ``temp``: Temperature (K, if applicable)

Primitive Statistics
~~~~~~~~~~~~~~~~~~~~

Use ``prim_stat`` to output time-weighted hydro primitive statistics over each
output interval:

.. code-block:: yaml

    outputs:
      - type: netcdf
        variables: [prim_stat]
        dt: 300.

This writes mean and population standard deviation fields such as
``rho_mean``, ``rho_std``, ``press_mean``, ``press_std``, ``vel1_mean``,
``vel2_mean``, ``vel3_mean``, ``vel1_std``, ``vel2_std``, and ``vel3_std``.

Use ``scalar_stat`` to output time-weighted scalar primitive statistics over
the same cadence. Scalar statistic names follow the scalar primitive names, for
example ``r_tracer_a_mean`` and ``r_tracer_a_std``.

Slice Output
~~~~~~~~~~~~

Set a list of coordinates on a NetCDF output to stack selected planes in one
file. Even a single coordinate uses list syntax:

.. code-block:: yaml

    outputs:
      - type: netcdf
        variables: [prim]
        x1_slice: [75000., 150000., 225000.]
        dt: 300.
      - type: netcdf
        variables: [prim]
        x3_slice: [0.0]
        dt: 300.

Coordinates must be strictly increasing and inside the lower-inclusive,
upper-exclusive global bounds. Each coordinate selects its containing cell;
the output coordinate is that cell's center, without interpolation. Lists on
multiple axes select their Cartesian product. An empty list disables slicing.
A slice cannot be combined with a sum on the same axis. Blocks with no selected
cells are omitted; block combining assembles the lists in coordinate order.
Face-staggered variables along a sliced axis sample the selected cells' lower
faces, recorded separately in the face coordinate. No intervening cells or
faces are written. Slice lists work with ``type: netcdf`` and, per block, with
``type: nczarr``; the collective ``pnetcdf`` writer does not support them.

Slice implementation choices
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Athena++ accepts one coordinate per axis. Its ``SliceOutputData`` selects the
containing cell and copies it into a smaller ``AthenaArray``. The HDF5 writer
counts participating mesh blocks, gathers those counts across MPI ranks, and
packs the selected data into output buffers. See the upstream
`output transforms <https://github.com/PrincetonUniversity/athena-public-version/blob/master/src/outputs/outputs.cpp>`_
and `HDF5 writer <https://github.com/PrincetonUniversity/athena-public-version/blob/master/src/outputs/athena_hdf5.cpp>`_.

.. list-table:: Strategies for several planes
   :header-rows: 1
   :widths: 25 35 40

   * - Strategy
     - Advantage
     - Cost
   * - Separate output per plane
     - Reuses single-plane output directly.
     - Produces separate files and repeats diagnostic loading.
   * - Gather lists in the output transform (implemented)
     - Keeps selection together and reuses the existing writer. Multiple axes
       compose naturally; unequal block contributions have explicit offsets.
     - Allocates a selected array for each sliced axis, then packs it again
       for NetCDF output.
   * - Gather directly into the writer buffer
     - Eliminates the intermediate selected arrays.
     - Moves selection into each writer and complicates sums, reduced fields,
       face coordinates, and non-NetCDF formats.
   * - Select on the tensor's device before copying to CPU
     - Transfers only requested cells from GPU to host.
     - Requires changes across field/diagnostic loaders and handling of their
       different axis layouts. Arbitrary index lists still require gathering.

The implemented approach is the smallest extension of the existing transform
pipeline. It does not eliminate the full-field CPU copy already performed by
Snapy's tensor-to-AthenaArray adapters. Direct writer packing reduces CPU
copies; selecting before the device-to-host transfer is the more substantial
GPU optimization. These are architectural comparisons, not benchmark results.

Double-Precision Output
~~~~~~~~~~~~~~~~~~~~~~~

NetCDF output is single precision by default. Set ``double_precision`` on an
output block to write ``NC_DOUBLE`` instead:

.. code-block:: yaml

    outputs:
      - type: netcdf
        variables: [prim]
        double_precision: true
        dt: 300.

Only the ``netcdf`` writer implements it; a ``pnetcdf`` block with
``double_precision: true`` is refused at construction.

Tracer Species
~~~~~~~~~~~~~~

For simulations with tracer species:

* ``species_<name>``: Mass or mole fraction of species

Derived Quantities
~~~~~~~~~~~~~~~~~~

You can compute derived quantities in postprocessing:

.. code-block:: python

    from netCDF4 import Dataset
    import numpy as np

    nc = Dataset("simulation.out1.00001.nc", "r")

    # Read primitive variables
    rho = nc.variables["rho"][:]
    vel1 = nc.variables["vel1"][:]
    vel2 = nc.variables["vel2"][:]
    vel3 = nc.variables["vel3"][:]
    press = nc.variables["press"][:]

    # Compute kinetic energy
    ke = 0.5 * rho * (vel1**2 + vel2**2 + vel3**2)

    # Compute Mach number (gamma = 1.4)
    gamma = 1.4
    sound_speed = np.sqrt(gamma * press / rho)
    velocity_mag = np.sqrt(vel1**2 + vel2**2 + vel3**2)
    mach = velocity_mag / sound_speed

    # Compute vorticity (2D example)
    dvdx = np.gradient(vel2, axis=2)
    dudy = np.gradient(vel1, axis=1)
    vorticity = dvdx - dudy

    nc.close()

Combining Output Files
----------------------

Use pd-combine Utility
~~~~~~~~~~~~~~~~~~~~~~

Combine time series and multiple output streams:

.. code-block:: bash

    # Combine output streams 1, 2, 3
    pd-combine 1,2,3

    # Combine with custom name
    pd-combine 1,2,3 -o results

    # Combine in a specific directory
    pd-combine 1,2,3 -d output/

Python API
~~~~~~~~~~

.. code-block:: python

    from snapy.api.pd_combine import CombineTimeseries, CombineFields

    # Combine time series for a field
    stamps = ["00001", "00002", "00003", "00004", "00005"]
    CombineTimeseries("simulation", "out1", stamps, path="./output")

    # Combine multiple fields
    CombineFields("simulation", "1,2,3", "combined", path="./output")

Inspecting Output Files
-----------------------

Use pd-inspect Utility
~~~~~~~~~~~~~~~~~~~~~~

Inspect TorchScript .pt files:

.. code-block:: bash

    # Inspect a single file
    pd-inspect output.pt

    # Inspect all files in a tar archive
    pd-inspect archive.tar.gz

    # Inspect multiple files
    pd-inspect output1.pt output2.pt output3.pt

Python API
~~~~~~~~~~

.. code-block:: python

    from snapy.api.pd_inspect import inspect_pt_file

    # Inspect file
    inspect_pt_file("output.pt")

Visualization
-------------

Using Matplotlib
~~~~~~~~~~~~~~~~

Basic 2D visualization:

.. code-block:: python

    from netCDF4 import Dataset
    import matplotlib.pyplot as plt
    import numpy as np

    # Read data
    nc = Dataset("simulation.out1.00001.nc", "r")
    time = nc.variables["time"][:]
    density = nc.variables["rho"][:]
    nc.close()

    # Plot snapshot at last time step
    plt.figure(figsize=(10, 8))
    plt.imshow(density[-1, :, :, 0], origin="lower", aspect="auto")
    plt.colorbar(label="Density (kg/m³)")
    plt.xlabel("x2")
    plt.ylabel("x3")
    plt.title(f"Density at t = {time[-1]:.3f} s")
    plt.savefig("density_snapshot.png", dpi=150)

Time Series Animation
~~~~~~~~~~~~~~~~~~~~~

Create animation of time evolution:

.. code-block:: python

    from netCDF4 import Dataset
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation
    import numpy as np

    # Read data
    nc = Dataset("simulation.out1.nc", "r")
    time = nc.variables["time"][:]
    density = nc.variables["rho"][:]

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))

    # Initial frame
    im = ax.imshow(density[0, :, :, 0], origin="lower", aspect="auto",
                   vmin=density.min(), vmax=density.max())
    plt.colorbar(im, ax=ax, label="Density (kg/m³)")
    title = ax.set_title(f"t = {time[0]:.3f} s")

    def update(frame):
        im.set_data(density[frame, :, :, 0])
        title.set_text(f"t = {time[frame]:.3f} s")
        return [im, title]

    anim = animation.FuncAnimation(fig, update, frames=len(time),
                                  interval=50, blit=True)
    anim.save("density_evolution.mp4", fps=20, dpi=150)

    nc.close()

Using ParaView
~~~~~~~~~~~~~~

For 3D visualization, use ParaView:

1. Open NetCDF file in ParaView
2. Select the appropriate reader (NetCDF files generic reader)
3. Apply filters and visualizations as needed

Export formats compatible with ParaView:

.. code-block:: yaml

    output:
      format: netcdf
      variables: [density, velocity, pressure]

Data Analysis
-------------

Time-Averaged Statistics
~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    from netCDF4 import Dataset
    import numpy as np

    nc = Dataset("simulation.out1.nc", "r")
    density = nc.variables["rho"][:]

    # Time-averaged density
    rho_mean = np.mean(density, axis=0)

    # RMS fluctuations
    rho_fluct = density - rho_mean[np.newaxis, :, :, :]
    rho_rms = np.sqrt(np.mean(rho_fluct**2, axis=0))

    nc.close()

Spatial Statistics
~~~~~~~~~~~~~~~~~~

.. code-block:: python

    # Horizontal average
    rho_horz_mean = np.mean(density, axis=(2, 3))

    # Vertical profile
    rho_vert_profile = np.mean(density, axis=(0, 2, 3))

Power Spectra
~~~~~~~~~~~~~

.. code-block:: python

    import numpy as np
    from scipy import fft

    # 2D power spectrum
    rho_2d = density[-1, :, :, 0]

    # FFT
    rho_fft = fft.fft2(rho_2d)
    power = np.abs(rho_fft)**2

    # Radially averaged spectrum
    ny, nx = rho_2d.shape
    ky = fft.fftfreq(ny)
    kx = fft.fftfreq(nx)
    kx, ky = np.meshgrid(kx, ky)
    k = np.sqrt(kx**2 + ky**2)

    # Bin by wavenumber
    k_bins = np.linspace(0, k.max(), 50)
    power_spectrum = np.zeros(len(k_bins) - 1)

    for i in range(len(k_bins) - 1):
        mask = (k >= k_bins[i]) & (k < k_bins[i+1])
        power_spectrum[i] = np.mean(power[mask])

Custom Output Functions
-----------------------

Register custom output:

.. code-block:: python

    import snapy
    import torch

    def custom_output(vars):
        """Return custom derived quantities."""
        # Extract variables
        rho = vars["hydro_w"][snapy.kIDN, :, :, :]
        vel1 = vars["hydro_w"][snapy.kIV1, :, :, :]
        vel2 = vars["hydro_w"][snapy.kIV2, :, :, :]
        vel3 = vars["hydro_w"][snapy.kIV3, :, :, :]
        press = vars["hydro_w"][snapy.kIPR, :, :, :]

        # Compute derived quantities
        ke = 0.5 * rho * (vel1**2 + vel2**2 + vel3**2)
        gamma = 1.4
        ie = press / (gamma - 1.0)
        total_energy = ke + ie

        return {
            "kinetic_energy": ke,
            "internal_energy": ie,
            "total_energy": total_energy,
        }

    # Register callback
    block.set_user_output_func(custom_output)
