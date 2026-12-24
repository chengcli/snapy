"""Optional split settling for complete Cartesian or gnomonic x1 columns.

Use a total-state, constant-cv ideal-moist block without native sedimentation,
embedded boundaries or an x1 partition. Call once after an accepted step,
then exchange halos and refresh primitives before reading them. The normal
hydro update retains responsibility for advection by the resolved wind.
"""
import math

import torch


def _volume(a, b, radius):
    """Volume per unit bottom area, integrated on the donor shell."""
    dz = b - a
    if radius is None:
        return dz
    return dz * ((1 + (a + b) / (2 * radius)).square() + (dz / radius).square() / 12)


def _remap(faces, distance, radius):
    """Donor rows, surface then airborne receiver columns."""
    lo, hi = faces[:-1, None], faces[1:, None]
    cut = (faces[None, :] + distance).clamp(min=lo, max=hi)
    start = torch.cat((lo, cut[:, :-1]), dim=1)
    weights = _volume(start, cut, radius)
    return weights / weights.sum(1, keepdim=True)


class ColumnSettling:
    """Transport one condensate at constant downward speed in m/s.

    Methods are "semi-lagrangian" (piecewise constant, conservative overlap)
    and "substep" (donor cells with an internal Courant bound). "closed"
    retains mass at the floor; "outflow" returns the surface export.
    Construct after block placement and rebuild if its grid or device changes.
    """

    def __init__(
        self,
        block,
        species,
        speed,
        *,
        method="semi-lagrangian",
        bottom="closed",
        cfl=0.9
    ):
        if method not in ("semi-lagrangian", "substep"):
            raise ValueError("unknown settling method")
        if bottom not in ("closed", "outflow"):
            raise ValueError("unknown lower boundary")
        if not math.isfinite(speed) or speed < 0 or not 0 < cfl <= 1:
            raise ValueError("require finite downward speed >= 0 and 0 < cfl <= 1")
        buffers = dict(block.named_buffers())
        ids = buffers.get("hydro.sed.hydro_ids")
        if ids is not None and ids.numel():
            raise ValueError("disable native sedimentation before split settling")
        hydro = block.options.hydro()
        if hydro.eos().type() != "ideal-moist" or block.anomaly():
            raise ValueError("expected total-state ideal-moist hydro")
        if hydro.eos().uses_variable_cp():
            raise ValueError("settling requires constant heat capacities")
        if block.has_embedded_boundary():
            raise ValueError("cut cells require native sedimentation")
        if block.options.layout().pz() != 1:
            raise ValueError("settling requires a complete x1 column")
        coord = block.module("coord")
        kind = type(coord).__name__
        if kind not in ("Cartesian", "GnomonicEquiangle"):
            raise ValueError("unsupported settling geometry")
        thermo = block.module("hydro.eos.thermo").options
        names = list(thermo.species())
        index = names.index(species)
        if index == 0 or index not in thermo.cloud_ids():
            raise ValueError("settling species must be a condensate")
        self.row = 4 + index
        self.block = block
        self.speed, self.method, self.bottom, self.cfl = speed, method, bottom, cfl
        self.shape = buffers["hydro.D"].shape
        self.sl = tuple(block.part((0, 0, 0), False))
        _, k, j, i = self.sl
        face = coord.buffer("x1f")[i.start : i.stop + 1]
        self.faces = face - face[0]
        if not torch.isfinite(face).all() or not (self.faces.diff() > 0).all():
            raise ValueError("x1 faces must be finite and increasing")
        self.radius = float(face[0]) if kind == "GnomonicEquiangle" else None
        if self.radius is not None and self.radius <= 0:
            raise ValueError("invalid bottom radius")
        self.volume = _volume(self.faces[:-1], self.faces[1:], self.radius)
        area = (
            1.0 if self.radius is None else (1 + self.faces[:-1] / self.radius).square()
        )
        self.rate = area / self.volume
        self.max_rate = float(self.rate.max())
        self.cos = coord.buffer("cosine_cell_kj")[k, j, :]
        gravity = hydro.grav()
        g = -gravity.grav1() if gravity else 0.0
        self.phi = g * (coord.buffer("x1v")[i] - face[0])
        self.u0 = buffers["hydro.eos.u0"].view(-1, 1, 1, 1)
        eos = block.module("hydro.eos")
        self.cv = face.new_tensor([eos.species_cv_ref(s) for s in range(len(names))])
        self.cv = self.cv.view(-1, 1, 1, 1)

    def _packet(self, u):
        # Momenta are covariant. The inverse metric is needed only for KE.
        parts = torch.cat((u[:1], u[5:]))
        rho = parts.sum(0)
        velocity = u[1:4] / rho
        w, a, b = velocity.unbind()
        c = self.cos
        kinetic = 0.5 * (w * w + (a * a + b * b - 2 * c * a * b) / (1 - c * c))
        heat = u[4] - rho * kinetic - (self.u0 * parts).sum(0)
        temp = heat / (self.cv * parts).sum(0)
        s = self.row - 4
        specific = self.u0[s] + self.cv[s] * temp + kinetic + self.phi
        mass = u[self.row] * self.volume
        return torch.cat((mass[None], mass * velocity, (mass * specific)[None]))

    @torch.no_grad()
    def advance(self, hydro_u, dt):
        """Update active totals in place. Return [mass, m1, m2, m3, E]
        exported per unit bottom area over dt (not a rate). E includes the
        released potential energy, using cell centers and zero at the floor.
        """
        if not math.isfinite(dt) or dt < 0 or not math.isfinite(self.speed * dt):
            raise ValueError("require finite dt >= 0 and finite travel distance")
        if (
            hydro_u.shape != self.shape
            or hydro_u.device != self.faces.device
            or hydro_u.dtype != torch.float64
            or self.faces.dtype != torch.float64
        ):
            raise ValueError("expected matching FP64 block and hydro_u")
        # A reference can be installed by initialize() after construction.
        if self.block.anomaly():
            raise ValueError("settling requires total-state hydro_u, not departures")
        if self.block.has_embedded_boundary():
            raise ValueError("cut cells require native sedimentation")
        active = hydro_u[self.sl]
        export = active.new_zeros((5, *active.shape[1:-1]))
        distance = self.speed * dt
        if distance == 0:
            return export
        u = active.clone()
        if not torch.isfinite(u).all():
            raise ValueError("nonfinite input to settling")
        if (u[self.row] < 0).any():
            raise ValueError("negative condensate density in settling")
        if self.method == "semi-lagrangian":
            steps = 1
            weights = _remap(self.faces, distance, self.radius)
            if self.bottom == "closed":
                weights[:, 1] += weights[:, 0]
                weights[:, 0] = 0.0
        else:
            steps = max(1, math.ceil(distance * self.max_rate / self.cfl))
            fraction = (self.rate * (distance / steps)).clamp_max(1.0)
            if self.bottom == "closed":
                fraction[0] = 0.0
        for _ in range(steps):
            packet = self._packet(u)
            if self.method == "semi-lagrangian":
                dest = packet @ weights
                export += dest[..., 0]
                air = dest[..., 1:]
            else:
                # Re-evaluate mixture velocity and temperature each substep.
                outgoing = fraction * packet
                export += outgoing[..., 0]
                air = packet - outgoing
                air[..., :-1] += outgoing[..., 1:]
            delta = (air - packet) / self.volume
            u[self.row] = air[0] / self.volume
            u[1:4] += delta[1:4]
            u[4] += delta[4] - self.phi * delta[0]
        if not torch.isfinite(u).all() or not torch.isfinite(export).all():
            raise ValueError("nonfinite settling update")
        active.copy_(u)
        return export
