#pragma once

#include <snap/snap.h>

namespace snap {

// Exchange r = dp/c^2, global velocity, H and Y in the primitive slots,
// followed by available mass, cell volume, potential and tracer ratios.
struct AcousticFilter {
  enum Pass { project, smooth, transfer };
  const float *w, *du, *cv, *gas, *offset;
  float *fields, *change, *mass, *next;
  const float *base;
  int nz, nx, ny, ng, nvar, pitch, layer, cells;
  float strength;
  bool horizontal_only = false;
  int ntracer = 0;
  float *ds = nullptr;
  enum Region { whole, interior, boundary, halo };
  Region region = whole;
  // Orientation of each remote panel in local L/R/B/T order.
  unsigned char peer_side[4] = {};
  bool reversed[4] = {}, periodic[2] = {};

  // The box stencil needs one horizontal neighbor on each side. The
  // interior can run while halo messages travel. Enumerate the two full
  // edge rows first, then the two side columns without their corners.
  DISPATCH_MACRO int count() const {
    if (region == halo) return 2 * (nx + ny) * nz;
    return owned_count();
  }
  DISPATCH_MACRO int owned_count() const {
    if (region == whole) return nx * ny * nz;
    int inner = (nx - 2) * (ny - 2);
    return (region == interior ? inner : nx * ny - inner) * nz;
  }

  DISPATCH_MACRO int column(int col) const {
    if (region == whole) return col;
    if (region == interior)
      return (1 + col / (nx - 2)) * nx + 1 + col % (nx - 2);
    if (col < nx) return col;
    if (col < 2 * nx) return (ny - 2) * nx + col;
    col -= 2 * nx;
    return (1 + col / 2) * nx + (col % 2) * (nx - 1);
  }

  DISPATCH_MACRO int index(int k) const {
    int col = column(k / nz);
    return (col / nx + (ny > 1 ? ng : 0)) * layer +
           (col % nx + (nx > 1 ? ng : 0)) * pitch + ng + k % nz;
  }
  DISPATCH_MACRO float &field(int v, int i) const {
    return fields[v * cells + i];
  }

  // Project the conservative increment onto dp/c^2, freezing the phase
  // partition for this derivative only. Include all energy offsets.
  DISPATCH_MACRO void prepare(int i) const {
    float C = cv[0], R = gas[0], b = offset[0];
    float drho = du[i], dC = cv[0] * drho, dR = gas[0] * drho;
    float dI = du[IPR * cells + i] - offset[0] * drho;
    float available = w[i], dry = 1.f;
    for (int s = ICY; s < nvar; ++s) {
      int k = s - ICY + 1;
      float y = w[s * cells + i], d = du[s * cells + i];
      field(s, i) = y;
      C += y * (cv[k] - cv[0]);
      R += y * (gas[k] - gas[0]);
      b += y * (offset[k] - offset[0]);
      dry -= y;
      if (y > 0.f && d < 0.f) {
        float remaining = w[i] + d / y;
        if (remaining < available) available = remaining;
      }
      drho += d;
      dC += cv[k] * d;
      dR += gas[k] * d;
      dI -= offset[k] * d;
    }
    if (dry > 0.f && du[i] < 0.f) {
      float remaining = w[i] + du[i] / dry;
      if (remaining < available) available = remaining;
    }
    field(nvar, i) = available > 0.f ? available : 0.f;
    float K = 0.f;
    for (int v = IVX; v <= IVZ; ++v) {
      float u = field(v, i);
      K += .5f * u * u;
      // Use the local contravariant velocity and covariant momentum.
      dI -= w[v * cells + i] * du[v * cells + i];
    }
    float T = w[IPR * cells + i] / (w[i] * R);
    float cpT = (C + R) * T;
    field(IPR, i) = cpT + b + K;
    float composition = nvar == ICY ? 0.f : T * (C / R * dR - dC);
    field(IDN, i) = (dI + K * drho + composition) / cpT;
  }

  // Both endpoints use the smaller volume for a conservative transfer.
  DISPATCH_MACRO float fraction(int i, int j) const {
    float vi = field(nvar + 1, i), vj = field(nvar + 1, j);
    return vi <= vj ? 1.f : vj / vi;
  }

  // Form (I + Q + Q^2 + Q^3)r by Horner's rule.
  // The final conservative transfer supplies (Q - I).
  static constexpr float mu = 9.f / 64;
  DISPATCH_MACRO int adjacent(int i, int d) const {
    int stride = d < 2 ? 1 : d < 4 ? pitch : layer;
    return i + (d % 2 == 0 ? -stride : stride);
  }
  DISPATCH_MACRO void accumulate(int i, const int *neighbors = nullptr) const {
    float sum = 0.f;
    for (int d = horizontal_only ? 2 : 0; d < 6; ++d) {
      int j = neighbors ? neighbors[d] : adjacent(i, d);
      sum += fraction(i, j) * (field(IDN, j) - field(IDN, i));
    }
    next[i] = base[i] + (field(IDN, i) + mu * sum);
  }

  // Repeat the peer's smoothing at its first owned column. All indices
  // here refer to our own packet, already reversed into local edge order.
  DISPATCH_MACRO void smooth_halo(int k) const {
    int col = k / nz, z = k % nz;
    bool x2 = col < 2 * ny;
    int n = x2 ? ny : nx;
    int side = x2 ? col / n : 2 + (col - 2 * ny) / n;
    int t = (x2 ? col : col - 2 * ny) % n;
    int tangent = x2 ? layer : pitch;
    int normal = x2 ? pitch : layer;
    int out = (side & 1) ? normal : -normal;
    int a = ng * (layer + pitch + 1) + t * tangent + z;
    if (side & 1) a += ((x2 ? nx : ny) - 1) * normal;
    int i = a + out;
    int peer = peer_side[side];
    int neighbors[6];
    neighbors[0] = z > 0 ? i - 1 : i + (periodic[0] ? nz - 1 : 0);
    neighbors[1] = z + 1 < nz ? i + 1 : i - (periodic[1] ? nz - 1 : 0);
    // Preserve the peer's x2-, x2+, x3-, x3+ summation order. Across
    // the shared edge it sees our anchor a; inward it sees layer two.
    neighbors[2 + peer] = a;
    neighbors[2 + (peer ^ 1)] = i + out;
    int along = peer < 2 ? 4 : 2;
    // At a cube vertex the next cell belongs to the third panel. It is
    // the first ghost across our perpendicular edge, never a diagonal.
    neighbors[along + reversed[side]] = (t == 0 ? a : i) - tangent;
    neighbors[along + !reversed[side]] = (t + 1 == n ? a : i) + tangent;
    accumulate(i, neighbors);
  }

  // Select a common donor after taking the weight's sign. The absolute
  // outgoing weights sum to at most 109/128 in 2D and 6*0.9*mu in 3D.
  DISPATCH_MACRO void pair(int i, int j, float weight) const {
    float delta = field(IDN, j) - field(IDN, i);
    if (weight < 0.f) {
      weight = -weight;
      delta = -delta;
    }
    int donor = delta > 0.f ? j : i;
    if (delta > field(nvar, j)) delta = field(nvar, j);
    if (delta < -field(nvar, i)) delta = -field(nvar, i);
    float f = strength * weight * delta * fraction(i, j);
    float dry = f;
    for (int s = ICY; s < nvar; ++s) {
      float amount = f * field(s, donor);
      change[s * cells + i] += amount;
      dry -= amount;
    }
    // Use the same signed dry transfer and donor at both endpoints.
    // The packet holds each provisional tracer per unit of dry air.
    for (int t = 0; t < ntracer; ++t)
      ds[t * cells + i] += dry * field(nvar + 3 + t, donor);
    for (int v = IVX; v <= IVZ; ++v)
      change[v * cells + i] += .5f * f * (field(v, i) + field(v, j));
    float h =
        nvar == ICY ? .5f * (field(IPR, i) + field(IPR, j)) : field(IPR, donor);
    float dphi = field(nvar + 2, j) - field(nvar + 2, i);
    mass[i] += f;
    change[i] += dry;
    change[IPR * cells + i] += f * (h + .5f * dphi);
  }

  DISPATCH_MACRO void exchange(int i) const {
    if (nx > 1 && ny > 1) {
      for (int d = horizontal_only ? 2 : 0; d < 6; ++d)
        pair(i, adjacent(i, d), .9f * mu);
      return;
    }
    // Four axial or diagonal points per orbit, eight for (2,1).
    // The centre coefficient is implicit in the differences.
    int stride = nx > 1 ? pitch : ny > 1 ? layer : 0;
    for (int sign = -1; sign <= 1; sign += 2) {
      int x = sign * stride;
      if (horizontal_only) {
        // Sum the plane stencil over the implicit coordinate (theta_1=0).
        pair(i, i + x, 82.f / 512);
        pair(i, i + 2 * x, 47.f / 512);
        pair(i, i + 3 * x, -30.f / 512);
        continue;
      }
      pair(i, i + sign, 30.f / 512);
      pair(i, i + x, 30.f / 512);
      pair(i, i + 2 * sign, 29.f / 512);
      pair(i, i + 2 * x, 29.f / 512);
      for (int z = -1; z <= 1; z += 2) {
        pair(i, i + x + z, 17.f / 512);
        pair(i, i + 2 * x + z, 18.f / 1024);
        pair(i, i + x + 2 * z, 18.f / 1024);
        pair(i, i + 3 * (x + z), -15.f / 512);
      }
    }
  }

  DISPATCH_MACRO void apply_owned(int k, Pass pass) const {
    int i = index(k);
    if (pass == project)
      prepare(i);
    else if (pass == smooth)
      accumulate(i);
    else
      exchange(i);
  }

  DISPATCH_MACRO void operator()(int k, Pass pass) const {
    if (region == halo)
      smooth_halo(k);
    else
      apply_owned(k, pass);
  }
};
}  // namespace snap
