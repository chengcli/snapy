#include "face_flux.hpp"

// C/C++
#include <set>
#include <string>

// snap
#include <snap/snap.h>

#include <snap/hydro/flux_register.hpp>
#include <snap/mesh/meshblock.hpp>

#include "limiter_ledger.hpp"

namespace snap {

namespace {
char const* const kSettling = "sedimentation";

void check_block(MeshBlockImpl const& block) {
  TORCH_CHECK(!block.has_embedded_boundary(),
              "Output type 'face_flux' does not cover embedded boundaries: "
              "cut-cell redistribution moves mass outside the face fluxes.");
}

//! the conserved totals' rows in FP64 (a stored departure is widened before
//! its reference is added)
torch::Tensor total_rows(MeshBlockImpl const& block, Variables const& vars) {
  auto u = vars.at("hydro_u").to(torch::kFloat64, false, /*copy=*/true);
  block.phydro->add_reference_(u);
  return mass_species_rows(u);
}

//! sum += field's mass and species rows, widened
void add_rows(torch::Tensor const& sum, torch::Tensor const& field) {
  sum[0].add_(field[IDN]);
  int64_t ny = field.size(0) - ICY;
  if (ny > 0) sum.narrow(0, 1, ny).add_(field.narrow(0, ICY, ny));
}
}  // namespace

void FaceFluxConsumer::request(MeshBlockImpl* pmb) {
  _started = false;
  check_block(*pmb);
  // the integrators whose stage weights and capture points were checked
  static std::set<std::string> const covered = {"rk1", "euler", "rk2", "rk3",
                                                "rk3s4"};
  auto const& scheme = pmb->options->intg()->type();
  TORCH_CHECK(covered.count(scheme),
              "Output type 'face_flux' does not cover the integrator '", scheme,
              "'; it covers rk1 (euler), rk2, rk3 and rk3s4.");
  auto& hydro = *pmb->phydro;
  auto const& cells = *pmb->options->coord();
  TORCH_CHECK(
      !hydro.options->acoustic_filter() || (cells.nx2() > 1 && cells.nx3() > 1),
      "Output type 'face_flux' covers dynamics.acoustic-filter on 3-D "
      "grids only: in a plane or a column the filter moves mass between "
      "cells that share no face. Set dynamics.acoustic-filter: false or remove "
      "this output.");
  hydro.post_acoustic = hydro.options->acoustic_filter();
  auto& freg = pmb->phydro->flux_register();
  TORCH_CHECK(!torch::Device(pmb->options->device_str()).is_mps(),
              "Output type 'face_flux' needs FP64, which MPS does not have.");

  for (int dim = 1; dim <= 3; ++dim)
    if (freg.total(dim).defined()) freg.request_step_field(dim);
  if (freg.total(1).defined() && hydro.psed && hydro.psed->settles())
    freg.request_step_part(1, kSettling);

  if (!pmb->limiter_ledger) {  // several outputs share the block's
    int nvar = hydro.peos->nvar();
    pmb->limiter_ledger = std::make_shared<LimiterLedger>(
        pmb->pintg->stages, nvar,
        std::array<int64_t, 3>{cells.nc3(), cells.nc2(), cells.nc1()});
    // the block amount's name now, so its first post grows no captured storage
    freg.monitor().post("eos.limiter", AmountKind::floor,
                        torch::zeros({nvar}, torch::kFloat64), 0.,
                        /*in_stage=*/false);
  }
}

void FaceFluxConsumer::start(MeshBlockImpl const& block, Variables const& vars,
                             double time) {
  check_block(block);
  auto u = total_rows(block, vars);
  auto const& freg = block.phydro->flux_register();
  auto zero = [&](torch::Tensor& t) {
    if (t.defined() && t.device() == u.device())
      t.zero_();
    else
      t = torch::zeros_like(u);
  };
  auto const& coord = *block.pcoord;
  for (int d = 0; d < 3; ++d) {
    if (!freg.total(d + 1).defined()) continue;
    zero(_sum.xfer[d]);
    if (!block.phydro->post_acoustic) continue;
    auto area = d == 0   ? coord.face_area1()
                : d == 1 ? coord.face_area2()
                         : coord.face_area3();
    _pole[d] = area.to(torch::kFloat32).eq(0.).any().item<bool>();
  }
  if (freg.total(1).defined() && block.phydro->psed &&
      block.phydro->psed->settles())
    zero(_sum.sed);
  zero(_sum.limiter);
  _sum.limiter_amount = torch::zeros({u.size(0)}, u.options());
  _sum.u_start = u;
  _sum.start = time;
  _sum.accepted_dt = 0.;
  _sum.steps = 0;
  _started = true;
}

void FaceFluxConsumer::observe(MeshBlockImpl const& block,
                               Variables const& vars, FluxRegister const& reg,
                               RegisterMonitor const& mon, double dt) {
  if (!_started) return;  // the interval starts at the first make_outputs
  check_block(block);
  for (int d = 0; d < 3; ++d) {
    if (!_sum.xfer[d].defined()) continue;
    TORCH_CHECK(
        !_pole[d] || !reg.step_field(d + 1)[IDN].isinf().any().item<bool>(),
        "Output type 'face_flux': dynamics.acoustic-filter moved mass through "
        "an x",
        d + 1,
        " face of zero area (a pole), which cannot be recorded per area. This "
        "happens with a periodic boundary there; use a reflecting one, or "
        "remove this output.");
    add_rows(_sum.xfer[d], reg.step_field(d + 1));
  }
  if (_sum.sed.defined()) add_rows(_sum.sed, reg.step_part(1, kSettling));
  _sum.limiter.add_(block.limiter_ledger->step());
  _sum.limiter_amount.add_(block.limiter_ledger->amount());
  _sum.accepted_dt += dt;
  _sum.steps += 1;
}

void FaceFluxConsumer::flush(MeshBlockImpl const& block, Variables const& vars,
                             double time) {
  if (!_started) start(block, vars, time);
  std::swap(_record, _sum);
  _record.end = time;
  start(block, vars, time);
  _record.u_end = _sum.u_start;
}

}  // namespace snap
