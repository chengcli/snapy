#include "limiter_ledger.hpp"

// harp
#include <harp/integrator/integrator.hpp>

// snap
#include <snap/snap.h>

namespace snap {

namespace {
//! out <- u's mass and species rows
void copy_rows(torch::Tensor const& out, torch::Tensor const& u) {
  out[0].copy_(u[IDN]);
  int64_t ny = u.size(0) - ICY;
  if (ny > 0) out.narrow(0, 1, ny).copy_(u.narrow(0, ICY, ny));
}

//! held <- u's rows - held, the widening before the difference
void subtract_from_rows(torch::Tensor const& held, torch::Tensor const& u) {
  auto mass = held[0];
  torch::sub_out(mass, u[IDN], mass);
  int64_t ny = u.size(0) - ICY;
  if (ny > 0) {
    auto species = held.narrow(0, 1, ny);
    torch::sub_out(species, u.narrow(0, ICY, ny), species);
  }
}
}  // namespace

torch::Tensor mass_species_rows(torch::Tensor const& u) {
  int64_t ny = std::max<int64_t>(0, u.size(0) - ICY);
  auto rows = torch::empty({1 + ny, u.size(1), u.size(2), u.size(3)},
                           u.options().dtype(torch::kFloat64));
  copy_rows(rows, u);
  return rows;
}

LimiterLedger::LimiterLedger(std::vector<harp::IntegratorWeight> const& stages,
                             int nvar, std::array<int64_t, 3> const& cells) {
  for (auto const& w : stages) {
    TORCH_CHECK(w.wght0() == 1. - w.wght1(),
                "[LimiterLedger] the state weights of a stage are ", w.wght0(),
                " and ", w.wght1(), ", which do not sum to one exactly");
    _w1.push_back(w.wght1());
  }
  _rows_shape = {1 + std::max(0, nvar - ICY), cells[0], cells[1], cells[2]};
  std::vector<int64_t> shape = {2 * static_cast<int64_t>(_w1.size()) + 1};
  shape.insert(shape.end(), _rows_shape.begin(), _rows_shape.end());
  _slot = torch::zeros(shape, torch::kFloat64);
}

int64_t LimiterLedger::index_(Site site, int stage) const {
  int n = static_cast<int>(_w1.size());
  TORCH_CHECK(stage >= 0 && stage < n, "[LimiterLedger] stage ", stage,
              " out of range [0, ", n, ")");
  return site == kPhase ? 2 * n : 2 * stage + site;
}

double LimiterLedger::weight(Site site, int stage) const {
  // a stage-entry correction still passes its own stage's combine
  double c = 1.;
  for (size_t t = stage + (site == kEntry ? 0 : 1); t < _w1.size(); ++t)
    c *= _w1[t];
  return c;
}

void LimiterLedger::place(torch::Device device) {
  if (_slot.device() != device) _slot = _slot.to(device);
}

void LimiterLedger::before(Site site, int stage, torch::Tensor const& hydro_u) {
  place(hydro_u.device());
  copy_rows(_slot[index_(site, stage)], hydro_u);
}

void LimiterLedger::after(Site site, int stage, torch::Tensor const& hydro_u) {
  subtract_from_rows(_slot[index_(site, stage)], hydro_u);
}

void LimiterLedger::restore_before(torch::Tensor const& hydro_u) {
  _held = mass_species_rows(hydro_u);
}

void LimiterLedger::restore_after(torch::Tensor const& hydro_u) {
  subtract_from_rows(_held, hydro_u);
  // several retries of one step add up, each restore's once
  _restored = _restored.defined() ? _restored + _held : _held;
  _held = torch::Tensor();
}

void LimiterLedger::rollback() { _slot.zero_(); }

void LimiterLedger::accept(
    torch::Tensor const& vol,
    std::vector<torch::indexing::TensorIndex> const& interior) {
  if (!_step.defined() || _step.device() != _slot.device())
    _step = torch::empty(_rows_shape, _slot.options());
  if (_restored.defined())
    _step.copy_(_restored);
  else
    _step.zero_();
  _restored = torch::Tensor();
  for (int s = 0; s < static_cast<int>(_w1.size()); ++s)
    for (auto site : {kEntry, kCombine})
      _step.add_(_slot[index_(site, s)], weight(site, s));
  _step.add_(_slot[index_(kPhase, static_cast<int>(_w1.size()) - 1)]);
  _amount = (_step * vol.to(_step.options())).index(interior).sum({1, 2, 3});
}

}  // namespace snap
