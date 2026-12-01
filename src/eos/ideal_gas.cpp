// kintere
#include <kintera/constants.h>

// snap
#include <snap/snap.h>

#include <snap/coord/coord_utils.hpp>
#include <snap/hydro/hydro.hpp>
#include <snap/mesh/meshblock.hpp>

#include "eos_dispatch.hpp"
#include "ideal_gas.hpp"
#include "ideal_moist.hpp"

namespace snap {

void IdealGasImpl::reset() {}

double IdealGasImpl::species_weight(int n) const { return options->weight(); }

double IdealGasImpl::species_cv_ref(int n) const {
  return gas_constant_dry() / (options->gammad() - 1.);
}

torch::Tensor IdealGasImpl::specific_heat_cv(torch::Tensor prim,
                                             torch::Tensor temp) {
  return torch::full_like(temp, species_cv_ref());
}

torch::Tensor IdealGasImpl::compute(std::string ab,
                                    std::vector<torch::Tensor> const& args) {
  torch::Tensor out;
  if (ab == "W->U'") {
    // the stored representation: totals, then rows {IDN, IPR} minus the
    // reference (as ideal-moist); totals when there is no reference
    auto w = args[0];
    auto u = args.size() > 1 ? args[1] : torch::empty_like(w);
    _prim2cons(w, u);
    phydro->sub_reference_(u);
    return u;
  } else if (ab == "U'->W") {
    // limit the stored anomalies in place (anomaly-space floors), then
    // convert the totals they stand for; `u` itself keeps anomalies
    auto u = args[0];
    auto w =
        args.size() > 1
            ? args[1]
            : torch::empty(u.sizes(), phydro->fp32()
                                          ? u.options().dtype(torch::kFloat64)
                                          : u.options());
    if (!phydro->has_reference()) {
      _cons2prim(u, w);
      return w;
    }
    apply_conserved_limiter_(u);
    _cons2prim(phydro->total_u(u), w, /*limit=*/false);
    return w;
  } else if (convert_(ab, args, &out)) {
    return out;
  } else if (ab == "W->I") {
    auto w = args[0];
    return _prim2intEng(w);
  } else if (ab == "W->T") {
    auto w = args[0];
    return w[IPR] / (w[IDN] * gas_constant_dry());
  } else if (ab == "UT->I") {
    auto w = args[0];
    auto temp = args[1];
    return _temp2intEng(w, temp);
  } else if (ab == "W->A") {
    auto w = args[0];
    return options->gammad() * torch::ones_like(w[IDN]);
  } else if (ab == "WA->L") {
    return ideal_sound_speed_(args[0], args[1]);
  } else {
    TORCH_CHECK(false, "Unknown abbreviation: ", ab);
  }
}

void IdealGasImpl::_prim2cons(torch::Tensor prim, torch::Tensor& cons) {
  apply_primitive_limiter_(prim);

  // den -> den
  cons[IDN] = prim[IDN];

  // vel -> mom
  _mom_from_vel_(prim, cons);

  // KE
  auto ke = kinetic_energy_(prim, cons.narrow(0, IVX, 3));

  // IE
  cons[IPR] = _prim2intEng(prim);
  cons[IPR] += ke;

  // `cons` holds totals (no change without a hydro reference)
  apply_conserved_limiter_(cons, /*whole_column=*/false, /*totals=*/true);
}

void IdealGasImpl::_cons2prim(torch::Tensor cons, torch::Tensor& prim,
                              bool limit) {
  if (limit)
    apply_conserved_limiter_(cons, /*whole_column=*/false, /*totals=*/true);
  auto pcoord = phydro->pmb->pcoord;

  auto gammad = options->gammad();

  // the kernel reads cons in prim's dtype and steps its rows by prim's stride
  auto c = cons;
  if (c.scalar_type() != prim.scalar_type() || c.stride(0) != prim.stride(0))
    c = torch::empty_strided(prim.sizes(), prim.strides(), prim.options())
            .copy_(cons);
  auto cth = pcoord->cosine_cell_kj.to(prim.options());

  auto iter = at::TensorIteratorConfig()
                  .resize_outputs(false)
                  .check_all_same_dtype(true)
                  .declare_static_shape(prim.sizes(), /*squash_dims=*/0)
                  .add_output(prim)
                  .add_input(c)
                  .add_owned_input(cth.unsqueeze(0).expand_as(prim))
                  .build();

  at::native::ideal_gas_cons2prim(cons.device().type(), iter, gammad);

  apply_primitive_limiter_(prim);
}

IdealMoistPerturbations IdealGasImpl::perturbations(
    torch::Tensor const& stored) const {
  TORCH_CHECK(phydro->has_reference(),
              "ideal-gas perturbations require an anomaly background");
  auto u = stored.to(torch::kFloat64);
  auto ref = phydro->u_ref_like(u);
  auto density0 = ref[0];
  auto density_delta = u[IDN];
  auto density = density0 + density_delta;
  auto momentum = u.narrow(0, IVX, 3);
  auto raised = momentum.clone();
  coord_vec_raise_(raised, phydro->pmb->pcoord->cosine_cell_kj);
  auto ke = 0.5 * (momentum * raised).sum(0) / density;
  // p = (gamma - 1) (E - KE) is linear in the energy and the reference is at
  // rest: its pressure and the increment follow without a cancellation
  double gm1 = options->gammad() - 1.;
  auto pressure0 = gm1 * ref[1];
  auto pressure_delta = gm1 * (u[IPR] - ke);
  return {density0, pressure0, density_delta.to(stored.scalar_type()),
          pressure_delta.to(stored.scalar_type())};
}

torch::Tensor IdealGasImpl::_prim2intEng(torch::Tensor prim) {
  return prim[IPR] / (options->gammad() - 1);
}

torch::Tensor IdealGasImpl::_temp2intEng(torch::Tensor cons,
                                         torch::Tensor temp) {
  return cons[IDN] * species_cv_ref() * temp;
}

}  // namespace snap
