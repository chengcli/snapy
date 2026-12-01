#pragma once

// snap
#include "equation_of_state.hpp"

namespace snap {

struct IdealMoistPerturbations;

class IdealGasImpl final : public torch::nn::Cloneable<IdealGasImpl>,
                           public EquationOfStateImpl {
 public:
  // Constructor to initialize the layers
  IdealGasImpl() = default;
  explicit IdealGasImpl(EquationOfStateOptions const& options_,
                        torch::nn::Module* p = nullptr)
      : EquationOfStateImpl(options_, p) {
    reset();
  }
  void reset() override;
  using EquationOfStateImpl::forward;

  int nvar() const override { return 5; }
  double species_weight(int n = 0) const override;
  double species_cv_ref(int n = 0) const override;
  torch::Tensor specific_heat_cv(torch::Tensor prim,
                                 torch::Tensor temp) override;

  //! \brief Implementation of ideal gas equation of state.
  torch::Tensor compute(std::string ab,
                        std::vector<torch::Tensor> const& args) override;

  //! Read a full-block stored state without limiting or rewriting it, as
  //! IdealMoistImpl::perturbations: the reference's density and pressure and
  //! the stored anomalies' increments on them. Reference arithmetic is FP64;
  //! the deltas return in the stored dtype.
  IdealMoistPerturbations perturbations(torch::Tensor const& stored) const;

 private:
  //! \brief Convert primitive variables to conserved variables.
  /*
   * \param[in] prim  primitive variables
   * \param[out] out  conserved variables
   */
  void _prim2cons(torch::Tensor prim, torch::Tensor& out) override;

  //! \brief Convert conserved variables to primitive variables.
  /*
   * \param[in] cons  conserved variables
   * \param[ou] out   primitive variables
   */
  void _cons2prim(torch::Tensor cons, torch::Tensor& out) override {
    _cons2prim(cons, out, /*limit=*/true);
  }
  //! `cons` holds totals; `limit` false skips the conserved limiter (the
  //! anomaly key "U'->W" has already limited the stored anomalies)
  void _cons2prim(torch::Tensor cons, torch::Tensor& out, bool limit);

  //! \brief calculate internal energy
  /*
   * \param[in] prim  primitive variables
   * \return          internal energy
   */
  torch::Tensor _prim2intEng(torch::Tensor prim);

  //! \brief Convert temperature to kinetic energy.
  /*
   * \param[in] cons    conserved variables
   * \param[in] temp    temperature
   * \return            internal energy
   */
  torch::Tensor _temp2intEng(torch::Tensor cons, torch::Tensor temp);
};
TORCH_MODULE(IdealGas);

}  // namespace snap
