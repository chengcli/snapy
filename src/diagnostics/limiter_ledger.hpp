#pragma once

// C/C++
#include <array>
#include <cstdint>
#include <vector>

// torch
#include <torch/torch.h>

namespace harp {
struct IntegratorWeight;
}  // namespace harp

namespace snap {

//! The EOS limiter's in-place corrections of the stored hydro_u, per cell, for
//! the face_flux output (the block holds one only when that output is on).
//! Rows: mass, then the species (IDN, ICY..), FP64, ghosts included.
//!
//! Inside a stage each limiter call overwrites its own slot with after -
//! before, so a warm-up, a capture or a replay of the call leaves the same
//! values and nothing accumulates under capture. accept() weights and sums the
//! slots once, after the global accept and outside any graph; rollback() drops
//! them. The redo's restore limits the state the next attempt starts from: its
//! correction outlives the rejection and enters the next accepted step once,
//! with weight 1.
class LimiterLedger {
 public:
  //! the limiter calls of a stage, in order
  enum Site {
    kEntry = 0,    //!< U->W at the stage's entry (HydroImpl::forward_into)
    kCombine = 1,  //!< after the RK combine (MeshBlock::stage_combine)
    kPhase = 2,    //!< before the saturation adjustment, last stage only
  };

  //! throws unless every stage's state weights sum to one exactly
  //! (w0 == 1 - w1): the slots' weights assume it
  LimiterLedger(std::vector<harp::IntegratorWeight> const& stages, int nvar,
                std::array<int64_t, 3> const& cells);

  //! the slot takes hydro_u's rows, then after - them
  void before(Site site, int stage, torch::Tensor const& hydro_u);
  void after(Site site, int stage, torch::Tensor const& hydro_u);

  //! the same around the redo's restore, eager
  void restore_before(torch::Tensor const& hydro_u);
  void restore_after(torch::Tensor const& hydro_u);

  //! drop a rejected attempt's slots; a restore's correction stays
  void rollback();
  //! step() and amount() of the step just accepted; vol: the FP64 cell
  //! volumes; interior: the owned cells of a [nrows, nc3, nc2, nc1] tensor
  void accept(torch::Tensor const& vol,
              std::vector<torch::indexing::TensorIndex> const& interior);
  //! the accepted step's correction [nrows, nc3, nc2, nc1], in state units
  torch::Tensor const& step() const { return _step; }
  //! its volume integral over the owned cells, (nrows,), a plain FP64 sum
  torch::Tensor const& amount() const { return _amount; }

  //! move the slots to `device` now (outside capture)
  void place(torch::Device device);
  //! the slots, for the stage executor's save list
  torch::Tensor storage() const { return _slot; }
  //! a slot's weight in the step: prod w1 over the combines still to come
  double weight(Site site, int stage) const;

 private:
  int64_t index_(Site site, int stage) const;
  std::vector<double> _w1;
  std::vector<int64_t> _rows_shape;
  torch::Tensor _slot;  //!< [2 nstage + 1, nrows, cells...]
  torch::Tensor _restored, _held, _step, _amount;
};

//! u's mass and species rows, (1 + ny, ...), in FP64
torch::Tensor mass_species_rows(torch::Tensor const& u);

}  // namespace snap
