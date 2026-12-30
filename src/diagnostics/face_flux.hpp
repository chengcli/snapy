#pragma once

// C/C++
#include <array>
#include <cstdint>

#include "consumer.hpp"

namespace snap {

//! one interval of the face fluxes of one block, FP64, ghosts included. Rows:
//! mass, then the species (mass_species_rows)
struct FaceFluxRecord {
  std::array<torch::Tensor, 3> xfer;  //!< per area [nrows, nc3, nc2, nc1], x1-3
  torch::Tensor sed;                  //!< the settling share of xfer[0]
  torch::Tensor limiter;  //!< the EOS limiter's correction, per cell
  torch::Tensor
      limiter_amount;  //!< its volume integral per row, summed by step
  torch::Tensor u_start, u_end;  //!< the conserved totals at the two ends
  double start = 0., end = 0.;   //!< times of the ends
  double accepted_dt = 0.;       //!< the accepted steps' dt, summed
  int64_t steps = 0;             //!< and their count
};

//! The face-flux consumer, beside BudgetConsumer: the register's stored
//! accepted-step fields S_d of the mass and species rows, widened to FP64 and
//! summed as they are. S_d holds the time integral per unit area (dt and the
//! stage weights are in it), so nothing else multiplies it. The sedimentation
//! share and the limiter's per-cell correction (LimiterLedger) sum beside it.
//! Every add is elementwise, in step order, eager and after the accept.
class FaceFluxConsumer : public Consumer {
 public:
  //! ask the register for S_1..3 and the settling part, and make the block's
  //! LimiterLedger; refuses what the accounting does not cover
  void request(MeshBlockImpl* pmb);

  //! begin an interval at `time`: the totals now, zero sums
  void start(MeshBlockImpl const& block, Variables const& vars, double time);
  bool started() const { return _started; }

  void observe(MeshBlockImpl const& block, Variables const& vars,
               FluxRegister const& reg, RegisterMonitor const& mon,
               double dt) override;

  //! close the interval into record() and begin the next one
  void flush(MeshBlockImpl const& block, Variables const& vars,
             double time) override;
  FaceFluxRecord const& record() const { return _record; }

 private:
  bool _started = false;
  //! the acoustic filter posts to x<d+1> faces of zero area (a pole), which
  //! hold +inf if it moved mass there; read once per accepted step, and only
  //! on such a grid
  std::array<bool, 3> _pole = {false, false, false};
  FaceFluxRecord _sum, _record;
};

}  // namespace snap
