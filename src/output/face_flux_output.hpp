#pragma once

// snap
#include <snap/diagnostics/face_flux.hpp>

#include "output_type.hpp"

namespace snap {

//! `- {type: face_flux, dt: ...}`: the accumulated face fluxes of the mass and
//! species rows (FaceFluxConsumer), one NetCDF file per block and interval,
//! <basename>.block<rank>.<fileid>.<n>.nc, every field NC_DOUBLE. The intervals
//! are the prim_stat / scalar_stat means' of an output with the same dt: they
//! begin at the first make_outputs and at every write, and the final write adds
//! none. docs/user_guide/output.rst lists the variables and attributes.
class FaceFluxOutput : public OutputType {
 public:
  explicit FaceFluxOutput(OutputOptions const& options_);

  void bind(MeshBlockImpl* pmb) override;
  void AccumulateStats(Variables const& vars, double current_time) override;
  void observe(MeshBlockImpl const* pmb, Variables const& vars,
               double dt) override;
  void write_output_file(MeshBlockImpl* pmb, Variables const& vars, double time,
                         bool final_write) override;

  //! the last written interval of this block
  FaceFluxRecord const& record() const { return _consumer.record(); }

 private:
  MeshBlockImpl* _block = nullptr;
  FaceFluxConsumer _consumer;
  int64_t _mean_samples = 0;  //!< make_outputs calls since the interval began
  double _last_time = 0.;     //!< the time of the last one
};

}  // namespace snap
