// The face_flux output: the per-block NetCDF file of one interval.

// C/C++
#include <cmath>
#include <cstdio>
#include <set>
#include <sstream>

// snap
#include <snap/layout/exchange.hpp>
#include <snap/mesh/meshblock.hpp>

#include "face_flux_output.hpp"
#include "netcdf_check.hpp"
#include "output_utils.hpp"
#include "writer_core.hpp"

namespace snap {

#ifdef NETCDFOUTPUT
namespace {

//! row names: rho, then the species as the gridded outputs name them
std::vector<std::string> row_names(MeshBlockImpl* pmb, int64_t nrows) {
  std::vector<std::string> names = {"rho"};
  if (nrows == 1) return names;
  std::stringstream species(get_hydro_names(pmb));
  for (std::string s; std::getline(species, s, ';');)
    names.push_back(sanitize_netcdf_name(s));
  TORCH_CHECK(static_cast<int64_t>(names.size()) == nrows,
              "Output type 'face_flux': ", names.size(), " row names for ",
              nrows, " rows");
  return names;
}

//! the dtype of the vertical implicit solve, "none" without one
std::string implicit_precision(MeshBlockImpl* pmb) {
  auto const& hydro = *pmb->phydro;
  if (!hydro.picorr) return "none";
  auto const& row = pmb->policy.row(Quantity::kImplicit);
  if (row.compute == torch::kFloat64) return "float64";
  bool retries =
      row.compute != row.storage && hydro.options->icorr()->fallback_fp64();
  return retries ? "float32, failed columns float64" : "float32";
}

//! one file: define everything, then put, every call checked
class FaceFluxFile {
 public:
  explicit FaceFluxFile(std::string const& name) : name_(name) {
    SNAP_NETCDF_CHECK(nc_create(name.c_str(), NC_NETCDF4, &file_.id), name);
  }

  int dim(std::string const& name, size_t n) {
    int id;
    SNAP_NETCDF_CHECK(nc_def_dim(file_.id, name.c_str(), n, &id),
                      name_ + ", dimension '" + name + "'");
    return id;
  }

  //! defines a variable now; its values (moved to the host) wait for write()
  int var(std::string const& name, std::vector<int> const& dims,
          torch::Tensor const& values, std::string const& units,
          std::string const& long_name) {
    auto t = values.cpu().contiguous();
    nc_type type = t.scalar_type() == torch::kInt8    ? NC_BYTE
                   : t.scalar_type() == torch::kInt32 ? NC_INT
                                                      : NC_DOUBLE;
    int id;
    SNAP_NETCDF_CHECK(
        nc_def_var(file_.id, name.c_str(), type, dims.size(), dims.data(), &id),
        name_ + ", variable '" + name + "'");
    if (!units.empty()) put_text(file_.id, id, "units", units);
    put_text(file_.id, id, "long_name", long_name);
    values_.emplace_back(id, t);
    return id;
  }

  void text(char const* key, std::string const& value, int v = NC_GLOBAL) {
    put_text(file_.id, v, key, value);
  }
  void number(char const* key, double value, int v = NC_GLOBAL) {
    SNAP_NETCDF_CHECK(nc_put_att_double(file_.id, v, key, NC_DOUBLE, 1, &value),
                      nc_where(file_.id, v) + ", attribute '" + key + "'");
  }
  void integer(char const* key, long long value, int v = NC_GLOBAL) {
    SNAP_NETCDF_CHECK(
        nc_put_att_longlong(file_.id, v, key, NC_INT64, 1, &value),
        nc_where(file_.id, v) + ", attribute '" + key + "'");
  }

  void write() {
    SNAP_NETCDF_CHECK(nc_enddef(file_.id), name_);
    for (auto const& [v, t] : values_) {
      if (t.scalar_type() == torch::kInt8)
        SNAP_NETCDF_CHECK(nc_put_var_schar(file_.id, v, t.data_ptr<int8_t>()),
                          nc_where(file_.id, v));
      else if (t.scalar_type() == torch::kInt32)
        SNAP_NETCDF_CHECK(nc_put_var_int(file_.id, v, t.data_ptr<int32_t>()),
                          nc_where(file_.id, v));
      else
        SNAP_NETCDF_CHECK(nc_put_var_double(file_.id, v, t.data_ptr<double>()),
                          nc_where(file_.id, v));
    }
    SNAP_NETCDF_CHECK(nc_close(file_.release()), name_);
  }

 private:
  std::string name_;
  OpenFile file_;
  std::vector<std::pair<int, torch::Tensor>> values_;
};

void write_face_flux(MeshBlockImpl* pmb, OutputOptionsImpl const& op,
                     int file_number, FaceFluxRecord const& r,
                     int64_t mean_samples) {
  using torch::indexing::Slice;
  auto ctx = make_write_context(pmb);
  char number[6];
  snprintf(number, sizeof(number), "%05d", file_number);
  make_output_dir(pmb);
  FaceFluxFile f(ctx.output_dir + "/" + ctx.basename + ".block" +
                 std::to_string(ctx.rank) + "." + op.file_id() + "." + number +
                 ".nc");

  auto [is, ie, js, je, ks, ke] =
      output_range(pmb, /*include_ghost_zones=*/false);
  int lo[3] = {is, js, ks}, n[3] = {ie - is + 1, je - js + 1, ke - ks + 1};
  //! the owned cells of a [nc3, nc2, nc1] field, or its faces along x<face>
  auto owned = [&](torch::Tensor const& t, int face) {
    auto s = [&](int d) {
      return Slice(lo[d], lo[d] + n[d] + (face == d + 1));
    };
    return t.index({s(2), s(1), s(0)}).to(torch::kFloat64);
  };

  int dc[3], df[3] = {-1, -1, -1};
  for (int d = 0; d < 3; ++d) {
    auto x = "x" + std::to_string(d + 1);
    dc[d] = f.dim(x, n[d]);
    if (r.xfer[d].defined()) df[d] = f.dim(x + "f", n[d] + 1);
  }
  int side = f.dim("side", 4);
  std::vector<int> cells = {dc[2], dc[1], dc[0]};
  auto faces = [&](int dim) {
    auto d = cells;
    d[3 - dim] = df[dim - 1];
    return d;
  };

  // coordinates as the gridded files write them, the 3 x 2 panel shift included
  double shift[3] = {0., ctx.location.panel_col * M_PI / 2.,
                     ctx.location.panel_row * M_PI / 2.};
  torch::Tensor cv[3] = {ctx.x1v, ctx.x2v, ctx.x3v},
                cf[3] = {ctx.x1f, ctx.x2f, ctx.x3f};
  auto hunits = horizontal_axis_units(ctx.coord_type);
  for (int d = 0; d < 3; ++d) {
    auto t = axis_text(d, hunits);
    f.var(t.name, {dc[d]},
          cv[d].to(torch::kFloat64).narrow(0, lo[d], n[d]) + shift[d], t.units,
          t.center);
    if (df[d] >= 0)
      f.var(t.name + "f", {df[d]},
            cf[d].to(torch::kFloat64).narrow(0, lo[d], n[d] + 1) + shift[d],
            t.units, t.face);
  }
  auto pc = pmb->pcoord;
  torch::Tensor area[3] = {pc->face_area1(), pc->face_area2(),
                           pc->face_area3()};
  for (int dim = 1; dim <= 3; ++dim)
    if (df[dim - 1] >= 0)
      f.var("area" + std::to_string(dim), faces(dim), owned(area[dim - 1], dim),
            "m^2", "area of the x" + std::to_string(dim) + " faces");
  f.var("vol", cells, owned(pc->cell_volume(), 0), "m^3", "cell volume");

  // the accumulated rows
  auto names = row_names(pmb, r.u_end.size(0));
  bool species = names.size() > 1;
  for (size_t m = 0; m < names.size(); ++m) {
    auto const& name = names[m];
    auto what = m > 0     ? name + " mass"
                : species ? std::string(
                                "dry-air mass (the conserved density "
                                "row; species are separate rows)")
                          : std::string("mass");
    for (int dim = 1; dim <= 3; ++dim) {
      if (df[dim - 1] < 0) continue;
      auto x = std::to_string(dim);
      int v = f.var("xfer" + x + "_" + name, faces(dim),
                    owned(r.xfer[dim - 1][m], dim), "kg m^-2",
                    what + " carried through the x" + x +
                        " faces in the interval, per unit area");
      f.text("sign", "positive toward +x" + x + " of this block", v);
      f.text("area", "area" + x, v);
    }
    if (r.sed.defined()) {
      int v = f.var("sed1_" + name, faces(1), owned(r.sed[m], 1), "kg m^-2",
                    "part of xfer1_" + name +
                        " due to settling, already inside it: do not add it "
                        "again; xfer1 - sed1 is the rest");
      f.text("sign", "positive toward +x1 of this block", v);
    }
    int v = f.var("eoscorr_" + name, cells, owned(r.limiter[m], 0), "kg m^-3",
                  "EOS limiter's change of the " + what + " density");
    f.number("block_amount_kg", r.limiter_amount[m].item<double>(), v);
    f.var("u_start_" + name, cells, owned(r.u_start[m], 0), "kg m^-3",
          what + " density at interval_start");
    f.var("u_end_" + name, cells, owned(r.u_end[m], 0), "kg m^-3",
          what + " density at interval_end");
  }

  // the x2/x3 sides: L, R (x2 lower, upper), B, T (x3 lower, upper)
  Exchange ex(pmb);
  auto fill = [](int v) { return torch::full({4}, v, torch::kInt32); };
  auto rank = fill(-1), panel = fill(-1), pside = fill(-1), reversed = fill(0),
       opposite = fill(0), sign = fill(1);
  auto layout = pmb->get_layout();
  torch::Tensor owner[3];
  for (int d = 1; d < 3; ++d)
    if (df[d] >= 0) owner[d] = torch::ones({n[d] + 1}, torch::kInt8);
  for (int s = 0; s < 4; ++s) {
    int d = s < 2 ? 1 : 2;
    Exchange::SeamSide e{d + 1, s};
    if (df[d] < 0 || !ex.resolve_seam(e, /*process_only=*/false)) continue;
    bool flipped = s % 2 == e.peer_side % 2;
    rank[s] = e.peer;
    pside[s] = e.peer_side;
    if (ctx.cubed_sphere) panel[s] = layout->panel_of(e.peer);
    reversed[s] = static_cast<int>(e.reversed);
    opposite[s] = static_cast<int>(flipped);
    sign[s] = flipped ? -1 : 1;
    // the lower rank owns a shared face (seam_register.hpp, row 16r); a block
    // that wraps onto itself owns its lower one
    if (e.peer < ctx.rank || (e.peer == ctx.rank && s % 2 == 1))
      owner[d][s % 2 ? n[d] : 0] = 0;
  }
  for (int d = 1; d < 3; ++d)
    if (df[d] >= 0)
      f.var("owner" + std::to_string(d + 1), {df[d]}, owner[d], "",
            "1: this block owns the faces of this plane; 0: the block across "
            "holds the canonical copy");
  f.var("peer_rank", {side}, rank, "", "block across the side, -1: none");
  f.var("peer_panel", {side}, panel, "",
        "its cubed-sphere panel, -1: none or not a cubed sphere");
  f.var("peer_side", {side}, pside, "", "the side of that block, -1: none");
  f.var("reversed", {side}, reversed, "",
        "1: the index along the edge runs the other way in the peer");
  f.var("opposite", {side}, opposite, "",
        "1: the two blocks' face normals point opposite ways");
  f.var("sign", {side}, sign, "",
        "this block's value = sign * the peer's, at the mapped face");

  f.text("type", "snapy face_flux");
  f.integer("version", 1);
  f.number("interval_start", r.start);
  f.number("interval_end", r.end);
  f.number("accepted_dt_sum", r.accepted_dt);
  f.integer("accepted_steps", r.steps);
  f.text("mean_weighting",
         "prim_stat and scalar_stat means of an output with the same dt weight "
         "each make_outputs sample by the time since the previous make_outputs "
         "(right endpoint); that is the accepted dt only when make_outputs "
         "runs once per accepted step, when mean_samples = accepted_steps");
  f.integer("mean_samples", mean_samples);
  f.text("budget",
         "sum_B vol (u_end - u_start) = - sum_dB outward area xfer + sum_B vol "
         "eoscorr; outward = +1 on a cell's upper face, -1 on its lower; xfer1 "
         "is the full x1 transfer, settling included, so sed1 does not enter");
  f.text("xfer_terms",
         "every row: the advective flux after the positivity limiter and, on a "
         "3-D grid, the acoustic filter's exchange; xfer1 also the vertical "
         "implicit correction (the filter then acts in x2 and x3 only) and, in "
         "the rows of settling species, the settling flux (sed1)");
  f.text("not_recorded",
         "forcing, saturation adjustment, chemistry (with its own limiter "
         "call), passive scalars, changes made outside snapy");
  f.text("side_names",
         "x2 lower (L), x2 upper (R), x3 lower (B), x3 upper (T)");
  auto solve = implicit_precision(pmb);
  std::string precision =
      pmb->policy.fp32_perturbation()
          ? "FP32 state and FP32 step fields, widened exactly and summed in "
            "FP64"
          : "FP64 state and step fields";
  if (solve != "none") precision += "; implicit solve in " + solve;
  f.text("precision", precision);
  f.text("implicit_precision", solve);
  f.integer("rank", ctx.rank);
  f.integer("panel", ctx.cubed_sphere ? ctx.location.face : -1);
  f.number("x2_panel_shift", shift[1]);
  f.number("x3_panel_shift", shift[2]);
  auto [lx2, lx3, lx1] = layout->loc_of(ctx.rank);
  int loc[3] = {ctx.cubed_sphere ? 0 : lx1, lx2, lx3};
  for (int d = 0; d < 3; ++d) {
    auto x = "x" + std::to_string(d + 1);
    f.integer((x + "_block").c_str(), loc[d]);
    f.integer((x + "_blocks").c_str(), ctx.layout_nb[d]);
  }
  f.write();
}

#undef SNAP_NETCDF_CHECK
}  // namespace
#endif  // NETCDFOUTPUT

FaceFluxOutput::FaceFluxOutput(OutputOptions const& options_)
    : OutputType(options_) {
  // the file is fixed: whole blocks, FP64, one file per block
  static std::set<std::string> const keys = {"type", "dt", "combine"};
  for (auto const& key : options->given_keys())
    TORCH_CHECK(keys.count(key), "Output type 'face_flux' does not implement '",
                key, "' (outputs/", options->fid(),
                "); it takes type, dt and combine: false.");
  TORCH_CHECK(!options->given("combine") || !options->combine(),
              "Output type 'face_flux' writes one file per block and does not "
              "combine them (outputs/",
              options->fid(), ").");
}

void FaceFluxOutput::bind(MeshBlockImpl* pmb) {
#ifndef NETCDFOUTPUT
  throw std::runtime_error(
      "Output type 'face_flux' writes NetCDF and requires NETCDF=ON.");
#endif
  _block = pmb;
  _consumer.request(pmb);
}

void FaceFluxOutput::AccumulateStats(Variables const& vars,
                                     double current_time) {
  // the calls a mean of an output with this dt samples (OutputType's rule)
  if (!_consumer.started())
    _consumer.start(*_block, vars, current_time);
  else if (current_time > _last_time)
    _mean_samples += 1;
  _last_time = current_time;
}

void FaceFluxOutput::observe(MeshBlockImpl const* pmb, Variables const& vars,
                             double dt) {
  auto const& freg = pmb->phydro->flux_register();
  _consumer.observe(*pmb, vars, freg, freg.monitor(), dt);
}

void FaceFluxOutput::write_output_file(MeshBlockImpl* pmb,
                                       Variables const& vars, double time,
                                       bool final_write) {
  if (final_write) return;  // as the means: no partial last interval
  _consumer.flush(*pmb, vars, time);
#ifdef NETCDFOUTPUT
  write_face_flux(pmb, *options, file_number, _consumer.record(),
                  _mean_samples);
#endif
  _mean_samples = 0;
}

}  // namespace snap
