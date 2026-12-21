#include <limits>
#include <memory>
#include <snap/coord/coord_rotation.hpp>
#include <snap/eos/ideal_moist.hpp>
#include <snap/layout/exchange.hpp>
#include <snap/mesh/exchange_cut.hpp>
#include <snap/mesh/meshblock.hpp>

#include "acoustic_filter_dispatch.hpp"
#include "gravity_work.hpp"
#include "hydro.hpp"

namespace {
using snap::AcousticFilter;
using torch::Tensor;

void acoustic_cpu(const at::Tensor &, AcousticFilter op,
                  AcousticFilter::Pass pass) {
  for (int k = 0; k < op.count(); ++k) op(k, pass);
}

// A physical boundary mirrors the partner index, including for velocity,
// so both ends use the same pair data. A local periodic boundary wraps.
void physical_halo(Tensor f, int dim, int ng, int n, int depth, int side,
                   bool periodic) {
  int dst = side ? ng + n : ng - depth;
  int src = (side != periodic) ? ng + n - depth : ng;
  auto inside = f.narrow(dim, src, depth);
  f.narrow(dim, dst, depth).copy_(periodic ? inside : inside.flip(dim));
}

void fill_radial(const snap::MeshBlockImpl *block, Tensor f, int depth) {
  using namespace snap;
  auto co = block->pcoord->options;
  Exchange ex(block);
  auto [below, above] = ex.x1_neighbors();
  if (below >= 0 || above >= 0)
    ex.x1_rows({f}, depth, false, kTagAcousticColumn);
  for (int side : {0, 1}) {
    if ((side ? above : below) < 0)
      physical_halo(f, 3, co->nghost(), co->nx1(), depth, side,
                    ex.kind(side) == FaceKind::periodic);
  }
}

// A whole panel has the same potential at every horizontal position on
// one radial level, including ghosts. In the first message, use that slot
// for the second layer's r and append its volume. Preserve tracer order.
// The second message carries only two layers of the Horner iterate.
Tensor pack_two(const AcousticFilter &op, Tensor near, Tensor far) {
  if (near.size(0) == 1) return torch::cat({near, far});
  int phi = op.nvar + 2;
  std::vector<Tensor> rows{near.narrow(0, 0, phi), far.narrow(0, snap::IDN, 1)};
  if (op.ntracer) rows.push_back(near.narrow(0, phi + 1, op.ntracer));
  rows.push_back(far.narrow(0, op.nvar + 1, 1));
  return torch::cat(rows);
}

void unpack_two(const AcousticFilter &op, Tensor near, Tensor far, Tensor rows) {
  if (near.size(0) == 1) {
    near.copy_(rows.narrow(0, 0, 1));
    far.copy_(rows.narrow(0, 1, 1));
    return;
  }
  int phi = op.nvar + 2;
  near.narrow(0, 0, phi).copy_(rows.narrow(0, 0, phi));
  if (op.ntracer)
    near.narrow(0, phi + 1, op.ntracer)
        .copy_(rows.narrow(0, phi + 1, op.ntracer));
  far[snap::IDN].copy_(rows[phi]);
  far[op.nvar + 1].copy_(rows[phi + 1 + op.ntracer]);
}

// Pack depth into the channel index, nearest cell first. The seam exchange
// orders the along-edge index even when one panel's x2 joins another's x3.
// Exchange x1 first so a 2-D diagonal crossing two block faces is available.
void fill_halos(const snap::MeshBlockImpl *block, Tensor f, int depth,
                bool horizontal_only,
                std::function<void()> const &interior = {},
                AcousticFilter *paired = nullptr) {
  using namespace snap;
  auto co = block->pcoord->options;
  int ng = co->nghost();
  Exchange ex(block);
  if (!horizontal_only) fill_radial(block, f, depth);
  // An x2 edge can meet an x3 edge. Post all horizontal faces before
  // waiting for any peer, including when a panel spans several ranks.
  auto layout = block->get_layout();
  bool aggregate = depth == 1 && layout && layout->can_aggregate_panels() &&
                   !in_capture_rehearsal() && !in_segment_capture();
  auto edge_view = [&](int axis) {
    auto slab = axis == 2 ? f.transpose(1, 2) : f;
    // The box stencil never offsets two axes at once. Only the owned
    // along-edge columns and radial levels have a neighbour on this face.
    if (aggregate || paired)
      return slab.narrow(2, ng, axis == 2 ? co->nx3() : co->nx2())
          .narrow(3, ng, co->nx1());
    return slab;
  };
  auto sides = std::make_shared<std::vector<Exchange::SeamSide>>();
  sides->reserve(4);
  for (int axis : {2, 3}) {
    int n = axis == 2 ? co->nx2() : co->nx3();
    if (n == 1) continue;
    auto slab = edge_view(axis);
    auto pack = [&](int start, bool upper) {
      if (paired)
        return pack_two(*paired, slab.select(1, start),
                        slab.select(1, start + (upper ? -1 : 1)));
      auto rows = slab.narrow(1, start, depth);
      if (aggregate) return rows.squeeze(1).contiguous();
      if (upper) rows = rows.flip(1);
      return rows.flatten(0, 1).clone();
    };
    bool split =
        layout &&
        (layout->options->is_cubed_sphere() ||
         (axis == 2 ? layout->options->px() : layout->options->py()) > 1);
    for (int side : {0, 1}) {
      int edge = 2 * (axis - 2) + side;
      Exchange::SeamSide s{axis, edge, {}, {}};
      if (split && ex.resolve_seam(s, false)) {
        if (paired) {
          paired->peer_side[edge] = s.peer_side;
          paired->reversed[edge] = s.reversed;
        }
        s.send = pack(side ? ng + n - depth : ng, side).contiguous();
        sides->push_back(std::move(s));
      } else {
        physical_halo(slab, 1, ng, n, depth, side,
                      ex.kind(edge + 2) == FaceKind::periodic);
      }
    }
  }
  if (sides->empty()) {
    if (interior) interior();
    return;
  }
  // Capture the pack and unpack on device. The host rendezvous replays
  // between them. Its closure retains this pass's distinct send buffers
  // and the local peers' matching tensors for the lifetime of the graph.
  if (aggregate)
    ex.grouped_acoustic_exchange(*sides, interior);
  else if (interior)
    ex.seam_exchange(*sides, kTagAcousticSides, interior);
  else
    exchange_cut(
        [ex, sides]() { ex.seam_exchange(*sides, kTagAcousticSides); });
  for (auto const &s : *sides) {
    auto slab = edge_view(s.dim);
    int n = s.dim == 2 ? co->nx2() : co->nx3();
    bool upper = s.side % 2;
    if (paired) {
      int i = upper ? ng + n : ng - 1;
      unpack_two(*paired, slab.select(1, i),
                 slab.select(1, i + (upper ? 1 : -1)),
                 s.reversed ? s.recv.flip(1) : s.recv);
      continue;
    }
    auto dst = slab.narrow(1, upper ? ng + n : ng - depth, depth);
    auto rows = (s.reversed ? s.recv.flip(1) : s.recv).view(dst.sizes());
    dst.copy_(upper || aggregate ? rows : rows.flip(1));
  }
}
}  // namespace

namespace at::native {
DEFINE_DISPATCH(call_acoustic_filter);
REGISTER_ALL_CPU_DISPATCH(call_acoustic_filter, &acoustic_cpu);
}  // namespace at::native

namespace snap {

void HydroImpl::filter_acoustic_increment(const Tensor &w_in, Tensor &du,
                                          Variables const &vars, Tensor ds) {
  auto coord = pmb->pcoord;
  auto co = coord->options;
  int nz = co->nx1(), nx = co->nx2(), ny = co->nx3(), ng = co->nghost();
  bool box = nx > 1 && ny > 1;
  bool sphere = co->type() == "gnomonic-equiangle";
  double cfl = pmb->pintg->options->cfl();
  double start = box ? .7 : .9;
  bool horizontal_only = static_cast<bool>(picorr);
  TORCH_CHECK(fp32_perturbation() && options->grav() &&
                  options->grav()->non_hydrostatic() == 1. &&
                  !options->disable_flux_x1() &&
                  (nx == 1 || !options->disable_flux_x2()) &&
                  (ny == 1 || !options->disable_flux_x3()),
              "acoustic-filter needs FP32 perturbations with full "
              "vertical gravity and all active flux directions");
  TORCH_CHECK(!pmb->eb_geometry(),
              "acoustic-filter does not support embedded boundaries");
  TORCH_CHECK(
      ng >= 3 && nz >= 3 && (nx == 1 || nx >= 3) && (ny == 1 || ny >= 3),
      "acoustic-filter requires three halo cells and at least three "
      "owned cells per active direction");
  TORCH_CHECK(cfl > 0. && cfl <= 1.8 && pmb->options->intg()->type() == "rk3",
              "acoustic-filter requires RK3 and a configured CFL in (0, 1.8]");
  if (cfl <= start || (horizontal_only && nx == 1 && ny == 1)) return;

  auto w = w_in.contiguous();
  auto delta = du.contiguous();
  int nv = w.size(0);
  int nt = pmb->pscalar->nvar();
  TORCH_CHECK(
      (w.is_cpu() || w.is_cuda()) && delta.device() == w.device() &&
          w.scalar_type() == torch::kFloat32 && delta.dtype() == w.dtype() &&
          w.dim() == 4 && w.sizes() == delta.sizes() &&
          w.size(1) == co->nc3() && w.size(2) == co->nc2() &&
          w.size(3) == co->nc1() &&
          w[IDN].numel() <= std::numeric_limits<int>::max() / (nv + 3 + nt),
      "acoustic-filter requires matching 32-bit indexable CPU/CUDA fields");
  auto [cv, gas, offset] =
      dynamic_cast<IdealMoistImpl &>(*peos).perturbation_coefficients();
  TORCH_CHECK(
      cv.defined() && cv.numel() == 1 + nv - ICY && gas.numel() == cv.numel() &&
          offset.numel() == cv.numel() && cv.is_contiguous() &&
          gas.is_contiguous() && offset.is_contiguous(),
      "acoustic-filter needs the species coefficients from the stage EOS");

  auto packet =
      torch::zeros({nv + 3 + nt, co->nc3(), co->nc2(), co->nc1()}, w.options());
  Tensor tracer_change;
  if (nt) {
    TORCH_CHECK(ds.defined() && ds.is_contiguous() &&
                    ds.device() == w.device() && ds.dtype() == w.dtype() &&
                    ds.sizes() == packet.narrow(0, nv + 3, nt).sizes(),
                "acoustic-filter needs a matching FP32 tracer increment");
    // All transport, the vertical implicit correction and native dry
    // sources must have updated both provisional states before this ratio.
    auto dry = dry_density(vars.at("hydro_u")) + delta[IDN];
    auto held = vars.at("scalar_s") + ds;
    packet.narrow(0, nv + 3, nt).copy_(torch::where(dry > 0., held / dry, 0.));
    // Sum the small pair contributions before adding them to an increment
    // that may already remove almost all of a donor's tracer.
    tracer_change = torch::zeros_like(ds);
  }
  auto change = torch::zeros_like(w);
  auto mass = torch::zeros_like(w[IDN]);
  auto velocity = packet.narrow(0, IVX, 3);
  velocity.copy_(w.narrow(0, IVX, 3));
  int panel = 0;
  Tensor alpha, beta;
  if (sphere) {
    auto layout = pmb->get_layout();
    panel = layout->panel_of(layout->options->rank());
    alpha = coord->x2v.to(w.options()).view({1, -1, 1});
    beta = coord->x3v.to(w.options()).view({-1, 1, 1});
    PanelRotation().contra_to_cart_(velocity, panel, alpha, beta);
  }
  double g = options->grav()->grav1();
  packet[nv + 1].copy_(coord->cell_volume_as(w));
  packet[nv + 2].copy_(-g * (coord->x1v - co->global_x1min()));
  double rate = (1. - (start / cfl) * (start / cfl)) /
                (1. - (start / 1.8) * (start / 1.8));
  AcousticFilter op{w.data_ptr<float>(),
                    delta.data_ptr<float>(),
                    cv.data_ptr<float>(),
                    gas.data_ptr<float>(),
                    offset.data_ptr<float>(),
                    packet.data_ptr<float>(),
                    change.data_ptr<float>(),
                    mass.data_ptr<float>(),
                    nullptr,
                    nullptr,
                    nz,
                    nx,
                    ny,
                    ng,
                    nv,
                    co->nc1(),
                    co->nc1() * co->nc2(),
                    int(mass.numel()),
                    float(rate),
                    horizontal_only,
                    nt,
                    nt ? tracer_change.data_ptr<float>() : nullptr};
  auto launch = [&](AcousticFilter::Pass pass,
                    AcousticFilter::Region region = AcousticFilter::whole) {
    op.region = region;
    at::native::call_acoustic_filter(w.device().type(), w, op, pass);
  };
  launch(AcousticFilter::project);
  bool overlap = box && sphere && pmb->get_layout()->can_overlap_panels() &&
                 !in_capture_rehearsal() && !in_segment_capture();
  bool paired = box && sphere &&
                pmb->get_layout()->can_reduce_filter_rounds() &&
                !in_capture_rehearsal() && !in_segment_capture();
  if (!overlap && !paired)
    fill_halos(pmb, packet, box ? 1 : 3, horizontal_only);
  if (paired) {
    auto field = packet.narrow(0, IDN, 1);
    auto next = torch::zeros_like(field);
    op.next = next.data_ptr<float>();
    op.base = field.data_ptr<float>();
    Exchange ex(pmb);
    for (int side : {0, 1})
      op.periodic[side] = ex.kind(side) == FaceKind::periodic;
    // Recompute just the neighbour's first layer on passes one and three.
    // The following pass then has every input and needs no horizontal post.
    std::function<void()> interior;
    if (overlap)
      interior = [&]() {
        launch(AcousticFilter::smooth, AcousticFilter::interior);
      };
    auto smooth_pair = [&](Tensor payload) {
      fill_halos(pmb, payload, 1, horizontal_only, interior, &op);
      launch(AcousticFilter::smooth,
             overlap ? AcousticFilter::boundary : AcousticFilter::whole);
      launch(AcousticFilter::smooth, AcousticFilter::halo);
    };
    auto install = [&]() {
      field.copy_(next);
      if (!horizontal_only) fill_radial(pmb, field, 1);
    };
    smooth_pair(packet);
    // Save r0 only after the incoming edge values are present.
    auto initial = field.clone();
    op.base = initial.data_ptr<float>();
    install();
    launch(AcousticFilter::smooth);
    field.copy_(next);
    smooth_pair(field);
    install();
    launch(AcousticFilter::transfer);
  } else if (box) {
    // Only owned entries of the fixed Horner input are read. Each pass
    // writes a separate destination, including the final transfer.
    auto field = packet.narrow(0, IDN, 1);
    auto initial = field.clone(), next = torch::zeros_like(field);
    op.base = initial.data_ptr<float>();
    op.next = next.data_ptr<float>();
    auto overlapped = [&](Tensor payload, AcousticFilter::Pass pass) {
      fill_halos(pmb, payload, 1, horizontal_only,
                 [&]() { launch(pass, AcousticFilter::interior); });
      launch(pass, AcousticFilter::boundary);
    };
    for (int pass = 0; pass < 3; ++pass) {
      if (overlap)
        overlapped(pass == 0 ? packet : field, AcousticFilter::smooth);
      else
        launch(AcousticFilter::smooth);
      field.copy_(next);
      if (!overlap) fill_halos(pmb, field, 1, horizontal_only);
    }
    if (overlap) overlapped(field, AcousticFilter::transfer);
  }
  if (!overlap && !paired) launch(AcousticFilter::transfer);
  if (nt) ds.add_(tracer_change);
  if (sphere) {
    PanelRotation().cart_to_face_rows_(change.narrow(0, IVX, 3), panel, alpha,
                                       beta, coord->cosine_cell_kj_as(w));
  }
  // All transfers stay on one height when x1 is implicit. The column
  // solver has already accounted for the vertical mass and its work.
  if (horizontal_only) {
    du.add_(change);
    return;
  }
  // Each pair carries the cell potential. Match the parent's higher moment
  // of gravitational energy for the extra mass transfer as well.
  int is = coord->il(), ie = coord->iu() + 1;
  auto [below, above] = x1_neighbors();
  change[IPR].slice(-1, is, ie) += corrected_pe_works(
      {mass.slice(-1, is, ie)}, coord->x1f_as(w), coord->x1v_as(w), is, ie, g,
      x1_measure(co->type()), below >= 0, above >= 0,
      [&](std::vector<Tensor> &rows) {
        Exchange(pmb).x1_rows(rows, 1, false, kTagAcousticMass);
      },
      &_pe_work)[0];
  du.add_(change);
}
}  // namespace snap
