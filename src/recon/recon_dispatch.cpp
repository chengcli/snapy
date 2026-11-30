// torch
#include <ATen/Dispatch.h>
#include <ATen/Parallel.h>
#include <ATen/TensorIterator.h>
#include <ATen/native/ReduceOpsUtils.h>
#include <ATen/native/cpu/Loops.h>
#include <torch/torch.h>

#include <algorithm>

// snap
#include <snap/snap.h>

#include <snap/utils/on_host.hpp>

#include "recon_dispatch.hpp"
#include "recon_faces.hpp"
#include "recon_point.h"
#include "x1_rows.hpp"

namespace snap {
namespace {

void check_chunk(char const* base, int64_t nrow, int64_t rowbytes, char** data,
                 const int64_t* strides, int64_t n, char const* what) {
  char const* lo = data[2];
  char const* hi = data[2] + (n - 1) * strides[2];
  if (hi < lo) std::swap(lo, hi);
  TORCH_CHECK((lo - base) % rowbytes == 0 && (hi - base) % rowbytes == 0, "[",
              what, "] coefficient row pointer is not row aligned");
  TORCH_CHECK(lo >= base && (hi - base) / rowbytes < nrow, "[", what,
              "] coefficient row pointer is outside the table");
}

// One CPU loop for every stencil scheme: each output is recon_point at its
// face. Uniform: one table for every face. Nu: the iterator's second input
// is the per-face row view, one row of ncoeff_nu per face.
template <Scheme S, bool Nu>
void recon_line_cpu(at::TensorIterator& iter, torch::Tensor const& rows,
                    int dim, bool scale, char const* what) {
  constexpr int NCoeff = SchemeTraits<S>::ncoeff_nu;
  if constexpr (Nu) {
    x1_coeffs_check_rows(iter, rows, dim, NCoeff, what);
    TORCH_CHECK(iter.ninputs() == 2, "[", what,
                "] the CPU iterator needs the coefficient row view; "
                "build it with snap::x1_nu_iterator");
  }
  int grain_size = iter.numel() / at::get_num_threads();

  AT_DISPATCH_FLOATING_TYPES(iter.dtype(), "recon_line_cpu", [&] {
    int stride1 = at::native::ensure_nonempty_stride(iter.input(), dim);
    int stride2 = at::native::ensure_nonempty_stride(iter.input(), 0);

    int stride_out = at::native::ensure_nonempty_stride(iter.output(), 0);
    int nvar = at::native::ensure_nonempty_size(iter.output(), 0);

    auto c = rows.data_ptr<scalar_t>();
    auto const* base = reinterpret_cast<char const*>(c);
    int64_t nrow = rows.size(0);
    int64_t rowbytes = NCoeff * static_cast<int64_t>(sizeof(scalar_t));

    iter.for_each(
        [&](char** data, const int64_t* strides, int64_t n) {
          if constexpr (Nu) {
            if (n <= 0) return;
            check_chunk(base, nrow, rowbytes, data, strides, n, what);
          }
          for (int i = 0; i < n; i++) {
            auto out = reinterpret_cast<scalar_t*>(data[0] + i * strides[0]);
            auto w = reinterpret_cast<scalar_t*>(data[1] + i * strides[1]);
            scalar_t const* row = c;
            if constexpr (Nu) {
              row = reinterpret_cast<scalar_t const*>(data[2] + i * strides[2]);
            }
            for (int j = 0; j < nvar; ++j) {
              out[j * stride_out] = recon_point<S, scalar_t, Nu>(
                  w + j * stride2, stride1, row, scale);
            }
          }
        },
        grain_size);
  });
}

}  // namespace

void call_recon_cpu(at::TensorIterator& iter, torch::Tensor rows, int dim,
                    int scheme, bool scale, int64_t row_stride) {
  switch (static_cast<Scheme>(scheme)) {
    case Scheme::cp3:
      return recon_line_cpu<Scheme::cp3, false>(iter, rows, dim, scale, "cp3");
    case Scheme::weno3:
      return recon_line_cpu<Scheme::weno3, false>(iter, rows, dim, scale,
                                                  "weno3");
    case Scheme::cp5:
      if (row_stride) {
        return recon_line_cpu<Scheme::cp5, true>(iter, rows, dim, scale,
                                                 "poly5_nu");
      }
      return recon_line_cpu<Scheme::cp5, false>(iter, rows, dim, scale, "cp5");
    case Scheme::weno5:
      if (row_stride) {
        return recon_line_cpu<Scheme::weno5, true>(iter, rows, dim, scale,
                                                   "weno5_nu");
      }
      return recon_line_cpu<Scheme::weno5, false>(iter, rows, dim, scale,
                                                  "weno5");
    case Scheme::wenoz:
      if (row_stride) {
        return recon_line_cpu<Scheme::wenoz, true>(iter, rows, dim, scale,
                                                   "wenoz_nu");
      }
      return recon_line_cpu<Scheme::wenoz, false>(iter, rows, dim, scale,
                                                  "wenoz");
    default:
      TORCH_CHECK(false, "[call_recon] scheme ", scheme,
                  " has no stencil kernel");
  }
}

void recon_faces_cpu(const at::Tensor& w, at::Tensor& faces, int dim,
                     int scheme, bool scale, const at::Tensor& cm,
                     const at::Tensor& cp, bool per_face, bool nonnegative) {
  auto loop = [&](auto cell) {
    at::parallel_for(0, w.numel(), at::internal::GRAIN_SIZE,
                     [&](int64_t begin, int64_t end) {
                       while (begin < end) {
                         int center = (begin / cell.stride) % cell.length;
                         int span = cell.stride == 1
                                        ? cell.length - center
                                        : cell.stride - begin % cell.stride;
                         int count = std::min<int64_t>(end - begin, span);
                         if (cell.stride == 1) {
                           for (int j = 0; j < count; ++j)
                             cell(begin + j, center + j);
                         } else {
                           for (int j = 0; j < count; ++j)
                             cell(begin + j, center);
                         }
                         begin += count;
                       }
                     });
  };
  launch_recon_faces(w, faces, dim, scheme, scale, cm, cp, per_face,
                     nonnegative, loop);
}

// Iterate consecutive faces for one variable at a time so the comparisons
// and density/pressure clamps can vectorize along each chunk.
void face_floors_cpu(at::Tensor& faces, at::Tensor& masks, bool floor_thermo,
                     double density, double pressure) {
  if (faces.numel() == 0) return;
  const int nvar = faces.size(1), spatial = faces.stride(1),
            nface = 2 * spatial;
  auto* flags = masks.data_ptr<bool>();
  AT_DISPATCH_FLOATING_TYPES(faces.scalar_type(), "face_floors_cpu", [&] {
    auto* values = faces.data_ptr<scalar_t>();
    at::parallel_for(
        0, nface, at::internal::GRAIN_SIZE, [&](int64_t begin, int64_t end) {
          while (begin < end) {
            const int side = begin / spatial;
            const int count =
                std::min<int64_t>(end, (side + 1) * spatial) - begin;
            auto* v = values + side * faces.stride(0) + begin % spatial;
            auto* mask = flags + begin;
            auto clamp = [&](int var, scalar_t limit) {
              auto* row = v + var * spatial;
              for (int i = 0; i < count; ++i) {
                mask[i] = row[i] < limit;
                row[i] = std::max(row[i], limit);
              }
            };
            if (floor_thermo) {
              clamp(IDN, density);
              if (nvar > IPR) {
                mask = flags + nface + begin;
                clamp(IPR, pressure);
              }
            }
            if (nvar > ICY) {
              mask = flags + int(floor_thermo) * 2 * nface + begin;
              for (int i = 0; i < count; ++i)
                mask[i] = v[ICY * spatial + i] < 0;
              for (int n = ICY + 1; n < nvar; ++n)
                for (int i = 0; i < count; ++i)
                  mask[i] |= v[n * spatial + i] < 0;
            }
            begin += count;
          }
        });
  });
  // Preserve ATen's CPU signed-zero convention for the species floor.
  if (nvar > ICY) faces.narrow(1, ICY, nvar - ICY).clamp_min_(0.);
}

}  // namespace snap

namespace at::native {

DEFINE_DISPATCH(call_recon);
DEFINE_DISPATCH(call_face_floors);
REGISTER_ALL_CPU_DISPATCH(call_face_floors, &snap::face_floors_cpu);
DEFINE_DISPATCH(call_restore_split_face);
REGISTER_NO_CPU_DISPATCH(call_restore_split_face);
DEFINE_DISPATCH(call_padded_recon);
REGISTER_NO_CPU_DISPATCH(call_padded_recon);
DEFINE_DISPATCH(call_recon_faces);
REGISTER_ALL_CPU_DISPATCH(call_recon_faces, &snap::recon_faces_cpu);

REGISTER_ALL_CPU_DISPATCH(call_recon, &snap::call_recon_cpu);

REGISTER_MPS_DISPATCH(call_recon, &snap::OnHost<&snap::call_recon_cpu>::run);

}  // namespace at::native
