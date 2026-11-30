// torch
#include <ATen/Dispatch.h>
#include <ATen/TensorIterator.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <limits>

// snap
#include <snap/utils/loops.cuh>

#include "recon_dispatch.hpp"
#include "recon_faces.hpp"
#include "recon_line.cuh"
#include "x1_rows.hpp"

namespace snap {

// Shared-memory schemes use one block per line or tile long lines.
template <Scheme S, bool Nu>
void recon_line_cuda(at::TensorIterator& iter, at::Tensor rows, int dim,
                     bool scale, char const* what, int face_offset) {
  constexpr int Stencil = SchemeTraits<S>::stencil;
  constexpr int NCoeff =
      Nu ? SchemeTraits<S>::ncoeff_nu : SchemeTraits<S>::ncoeff;
  using Op = ReconOp<S, Nu>;

  at::cuda::CUDAGuard device_guard(iter.device());
  if constexpr (Nu) {
    TORCH_CHECK(dim == iter.input().dim() - 1,
                "per-face rows require the x1 dimension");
    x1_coeffs_check_rows(iter.input().size(dim) - Stencil + 1, rows, NCoeff,
                         what);
  }

  AT_DISPATCH_FLOATING_TYPES(iter.common_dtype(), "recon_line_cuda", [&]() {
    int stride_in1 = at::native::ensure_nonempty_stride(iter.input(), dim);
    int stride_in2 = at::native::ensure_nonempty_stride(iter.input(), 0);

    int stride_out1 = at::native::ensure_nonempty_stride(iter.output(), dim);
    int stride_out2 = at::native::ensure_nonempty_stride(iter.output(), 0);

    int nvar = at::native::ensure_nonempty_size(iter.output(), 0);
    auto c = rows.data_ptr<scalar_t>();
    int64_t nline64 = at::native::ensure_nonempty_size(iter.input(), dim);
    int64_t nshared = Nu ? 0 : rows.numel();
    size_t shared = 0;
    int tile = recon_tile_width(nline64, nvar, Stencil, Nu ? 0 : NCoeff,
                                sizeof(scalar_t), &shared);

    if (tile == 0) {
      int per =
          native::stencil_vars_per_launch(nline64, nshared, sizeof(scalar_t));
      for (int v0 = 0; v0 < nvar; v0 += per) {
        int nv = std::min(per, nvar - v0);
        int64_t off_in = static_cast<int64_t>(v0) * stride_in2;
        int64_t off_out = static_cast<int64_t>(v0) * stride_out2;
        native::stencil_kernel<scalar_t, 2>(
            iter, dim, nshared,
            [=] __device__(char* const data[2], unsigned int strides[2],
                           scalar_t* smem) {
              auto out =
                  reinterpret_cast<scalar_t*>(data[0] + strides[0]) + off_out;
              auto w =
                  reinterpret_cast<scalar_t*>(data[1] + strides[1]) + off_in;
              recon_line_block<scalar_t, Stencil, NCoeff, Op, Nu>(
                  out, w, c, nv, stride_in1, stride_in2, stride_out1,
                  stride_out2, scale, smem, face_offset);
            },
            nv);
      }
      return;
    }

    if constexpr (!Nu) TORCH_CHECK(rows.numel() == NCoeff);
    int nline = static_cast<int>(nline64);
    stencil_kernel_tiled<scalar_t, 2>(
        iter, dim, tile, shared,
        [=] __device__(char* const data[2], unsigned int strides[2],
                       scalar_t* smem) {
          auto out = reinterpret_cast<scalar_t*>(data[0] + strides[0]);
          auto w = reinterpret_cast<scalar_t*>(data[1] + strides[1]);
          recon_line_tiled<scalar_t, Stencil, NCoeff, Op, Nu>(
              out, w, c, nvar, stride_in1, stride_in2, stride_out1, stride_out2,
              scale, nline, smem, face_offset);
        });
  });
}

// Standalone Interp.left/right and strided views can supply independently
// strided destinations. Index each stencil start with its coefficient row.
static void weno5_side_cuda(at::TensorIterator& line, const at::Tensor& rows,
                            int dim, bool scale, bool per_face, int offset) {
  at::cuda::CUDAGuard guard(line.device());
  const auto& w = line.input();
  const auto& out = line.output();
  const auto length = w.size(dim);
  const auto starts = w.narrow(dim, 0, length - 4);
  const auto dest = offset < 0 ? out : out.narrow(dim, offset, length - 4);
  if (per_face) {
    TORCH_CHECK(dim == w.dim() - 1, "per-face rows require the x1 dimension");
    x1_coeffs_check_rows(length - 4, rows, kWeno5NuCoeff, "weno5");
  } else {
    TORCH_CHECK(rows.is_contiguous() && rows.numel() == kWeno5NuCoeff,
                "weno5 requires a 48-coefficient table");
  }
  const auto row = per_face ? x1_coeffs_row_view(rows, dest, dim)
                            : rows.view({-1}).select(0, 0);
  auto iter = at::TensorIteratorConfig()
                  .resize_outputs(false)
                  .add_output(dest)
                  .add_input(starts)
                  .add_input(row)
                  .build();
  const auto stride = w.stride(dim);
  AT_DISPATCH_FLOATING_TYPES(w.scalar_type(), "weno5_side_cuda", [&] {
    for (auto& part : iter.with_32bit_indexing()) {
      if (part.numel() == 0) continue;
      native::gpu_kernel<3>(
          part, [=] GPU_LAMBDA(char* const data[3], unsigned int offsets[3]) {
            const auto* src =
                reinterpret_cast<const scalar_t*>(data[1] + offsets[1]);
            const auto* coeff =
                reinterpret_cast<const scalar_t*>(data[2] + offsets[2]);
            const scalar_t stencil[] = {src[0], src[stride], src[2 * stride],
                                        src[3 * stride], src[4 * stride]};
            *reinterpret_cast<scalar_t*>(data[0] + offsets[0]) =
                weno5_point(stencil, 1, coeff, scale);
          });
    }
  });
  if (offset >= 0) {
    const int ng = SchemeTraits<Scheme::weno5>::stencil / 2 + 1;
    out.slice(dim, 0, ng).copy_(out.select(dim, ng).unsqueeze(dim));
    out.slice(dim, length - ng + 1)
        .copy_(out.select(dim, length - ng).unsqueeze(dim));
  }
}

static void dispatch_recon(at::TensorIterator& iter, at::Tensor rows, int dim,
                           int scheme, bool scale, int64_t row_stride,
                           int face_offset) {
  switch (static_cast<Scheme>(scheme)) {
    case Scheme::cp3:
      return recon_line_cuda<Scheme::cp3, false>(iter, rows, dim, false, "cp3",
                                                 face_offset);
    case Scheme::weno3:
      return recon_line_cuda<Scheme::weno3, false>(iter, rows, dim, scale,
                                                   "weno3", face_offset);
    case Scheme::cp5:
      if (row_stride) {
        return recon_line_cuda<Scheme::cp5, true>(iter, rows, dim, false,
                                                  "poly5_nu", face_offset);
      }
      return recon_line_cuda<Scheme::cp5, false>(iter, rows, dim, false, "cp5",
                                                 face_offset);
    case Scheme::weno5:
      return weno5_side_cuda(iter, rows, dim, scale, row_stride != 0,
                             face_offset);
    case Scheme::wenoz:
      if (row_stride) {
        return recon_line_cuda<Scheme::wenoz, true>(iter, rows, dim, scale,
                                                    "wenoz_nu", face_offset);
      }
      return recon_line_cuda<Scheme::wenoz, false>(iter, rows, dim, scale,
                                                   "wenoz", face_offset);
    default:
      TORCH_CHECK(false, "[call_recon] scheme ", scheme,
                  " has no stencil kernel");
  }
}

void call_recon_cuda(at::TensorIterator& iter, at::Tensor rows, int dim,
                     int scheme, bool scale, int64_t row_stride) {
  dispatch_recon(iter, rows, dim, scheme, scale, row_stride, -1);
}

void call_padded_recon_cuda(at::TensorIterator& iter, at::Tensor rows, int dim,
                            int scheme, bool scale, int face_offset,
                            bool per_face) {
  dispatch_recon(iter, rows, dim, scheme, scale, per_face ? rows.size(1) : 0,
                 face_offset);
}

void recon_faces_cuda(const at::Tensor& w, at::Tensor& faces, int dim,
                      int scheme, bool scale, const at::Tensor& cm,
                      const at::Tensor& cp, bool per_face, bool nonnegative) {
  at::cuda::CUDAGuard guard(w.device());
  launch_recon_faces(w, faces, dim, scheme, scale, cm, cp, per_face,
                     nonnegative, [&](auto cell) {
                       at::native::launch_legacy_kernel<256, 1>(w.numel(),
                                                                cell);
                     });
}

void face_floors_cuda(at::Tensor& faces, at::Tensor& masks, bool floor_thermo,
                      double density, double pressure) {
  at::cuda::CUDAGuard guard(faces.device());
  if (faces.numel() == 0) return;
  const int nvar = faces.size(1), spatial = faces.stride(1);
  const int64_t faces_stride = faces.stride(0);
  const int nface = 2 * spatial;
  auto* flags = masks.data_ptr<bool>();
  AT_DISPATCH_FLOATING_TYPES(faces.scalar_type(), "face_floors", [&] {
    auto* values = faces.data_ptr<scalar_t>();
    const scalar_t dmin = density, pmin = pressure;
    at::native::launch_legacy_kernel<256, 1>(nface, [=] __device__(int i) {
      // Each lane owns all variables on one side of a face.
      auto* v = values + (i / spatial) * faces_stride + i % spatial;
      int mask = i;
      if (floor_thermo) {
        auto& d = v[IDN * spatial];
        flags[mask] = d < dmin;
        if (d <= dmin) d = dmin;
        mask += nface;
        if (nvar > IPR) {
          auto& p = v[IPR * spatial];
          flags[mask] = p < pmin;
          if (p <= pmin) p = pmin;
          mask += nface;
        }
      }
      if (nvar > ICY) {
        bool changed = false;
        for (int k = ICY; k < nvar; ++k) {
          auto& y = v[k * spatial];
          changed |= y < scalar_t(0);
          if (y <= scalar_t(0)) y = scalar_t(0);
        }
        flags[mask] = changed;
      }
    });
  });
}

void restore_split_face_cuda(at::TensorIterator& iter) {
  at::cuda::CUDAGuard guard(iter.device());
  if (!iter.can_use_32bit_indexing()) {
    for (auto& sub : iter.with_32bit_indexing()) restore_split_face_cuda(sub);
    return;
  }
  native::gpu_kernel<9>(
      iter, [] GPU_LAMBDA(char* const data[9], unsigned int offsets[9]) {
        auto& p = *reinterpret_cast<float*>(data[0] + offsets[0]);
        auto& rho = *reinterpret_cast<float*>(data[1] + offsets[1]);
        auto wide = [&](int i) {
          return *reinterpret_cast<const double*>(data[i] + offsets[i]);
        };
        double gauge = wide(6), delta = wide(5);
        double total_rho = rho + wide(7);
        bool good_p = (p + wide(4)) + gauge > 0.;
        bool good_rho = total_rho > 0.;
        p = good_p ? p + delta : delta - gauge;
        rho = good_rho ? total_rho : wide(8);
        *reinterpret_cast<bool*>(data[2] + offsets[2]) = !good_p;
        *reinterpret_cast<bool*>(data[3] + offsets[3]) = !good_rho;
      });
}

}  // namespace snap

namespace at::native {

REGISTER_CUDA_DISPATCH(call_face_floors, &snap::face_floors_cuda);
REGISTER_CUDA_DISPATCH(call_restore_split_face, &snap::restore_split_face_cuda);
REGISTER_CUDA_DISPATCH(call_padded_recon, &snap::call_padded_recon_cuda);
REGISTER_CUDA_DISPATCH(call_recon_faces, &snap::recon_faces_cuda);
REGISTER_CUDA_DISPATCH(call_recon, &snap::call_recon_cuda);

}  // namespace at::native
