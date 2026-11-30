#pragma once

#include <ATen/Dispatch.h>
#include <snap/snap.h>

#include <cstdint>
#include <type_traits>

#include "x1_rows.hpp"

namespace snap {

// A cell owns both of its faces, including the ghost slots copied from them.
// Each side of a variable-group slice has its own contiguous data pointer.
template <Scheme S, typename T, bool Compact>
struct ReconstructCell {
  const T *input;
  T *minus;
  T *plus;
  int stride, length;
  bool scale;
  const T *cm, *cp;
  int row_stride;
  bool nonnegative;

  DISPATCH_MACRO void operator()(int idx) const {
    (*this)(idx, (idx / stride) % length);
  }

  DISPATCH_MACRO void operator()(int idx, int center) const {
    constexpr int width = SchemeTraits<S>::stencil;
    constexpr int radius = width / 2;
    if (center < radius || center >= length - radius) return;
    const T *first = input + idx - radius * stride;
    T m, p;
    if constexpr (S == Scheme::plm) {
      const T value = first[stride];
      const T dl = value - first[0], dr = first[2 * stride] - value;
      const T product = dl * dr;
      const T slope = product > 0 ? (T(2) * product) / (dl + dr) : T(0);
      const T half = T(0.5) * slope;
      m = value - half;
      p = value + half;
    } else if constexpr (S == Scheme::wenoz) {
      wenoz_faces(first, stride, scale, m, p);
    } else {
      const auto row = static_cast<int64_t>(center - radius) * row_stride;
      if constexpr (S == Scheme::cp5) {
        m = poly_point<T, 5>(first, stride, cm + row);
        p = poly_point<T, 5>(first, stride, cp + row);
      } else {
        static_assert(S == Scheme::weno5);
        T phi[5];
        T vscale = T(1);
        if (scale) {
          vscale = weno_scale<5>(first, stride, true, phi);
        } else {
          for (int j = 0; j < 5; ++j) phi[j] = first[j * stride];
        }
        m = vscale == T(0) ? T(0) : weno5_weighted(phi, vscale, cm + row);
        p = vscale == T(0) ? T(0) : weno5_weighted(phi, vscale, cp + row);
      }
    }
    if constexpr (S == Scheme::plm || S == Scheme::weno5) {
      // Scalar transport clamps both reconstructed faces before taking their
      // ratio.
      if (nonnegative) {
        m = m <= T(0) ? T(0) : m;
        p = p <= T(0) ? T(0) : p;
      }
    }
    if constexpr (Compact) {
      // Remove the stencil overhang from each preceding line and from this one.
      const int lines = idx / (length * stride);
      const int dst = idx - (lines * (width - 1) + radius) * stride;
      minus[dst] = m;
      plus[dst] = p;
    } else {
      const int base = idx - center * stride;
      store_face<width>(minus + base, stride, center, length, 0, m);
      store_face<width>(plus + base, stride, center, length, 1, p);
    }
  }
};

// CPU and CUDA use the same cell operation. The backend supplies the loop.
template <typename Launch>
void launch_recon_faces(const at::Tensor &w, at::Tensor &faces, int dim,
                        int scheme, bool scale, const at::Tensor &cm,
                        const at::Tensor &cp, bool per_face, bool nonnegative,
                        Launch launch) {
  if (w.numel() == 0 || faces.numel() == 0) return;
  const int length = w.size(dim), stride = w.stride(dim);
  AT_DISPATCH_FLOATING_TYPES(w.scalar_type(), "recon_faces", [&] {
    auto run = [&](auto tag, auto compact) {
      constexpr Scheme s = decltype(tag)::value;
      constexpr int count = SchemeTraits<s>::ncoeff;
      const scalar_t *m = nullptr, *p = nullptr;
      if constexpr (s == Scheme::weno5 || s == Scheme::cp5) {
        if (per_face) {
          TORCH_CHECK(dim == w.dim() - 1,
                      "per-face rows require the x1 dimension");
          x1_coeffs_check_rows(length - 4, cm, count, "reconstruction");
          x1_coeffs_check_rows(length - 4, cp, count, "reconstruction");
        } else {
          TORCH_CHECK(cm.is_contiguous() && cp.is_contiguous() &&
                          cm.numel() == count && cp.numel() == count,
                      "reconstruction requires two contiguous ", count,
                      "-coefficient tables");
        }
        m = cm.const_data_ptr<scalar_t>();
        p = cp.const_data_ptr<scalar_t>();
      }
      auto *out = faces.data_ptr<scalar_t>();
      launch(ReconstructCell<s, scalar_t, decltype(compact)::value>{
          w.const_data_ptr<scalar_t>(), out + IRT * faces.stride(0),
          out + ILT * faces.stride(0), stride, length, scale, m, p,
          per_face ? count : 0, nonnegative});
    };
    const bool compact = faces.size(dim + 1) != length;
    auto paired = [&](auto tag) {
      if (compact) return run(tag, std::true_type{});
      return run(tag, std::false_type{});
    };
    switch (static_cast<Scheme>(scheme)) {
      case Scheme::plm:
        return paired(std::integral_constant<Scheme, Scheme::plm>{});
      case Scheme::weno5:
        return paired(std::integral_constant<Scheme, Scheme::weno5>{});
      case Scheme::cp5:
        return run(std::integral_constant<Scheme, Scheme::cp5>{},
                   std::false_type{});
      case Scheme::wenoz:
        return run(std::integral_constant<Scheme, Scheme::wenoz>{},
                   std::false_type{});
      default:
        TORCH_CHECK(false, "unsupported paired reconstruction scheme ", scheme);
    }
  });
}

}  // namespace snap
