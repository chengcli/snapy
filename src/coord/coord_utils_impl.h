#pragma once

// base
#include <configure.h>

namespace snap {

template <typename T>
void DISPATCH_MACRO coord_vec_raise_impl(T *v2, T *v3, T cth) {
  T v = (*v2);
  T w = (*v3);
  T sth2 = 1. - cth * cth;

  (*v2) = v / sth2 - w * cth / sth2;
  (*v3) = -v * cth / sth2 + w / sth2;
}

template <typename T>
void DISPATCH_MACRO coord_vec_lower_impl(T *v2, T *v3, T cth) {
  T v = (*v2);
  T w = (*v3);
  (*v2) = v + w * cth;
  (*v3) = w + v * cth;
}

// The separate ATen products in the face rotation round before addition.
// Keep that boundary on CPUs and on CUDA devices that contract multiply-add.
inline DISPATCH_MACRO double face_product(double a, double b) {
#ifdef __CUDA_ARCH__
  return __dmul_rn(a, b);
#else
  volatile double product = a * b;
  return product;
#endif
}

// A triangular change of basis followed, for a flux, by lowering its index.
// Load both FP32 components before writing either, including for strided views.
inline DISPATCH_MACRO void rotate_face_components(
    float &normal, float &transverse, double normal_scale, double shear,
    double transverse_scale, double cosine, bool lower) {
  float n = normal_scale * normal;
  float t =
      face_product(shear, normal) + face_product(transverse_scale, transverse);
  normal = lower ? n + face_product(t, cosine) : n;
  transverse = lower ? t + face_product(n, cosine) : t;
}

}  // namespace snap
