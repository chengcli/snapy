// Fixed two-output convolution on one horizontal plane. h(a,b) below
// denotes a sum over the distinct signs of (a,b). For Gx the integer
// weights, indexed by |dy|, |dx|, are
// 754    94  -148    0
// 102    51     0    0
//   9   -28   -14    0
// -160 -102   -44    0
// Gy uses the transpose. Share common sums. Along y, a thread can
// reuse loaded columns and +/- x sums for J consecutive output rows.
template <int J, bool U = true, bool V = true, class T>
__device__ __forceinline__ void stencil(const T* __restrict__ a,
                                        T* __restrict__ u, T* __restrict__ v,
                                        int x, int y) {
  constexpr T scale = T(1) / (T(4096) * T(.9) * Op<T>::mu);
  T sum[4][J + 6];
#pragma unroll
  for (int j = 0; j < J + 6; ++j) {
    const T* p = a + (j - 3) * y;
    if (U || (j >= 1 && j < J + 5)) {
      sum[0][j] = p[0];
      sum[1][j] = p[-x] + p[x];
      sum[2][j] = p[-2 * x] + p[2 * x];
    }
    if (V && j >= 1 && j < J + 5) sum[3][j] = p[-3 * x] + p[3 * x];
  }
#pragma unroll
  for (int j = 0; j < J; ++j) {
    int k = j + 3;
    auto h = [&](int dx, int dy) { return sum[dx][k - dy] + sum[dx][k + dy]; };
    T ax = sum[1][k], bx = sum[2][k], ay = h(0, 1), by = h(0, 2);
    T common = T(754) * sum[0][k] + T(51) * h(1, 1) - T(14) * h(2, 2);
    if constexpr (U)
      u[j * y] = scale * (common + T(94) * ax + T(102) * ay - T(148) * bx +
                          T(9) * by - T(160) * h(0, 3) - T(28) * h(1, 2) -
                          T(102) * h(1, 3) - T(44) * h(2, 3));
    if constexpr (V)
      v[j * y] = scale * (common + T(94) * ay + T(102) * ax - T(148) * by +
                          T(9) * bx - T(160) * sum[3][k] - T(28) * h(2, 1) -
                          T(102) * h(3, 1) - T(44) * h(3, 2));
  }
}
template <int J, class T>
__global__ void convolve(Op<T> o, T* u, T* v) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= o.owned_count() / J) return;  // tile height divisible by J
  int s = o.nx * o.nz;
  int i = o.index(k + (k / s) * (J - 1) * s);
  stencil<J>(o.fields + i, u + i, v + i, o.pitch, o.layer);
}
// One-round alternative. Reconstruct only the normal component on each
// exterior face. Its normal radius is two, so three halo layers suffice.
// No tangential output is read from the exterior in the next kernel.
template <class T>
__global__ void normal_ghosts(Op<T> o, T* u, T* v) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= 2 * (o.nx + o.ny) * o.nz) return;
  int z = k % o.nz, t = k / o.nz, base = 3 * (o.layer + o.pitch + 1) + z;
  if (t < 2 * o.ny) {
    int i = base + (t % o.ny) * o.layer + (t < o.ny ? -1 : o.nx) * o.pitch;
    stencil<1, true, false>(o.fields + i, u + i, v + i, o.pitch, o.layer);
  } else {
    t -= 2 * o.ny;
    int i = base + (t % o.nx) * o.pitch + (t < o.nx ? -1 : o.ny) * o.layer;
    stencil<1, false, true>(o.fields + i, u + i, v + i, o.pitch, o.layer);
  }
}
// Use identical donor, clipping and flux arithmetic in each case. Also
// time a non-unrolled loop independently of the convolution change.
template <bool Loop, class T>
__global__ void faces(Op<T> o, const T* u, const T* v) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= o.owned_count()) return;
  int i = o.index(k);
  if constexpr (Loop) {
#pragma unroll 1
    for (int d = 2; d < 6; ++d)
      o.directed(d < 4 ? u : v, i, o.adjacent(i, d), T(.9) * Op<T>::mu);
  } else {
    for (int d = 2; d < 6; ++d)
      o.directed(d < 4 ? u : v, i, o.adjacent(i, d), T(.9) * Op<T>::mu);
  }
}
