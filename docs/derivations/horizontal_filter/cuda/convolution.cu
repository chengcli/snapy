// Standalone horizontal periodic tile. See README.md for build instructions.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "operator.cuh"
using namespace snap;
#define OK(x)                                                        \
  do {                                                               \
    auto err = (x);                                                  \
    if (err != cudaSuccess) {                                        \
      fprintf(stderr, "%d %s\n", __LINE__, cudaGetErrorString(err)); \
      exit(1);                                                       \
    }                                                                \
  } while (0)
enum {
  reference,
  fold,
  wind32,
  sparse,
  roll2,
  roll4,
  roll2loop,
  windloop,
  roll2ghost,
  foldloop,
  roll4ghost,
  methods
};
const char *names[] = {"stock",      "fold",     "wind32",    "sparse",
                       "roll2",      "roll4",    "roll2loop", "windloop",
                       "roll2ghost", "foldloop", "roll4ghost"};
constexpr int bs = 128;
int blocks(int n) { return (n + bs - 1) / bs; }
template <class T>
using Op = AcousticFilter<T>;
template <class T>
__global__ void native_step(Op<T> o, typename Op<T>::Pass p) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < o.owned_count()) o.apply_owned(k, p);
}
// Fill only horizontal periodic halos. Packet breadth depends on the scheme.
// No horizontal face corners are needed for the stock schedule.
template <class T>
__global__ void wrap(Op<T> o, T *v, int rows, int depth) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  const int n = o.nx, z = k % o.nz, l = k / o.nz, w = (depth == 1 ? 0 : depth),
            side = 2 * depth;
  int span = side * (2 * n + 2 * w);
  int t = l % span, row = l / span;
  if (row >= rows) return;
  bool xface = t < side * n;
  if (!xface) t -= side * n;
  int across = t % side,
      in = across < depth ? across - depth : n + across - depth;
  int along = t / side - (xface ? 0 : w);
  int x = xface ? in : along, y = xface ? along : in;
  int start = 3 * (o.pitch + o.layer + 1) + z + row * o.cells;
  int u = x < 0    ? x + n
          : x >= n ? x - n
                   : x,
      v0 = y < 0    ? y + n
           : y >= n ? y - n
                    : y;
  v[start + x * o.pitch + y * o.layer] = v[start + u * o.pitch + v0 * o.layer];
}
template <class T>
void halo(Op<T> o, T *p, int rows, int depth, cudaStream_t s) {
  int n = o.nx, span = 2 * depth * (2 * n + (depth == 1 ? 0 : 2 * depth));
  wrap<<<blocks(rows * span * o.nz), bs, 0, s>>>(o, p, rows, depth);
}
template <class T>
__device__ T tri(const T *v, int dx) {
  return T(2) * v[0] + v[dx] + v[-dx];
}
template <class T>
__device__ T five(const T *v, int dx) {
  return T(3) * v[0] + T(2) * (v[dx] + v[-dx]) + v[2 * dx] + v[-2 * dx];
}
template <class T>
__device__ T cross(const T *v, int x, int y) {
  return (v[x] + v[-x]) + (v[y] + v[-y]);
}
template <class T>
__device__ T diag(const T *v, int x, int y) {
  return cross(v, x + y, x - y);
}
template <int kind, class T>
__device__ T tuned(const T *v, int dx, int dy) {
  const T kap = T(.9) * Op<T>::mu;
  T k2 = tri(v, dx), k3 = five(v, dx);
  T xy33 = k3 + T(.5) * (five(v + 3 * dy, dx) + five(v - 3 * dy, dx));
  T xy21 = k2 + T(.5) * (tri(v + dy, dx) + tri(v - dy, dx)) + v[0] +
           T(.5) * (v[2 * dy] + v[-2 * dy]);
  T xy32 = k3 + T(.5) * (five(v + 2 * dy, dx) + five(v - 2 * dy, dx)) + k2 +
           T(.5) * (tri(v + 3 * dy, dx) + tri(v - 3 * dy, dx));
  return (79 * v[0] + 79 * k2 + T(25.5) * xy21 - 8 * k3 - 7 * xy32 -
          22 * xy33) *
         (T(1) / (1024 * kap));
}
template <int kind, class T>
__global__ void gather(Op<T> o, T *u, T *v) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= o.owned_count()) return;
  int i = o.index(k), x = o.pitch, y = o.layer;
  const T *r = o.fields + i;
  if constexpr (kind == fold) {
    constexpr T m = Op<T>::mu, a = 1 - 4 * m, b = m * m * (1 + 3 * a),
                c = m * m * m;
    u[i] = (1 + a + a * a + a * a * a + 4 * b) * r[0] +
           (m * (1 + 2 * a + 3 * a * a) + 9 * c) * cross(r, x, y) +
           b * (cross(r, 2 * x, 2 * y) + 2 * diag(r, x, y)) +
           c * (cross(r, 3 * x, 3 * y) +
                3 * (diag(r, x, 2 * y) + diag(r, 2 * x, y)));
  } else {
    u[i] = tuned<kind>(r, x, y);
    v[i] = tuned<kind>(r, y, x);
  }
}
#include "convolution.cuh"
#include "tiles.cuh"
template <class T>
__global__ void initial(Op<T> o, T *w, T *du, int i0) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= o.cells) return;
  int n = o.cells;
  T phase = T(.0037) * i;
  w[i] = 1 + T(.04) * sin(phase);
  for (int j = 1; j < 4; ++j)
    w[i + j * n] = o.field(j, i) = T(.02) * cos(phase * T(j));
  w[i + 4 * n] = T(1) + T(.08) * sin(T(2.1) * phase);
  // Pseudorandom energy increments of about 1e-4, plus smooth structure.
  unsigned k = i * 2654435761u + i0;
  k ^= k >> 17;
  k *= 2246822519u;
  du[i + 4 * n] =
      T(1e-4) * (T(k) * T(1. / 4294967296.) - T(.5) + T(.75) * cos(phase));
  for (int j = 5; j < o.nvar; j++)
    w[i + j * n] = T(.015) + T(.007) * cos(phase * T(j));
  o.field(o.nvar + 1, i) = 1;
  o.field(o.nvar + 2, i) = 0;
  for (int j = 0; j < o.ntracer; j++)
    o.field(o.nvar + 3 + j, i) = T(.02) + T(.005) * sin(phase);
}
template <class T>
void run(int nx, int nz, bool wet) {
  int n = nx + 6, z = nz + 6, N = n * n * z, b = blocks(nx * nx * nz),
      nv = wet ? 7 : 5, nt = wet ? 1 : 0, rows = nv + 3 + nt;
  size_t size = N * sizeof(T);
  T *p;
  int capacity = rows + nv * 3 + nt + 5;
  OK(cudaMalloc(&p, (size_t)capacity * size));
  OK(cudaMemset(p, 0, (size_t)capacity * size));
  T *du = p + nv * N, *fields = du + nv * N, *change = fields + rows * N,
    *mass = change + nv * N, *ds = mass + N, *u = ds + nt * N, *v = u + N,
    *consts = v + N;
  T cc[9] = {T(2.5), T(3.2), T(4.2), 1, T(1.2), 0, 0, T(-1), T(-3)};
  OK(cudaMemcpy(consts, cc, sizeof(cc), cudaMemcpyHostToDevice));
  Op<T> o{p,
          du,
          consts,
          consts + 3,
          consts + 6,
          fields,
          change,
          mass,
          u,
          v,
          nz,
          nx,
          nx,
          3,
          nv,
          z,
          z * n,
          N,
          T((1 - pow(.7 / 1.7, 2)) / (1 - pow(.7 / 1.8, 2))),
          true,
          nt,
          ds};
  initial<<<blocks(N), bs>>>(o, p, du, 506);
  OK(cudaDeviceSynchronize());
  cudaStream_t s;
  OK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));

  cudaGraphExec_t ex[2][methods];
  cudaEvent_t ev[32], first, last;
  for (auto &a : ev) OK(cudaEventCreate(&a));
  OK(cudaEventCreate(&first));
  OK(cudaEventCreate(&last));
  int index = 0, num[methods] = {};
  const char *key[methods][32];
  bool track = false;
  auto stage = [&](int m) {
    auto mark = [&](const char *part) {
      if (track) {
        key[m][index] = part;
        OK(cudaEventRecordWithFlags(ev[index], s, cudaEventRecordExternal));
        ++index;
      }
    };
    index = 0;
    mark("start");

    OK(cudaMemsetAsync(change, 0, size * (nv + 1 + nt), s));
    native_step<<<b, bs, 0, s>>>(o, Op<T>::project);
    mark("project");
    if (m == reference) {
      halo(o, fields, rows, 1, s);
      mark("halo");
      OK(cudaMemcpyAsync(v, fields, size, cudaMemcpyDeviceToDevice, s));
      mark("copy");
      for (int j = 0; j < 3; ++j) {
        native_step<<<b, bs, 0, s>>>(o, Op<T>::smooth);
        mark("smooth");
        OK(cudaMemcpyAsync(fields, u, size, cudaMemcpyDeviceToDevice, s));
        mark("copy");
        halo(o, fields, 1, 1, s);
        mark("halo");
      }
      native_step<<<b, bs, 0, s>>>(o, Op<T>::transfer);
    } else {
      // These two independent fills can share one communication round.
      halo(o, fields + N, rows - 1, 1, s);
      halo(o, fields, 1, 3, s);
      mark("halo");
      bool old = m == fold || m == foldloop;
      if (old)
        gather<fold><<<b, bs, 0, s>>>(o, u, v);
      else if (m == wind32 || m == windloop)
        gather<wind32><<<b, bs, 0, s>>>(o, u, v);
      else if (m == sparse)
        convolve<1><<<b, bs, 0, s>>>(o, u, v);
      else if (m == roll4 || m == roll4ghost)
        convolve<4><<<blocks(nx * nx * nz / 4), bs, 0, s>>>(o, u, v);
      else
        convolve<2><<<blocks(nx * nx * nz / 2), bs, 0, s>>>(o, u, v);
      mark("gather");
      if (m == roll2ghost || m == roll4ghost) {
        normal_ghosts<<<blocks(4 * nx * nz), bs, 0, s>>>(o, u, v);
        mark("ghost");
      } else {
        halo(o, u, old ? 1 : 2, 1, s);
        mark("halo");
      }
      if (m == roll2loop || m == windloop || m == roll2ghost || m == foldloop)
        faces<true><<<b, bs, 0, s>>>(o, u, old ? u : v);
      else
        faces<false><<<b, bs, 0, s>>>(o, u, old ? u : v);
    }
    mark("pairs");
    num[m] = index;
  };
  std::vector<T> stock_out, wide_out, conv_out, conv4_out;
  if (nx % 4) exit(3);
  for (int m = 0; m < methods; ++m) {
    // Poison both work arrays to catch missing boundary outputs.
    OK(cudaMemsetAsync(u, 0xff, 2 * size, s));
    track = false;
    stage(m);
    OK(cudaStreamSynchronize(s));
    std::vector<T> out((nv + 1 + nt) * N);
    OK(cudaMemcpy(out.data(), change, out.size() * sizeof(T),
                  cudaMemcpyDeviceToHost));
    if (m == reference) stock_out = out;
    if (m == wind32) wide_out = out;
    if (m == roll2loop) conv_out = out;
    if (m == roll4) {
      conv4_out = out;
      split_check(o, out, s);
    }
    bool old = m == reference || m == fold || m == foldloop;
    auto &expected = old ? stock_out : wide_out;
    double drift = 0, err = 0;
    for (int j = 0; j < nv + 1 + nt; ++j) {
      double d2 = 0, r2 = 0, total = 0, absum = 0;
      for (int i = j * N; i < (j + 1) * N; i++) {
        double f = out[i], g = expected[i];
        if (!std::isfinite(f)) {
          fprintf(stderr, "nonfinite %s row %d at cell y=%d x=%d z=%d\n",
                  names[m], j, (i % N) / (n * z), (i % N) / z % n, i % z);
          exit(9);
        }
        d2 += (f - g) * (f - g);
        r2 += g * g;
        total += f;
        absum += fabs(f);
      }
      drift = std::max(drift, fabs(total) / (absum + 1e-90));
      err = std::max(err, sqrt(d2 / (r2 + 1e-90)));
    }
    fprintf(stderr, "check,%d,%d,%d,%s,%.7g,%.7g,%d\n", nx, int(8 * sizeof(T)),
            int(wet), names[m], err, drift,
            int((m == roll2ghost && out == conv_out) ||
                (m == roll4ghost && out == conv4_out)));
    if (err > (sizeof(T) == 4 ? 3.e-5 : 3.e-13)) exit(10);
    for (int instrument = 0; instrument <= 1; instrument++) {
      track = instrument;
      cudaGraph_t g;
      OK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
      stage(m);
      OK(cudaStreamEndCapture(s, &g));
      OK(cudaGraphInstantiate(&ex[instrument][m], g, nullptr, nullptr, 0));
      OK(cudaGraphDestroy(g));
    }
  }
  std::mt19937 rng(745);
  int ord[methods];
  for (int i = 0; i < methods; i++) ord[i] = i;
  int reps = nx >= 192 ? 3 : 12;
  for (int j = -6; j < 23; ++j) {
    std::shuffle(ord, ord + methods, rng);
    for (int m : ord) {
      OK(cudaGraphLaunch(ex[0][m], s));
      OK(cudaEventRecord(first, s));
      for (int t = 0; t < reps; ++t) OK(cudaGraphLaunch(ex[0][m], s));
      OK(cudaEventRecord(last, s));
      OK(cudaGraphLaunch(ex[1][m], s));
      OK(cudaStreamSynchronize(s));
      if (j < 0) continue;
      float us = 0;
      OK(cudaEventElapsedTime(&us, first, last));
      printf("%d,%d,%d,%s,%d,whole,%.5f\n", nx, int(8 * sizeof(T)), int(wet),
             names[m], j, us * 1000 / reps);
      for (int l = 1; l < num[m]; ++l) {
        OK(cudaEventElapsedTime(&us, ev[l - 1], ev[l]));
        printf("%d,%d,%d,%s,%d,%s,%.5f\n", nx, int(8 * sizeof(T)), int(wet),
               names[m], j, key[m][l], us * 1000);
      }
    }
  }
  for (int m = 0; m < methods; m++)
    for (int q = 0; q < 2; ++q) OK(cudaGraphExecDestroy(ex[q][m]));
  for (auto a : ev) OK(cudaEventDestroy(a));
  OK(cudaEventDestroy(first));
  OK(cudaEventDestroy(last));
  OK(cudaStreamDestroy(s));
  OK(cudaFree(p));
  fflush(stdout);
}
template <class K>
void info(const char *name, K k) {
  cudaFuncAttributes a;
  OK(cudaFuncGetAttributes(&a, k));
  int blocks;
  OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k, bs, 0));
  fprintf(stderr,
          "%s registers/thread %d local bytes/thread %zu max resident "
          "blocks/SM %d\n",
          name, a.numRegs, a.localSizeBytes, blocks);
}
int main() {
  cudaDeviceProp d;
  OK(cudaGetDeviceProperties(&d, 0));
  int ratio;
  OK(cudaDeviceGetAttribute(&ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio,
                            0));
  fprintf(stderr, "%s SMs %d threads/SM %d L2 %d clock kHz %d SP:DP %d\n",
          d.name, d.multiProcessorCount, d.maxThreadsPerMultiProcessor,
          d.l2CacheSize, d.clockRate, ratio);
  info("stock32", native_step<float>);
  info("stock64", native_step<double>);
  info("fold32", gather<fold, float>);
  info("fold64", gather<fold, double>);
  info("g32f", gather<wind32, float>);
  info("g32d", gather<wind32, double>);
  info("conv1f", convolve<1, float>);
  info("conv1d", convolve<1, double>);
  info("conv2f", convolve<2, float>);
  info("conv2d", convolve<2, double>);
  info("conv4f", convolve<4, float>);
  info("conv4d", convolve<4, double>);
  info("pairs32", faces<false, float>);
  info("pairs64", faces<false, double>);
  info("loop32", faces<true, float>);
  info("loop64", faces<true, double>);
  puts("n,bits,wet,method,trial,part,us");
  for (int n : {96, 192, 48}) {
    run<float>(n, 26, false);
    run<double>(n, 26, false);
    if (n == 96) {
      run<float>(n, 26, true);
      run<double>(n, 26, true);
    }
  }
}
