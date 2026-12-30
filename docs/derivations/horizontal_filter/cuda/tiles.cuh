// Test one dependency round. For each of four disjoint subdomains, read
// the owned input of its neighbors, including the diagonal one, only once.
// All values beyond the valid input are NaN. No ghost potentials or changes
// are shared between tiles. The test covers the filter after projection.
#include <cstring>
template <class T>
__global__ void tile_packet(Op<T> full, Op<T> sub, int x0, int y0, int rows) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= sub.cells) return;
  int x = (k % sub.layer) / sub.pitch - 3, y = k / sub.layer - 3,
      z = k % sub.pitch;
  if (z < 3 || z >= sub.nz + 3) return;
  int dx = x < 0 ? -x : (x >= sub.nx ? x - sub.nx + 1 : 0);
  int dy = y < 0 ? -y : (y >= sub.ny ? y - sub.ny + 1 : 0);
  int i = ((x0 + x + full.nx) % full.nx + 3) * full.pitch +
          ((y0 + y + full.ny) % full.ny + 3) * full.layer + z;
  sub.field(0, k) = full.field(0, i);
  if (dx + dy <= 1)
    for (int r = 1; r < rows; r++) sub.field(r, k) = full.field(r, i);
}
template <class T>
void split_check(Op<T> full, const std::vector<T>& expected, cudaStream_t s) {
  Op<T> sub = full;
  int n = sub.nx = sub.ny = full.nx / 2;
  sub.layer = (n + 6) * sub.pitch;
  int N = sub.cells = (n + 6) * sub.layer;
  int rows = full.nvar + 3 + full.ntracer, terms = full.nvar + 1 + full.ntracer;
  size_t bytes = size_t(N) * sizeof(T);
  T* buf;
  OK(cudaMalloc(&buf, (rows + terms + 2) * bytes));
  sub.fields = buf;
  sub.change = buf + rows * N;
  sub.mass = sub.change + sub.nvar * N;
  sub.ds = sub.mass + N;
  T* u = sub.change + terms * N;
  T* v = u + N;
  int errors = 0, count = 0;
  for (int y0 : {0, n})
    for (int x0 : {0, n}) {
      OK(cudaMemsetAsync(buf, 0xff, (rows + terms + 2) * bytes, s));
      OK(cudaMemsetAsync(sub.change, 0, terms * bytes, s));
      tile_packet<<<blocks(N), bs, 0, s>>>(full, sub, x0, y0, rows);
      convolve<4><<<blocks(n * n * sub.nz / 4), bs, 0, s>>>(sub, u, v);
      normal_ghosts<<<blocks(4 * n * sub.nz), bs, 0, s>>>(sub, u, v);
      faces<false><<<blocks(n * n * sub.nz), bs, 0, s>>>(sub, u, v);
      OK(cudaStreamSynchronize(s));
      std::vector<T> h(terms * N);
      OK(cudaMemcpy(h.data(), sub.change, terms * bytes,
                    cudaMemcpyDeviceToHost));
      for (int row = 0; row < terms; ++row)
        for (int j = 0; j < n; ++j)
          for (int i = 0; i < n; ++i) {
            int a = row * N + (j + 3) * sub.layer + (i + 3) * sub.pitch + 3;
            int b = row * full.cells + (j + 3 + y0) * full.layer +
                    (i + 3 + x0) * full.pitch + 3;
            for (int k = 0; k < sub.nz; k++) {
              count++;
              errors +=
                  std::memcmp(&h[a + k], &expected[b + k], sizeof(T)) != 0;
            }
          }
    }
  OK(cudaFree(buf));
  fprintf(stderr, "tiles,%d,%d,%d,%d,%d\n", full.nx, int(8 * sizeof(T)),
          full.ntracer, count, errors);
  if (errors) exit(11);
}
