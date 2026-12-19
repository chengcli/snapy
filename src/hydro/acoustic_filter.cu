#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "acoustic_filter_dispatch.hpp"

namespace {
using snap::AcousticFilter;

__global__ void acoustic_kernel(AcousticFilter op, AcousticFilter::Pass pass) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < op.nx * op.ny * op.nz) op(k, pass);
}

void acoustic_cuda(const at::Tensor& state, AcousticFilter op,
                   AcousticFilter::Pass pass) {
  c10::cuda::CUDAGuard guard(state.device());
  int blocks = (op.nx * op.ny * op.nz + 127) / 128;
  acoustic_kernel<<<blocks, 128, 0, at::cuda::getCurrentCUDAStream()>>>(op,
                                                                        pass);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

namespace at::native {
REGISTER_CUDA_DISPATCH(call_acoustic_filter, &acoustic_cuda);
}  // namespace at::native
