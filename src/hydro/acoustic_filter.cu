#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "acoustic_filter_dispatch.hpp"

namespace {
using snap::AcousticFilter;

__global__ void acoustic_kernel(AcousticFilter op, AcousticFilter::Pass pass) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < op.owned_count()) op.apply_owned(k, pass);
}

// Keep the peer-index array and its register cost out of the owned-cell
// kernel, including on the original four-round path.
__global__ void acoustic_halo_kernel(AcousticFilter op) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < op.count()) op.smooth_halo(k);
}

void acoustic_cuda(const at::Tensor& state, AcousticFilter op,
                   AcousticFilter::Pass pass) {
  c10::cuda::CUDAGuard guard(state.device());
  int blocks = (op.count() + 127) / 128;
  auto stream = at::cuda::getCurrentCUDAStream();
  if (op.region == AcousticFilter::halo)
    acoustic_halo_kernel<<<blocks, 128, 0, stream>>>(op);
  else
    acoustic_kernel<<<blocks, 128, 0, stream>>>(op, pass);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

namespace at::native {
REGISTER_CUDA_DISPATCH(call_acoustic_filter, &acoustic_cuda);
}  // namespace at::native
