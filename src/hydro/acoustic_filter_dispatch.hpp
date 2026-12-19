#pragma once

#include <ATen/native/DispatchStub.h>

#include "acoustic_filter.h"

namespace at::native {
using acoustic_fn = void (*)(const at::Tensor&, snap::AcousticFilter,
                             snap::AcousticFilter::Pass);
DECLARE_DISPATCH(acoustic_fn, call_acoustic_filter);
}  // namespace at::native
