// external
#include <gtest/gtest.h>
#include <torch/torch.h>

// snap
#include <snap/implicit/implicit_dispatch.hpp>

#include "cuda_test_gate.hpp"

// The passive-scalar donor cap of the implicit transfer must count what a
// cell receives through the face above before it limits what the cell sends
// through the face below (#484), and a cell the explicit update left SHORT
// must fill its shortfall from that inflow before it passes anything on. A
// tracer that varies with height sees both; a uniform one sees neither.
// Three cells of unit volume; P(i) is the transfer through the face between
// cells i-1 and i, negative = downward; held(i) is the cell's tracer content
// after the explicit update, signed.
//
// These call donor_cap alone. At 9e9dd11f the downward case already passed
// here, because the fault was the caller's cut of the content at zero in
// carry_implicit_transfer, before donor_cap saw it (test_tracer_shortfall
// covers that path with full steps); the upward case failed here, because
// donor_cap started the upward limit from the signed content and turned a
// 0.15 upward request into a -0.1 downward send.

namespace {

void downward_fills_the_shortfall_first(torch::Device dev) {
  auto opt = torch::dtype(torch::kFloat64).device(dev);
  auto held = torch::tensor({0.2, -0.1, 1.0}, opt).view({1, 1, 1, 3});
  // 0.15 asked down through both faces
  auto P = torch::tensor({0.0, -0.15, -0.15}, opt).view({1, 1, 1, 3});
  at::native::donor_cap(dev.type(), P, held, 0, 2);
  auto p = P.cpu().flatten();
  EXPECT_NEAR(p[2].item<double>(), -0.15, 1e-12);  // cell 2 holds 1
  // cell 1 holds -0.1, receives 0.15: it may send on 0.05, not 0.15
  EXPECT_NEAR(p[1].item<double>(), -0.05, 1e-12);
  auto end = held.cpu().flatten() + torch::tensor({-p[1].item<double>(),
                                                   p[1].item<double>() - p[2].item<double>(),
                                                   p[2].item<double>()});
  EXPECT_GE(end[1].item<double>(), 0.0);
}

void upward_starts_from_the_cut_content(torch::Device dev) {
  auto opt = torch::dtype(torch::kFloat64).device(dev);
  auto held = torch::tensor({-0.1, 0.2, 1.0}, opt).view({1, 1, 1, 3});
  auto P = torch::tensor({0.0, 0.15, 0.15}, opt).view({1, 1, 1, 3});
  at::native::donor_cap(dev.type(), P, held, 0, 2);
  auto p = P.cpu().flatten();
  EXPECT_NEAR(p[1].item<double>(), 0.0, 1e-12);   // a short cell sends nothing up
  EXPECT_NEAR(p[2].item<double>(), 0.15, 1e-12);  // cell 1 holds 0.2
}

}  // namespace

TEST(donor_cap, downward_fills_the_shortfall_first_cpu) {
  downward_fills_the_shortfall_first(torch::kCPU);
}

TEST(donor_cap, upward_starts_from_the_cut_content_cpu) {
  upward_starts_from_the_cut_content(torch::kCPU);
}

TEST(donor_cap, downward_fills_the_shortfall_first_cuda) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "CPU build or no CUDA device";
  downward_fills_the_shortfall_first(torch::kCUDA);
}

TEST(donor_cap, upward_starts_from_the_cut_content_cuda) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "CPU build or no CUDA device";
  upward_starts_from_the_cut_content(torch::kCUDA);
}
