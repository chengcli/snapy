// The two pieces the face_flux output adds to a stage: the register's step part
// (sed1) and the ledger of the EOS limiter's in-place corrections (eoscorr).
#include <gtest/gtest.h>
#include <snap/snap.h>
#include <yaml-cpp/yaml.h>

#include <fstream>
#include <snap/diagnostics/limiter_ledger.hpp>
#include <snap/hydro/flux_register.hpp>
#include <snap/mesh/meshblock.hpp>
#include <snap/output/face_flux_output.hpp>

// tests
#include "cuda_test_gate.hpp"

using namespace snap;

namespace {

std::vector<harp::IntegratorWeight> stages(std::string const& type) {
  auto op = harp::IntegratorOptionsImpl::create();
  op->type() = type;
  return harp::IntegratorImpl(op).stages;
}

double value(torch::Tensor const& t, int row, int i) {
  return t[row][0][0][i].item<double>();
}

//! a single column (vapor, cloud, rain) with the limiter and a face_flux output
MeshBlock column(Variables& vars, std::string const& scheme, bool redo,
                 bool nucleation, torch::Device device) {
  auto d = YAML::LoadFile("test_fix_vapor_volume.yaml");
  if (!nucleation) d["reactions"].remove(0);
  d["geometry"]["type"] = "cartesian";
  d["geometry"]["bounds"] = YAML::Load(
      "{x1min: 0., x1max: 8.e3, x2min: 0., x2max: 1., x3min: 0., x3max: 1.}");
  d["geometry"]["cells"]["nghost"] = 3;
  d["integration"] = YAML::Load("{type: rk3, cfl: 0.5, ncycle_out: 0}");
  d["integration"]["type"] = scheme;
  d["outputs"] = YAML::Load("[{type: face_flux, dt: 1.}]");
  std::string path = "test_face_flux_ledger.yaml";
  std::ofstream(path) << d;
  auto op = MeshBlockOptionsImpl::from_yaml(path);
  op->redo(redo);
  op->basename("face_flux_ledger");
  auto block = MeshBlock(op);
  block->to(device, torch::kFloat64);
  auto co = block->pcoord->options;
  auto w = torch::zeros(
      {block->phydro->peos->nvar(), co->nc3(), co->nc2(), co->nc1()},
      torch::dtype(torch::kFloat64).device(device));
  w[IDN].fill_(1.16);
  w[IPR].fill_(1.e5);
  w[ICY].fill_(0.01);
  vars["hydro_w"] = w;
  block->initialize(vars);
  return block;
}

}  // namespace

TEST(StepPart, takes_the_scale_and_the_fold_of_the_total) {
  auto w = stages("rk3");
  FluxRegister reg;
  reg.reset(7, {1, 1, 5}, {true, false, false}, torch::kFloat64, {});
  EXPECT_FALSE(reg.step_part(1, "sedimentation").defined());
  reg.request_step_field(1);
  reg.request_step_part(1, "sedimentation");
  reg.begin_step();
  auto sed = torch::zeros({7, 1, 1, 5}, torch::kFloat64), all = sed.clone();
  double const dt = 0.3;
  for (int s = 0; s < 3; ++s) {
    reg.begin_stage(s, w[s]);
    auto fall = -torch::rand({2, 1, 1, 5}, torch::kFloat64),
         keep = torch::rand({1, 1, 5}, torch::kFloat64);
    reg.slot(1, "riemann").fill_(1. + s);
    reg.post_slot(1, "riemann");
    reg.add(1, "sedimentation", {5, 6}, fall);
    reg.scale(1, "positivity.withhold", {5, 6}, keep);
    reg.add(1, "vic.mass_species", {5, 6}, torch::ones_like(fall));
    reg.end_stage(dt);
    auto T = torch::full_like(all, 1. + s), P = torch::zeros_like(all);
    T.narrow(0, 5, 2).add_(fall).mul_(keep).add_(1.);
    P.narrow(0, 5, 2).copy_(fall * keep);
    all = w[s].wght1() * all + w[s].wght2() * dt * T;
    sed = w[s].wght1() * sed + w[s].wght2() * dt * P;
  }
  EXPECT_TRUE(torch::allclose(reg.step_field(1), all, 1e-15, 0.));
  EXPECT_TRUE(torch::allclose(reg.step_part(1, "sedimentation"), sed, 1e-15));
  EXPECT_LT(sed.sum().item<double>(), 0.);
  reg.rollback();
  EXPECT_EQ(reg.step_part(1, "sedimentation").abs().max().item<double>(), 0.);
}

TEST(StepPart, an_accepted_amount_is_weighed_by_no_stage) {
  auto w = stages("rk3");
  FluxRegister reg;
  reg.reset(5, {1, 1, 4}, {true, false, false}, torch::kFloat64, {});
  reg.begin_step();
  for (int s = 0; s < 3; ++s) {
    reg.begin_stage(s, w[s]);
    reg.end_stage(1.);
  }
  // a replayed step leaves the host stage at the last capture's
  reg.monitor().begin_stage(0);
  reg.accepted_amount("eos.limiter", torch::ones({5, 1, 1, 4}, torch::kFloat64),
                      AmountKind::floor);
  auto a = reg.monitor().amounts("eos.limiter");
  EXPECT_TRUE(torch::equal(a, torch::full({5}, 4., torch::kFloat64)));
}

TEST(LimiterLedger, weighs_each_call_by_the_combines_after_it) {
  for (std::string type : {"rk1", "euler", "rk2", "rk3", "rk3s4"}) {
    auto w = stages(type);
    int n = static_cast<int>(w.size());
    // u carried through the combines, u <- w0 u0 + w1 u, with one unit added at
    // one site: what arrives at the end is that site's weight
    for (int stage = 0; stage < n; ++stage)
      for (auto site : {LimiterLedger::kEntry, LimiterLedger::kCombine}) {
        double u = 0.;
        for (int s = 0; s < n; ++s) {
          if (s == stage && site == LimiterLedger::kEntry) u += 1.;
          u = w[s].wght1() * u;
          if (s == stage && site == LimiterLedger::kCombine) u += 1.;
        }
        LimiterLedger ledger(w, 6, {1, 1, 2});
        EXPECT_DOUBLE_EQ(ledger.weight(site, stage), u) << type << stage;
        auto state = torch::zeros({6, 1, 1, 2}, torch::kFloat64);
        for (int repeat = 0; repeat < 3; ++repeat) {  // warm-ups and a replay
          state.zero_();
          ledger.before(site, stage, state);
          state[ICY].fill_(1.);
          ledger.after(site, stage, state);
        }
        ledger.accept(torch::full({1, 1, 2}, 2., torch::kFloat64),
                      {torch::indexing::Slice()});
        EXPECT_DOUBLE_EQ(value(ledger.step(), 1, 0), u) << type << stage;
        EXPECT_EQ(value(ledger.step(), 0, 0), 0.);
        EXPECT_DOUBLE_EQ(ledger.amount()[1].item<double>(), 4. * u);
      }
  }
}

TEST(LimiterLedger, state_weights_that_miss_one_are_refused) {
  // as pyharp 2.6.5 ended rk3: 1/3 and 2/3 as doubles do not sum to 1
  auto w = stages("rk3");
  w[2].wght0(1. / 3.).wght1(2. / 3.);
  EXPECT_THROW(LimiterLedger(w, 6, {1, 1, 1}), std::exception);
}

TEST(LimiterLedger, a_retry_drops_the_attempt_and_keeps_the_restore) {
  LimiterLedger ledger(stages("rk2"), 6, {1, 1, 1});
  auto state = torch::zeros({6, 1, 1, 1}, torch::kFloat64);
  auto vol = torch::ones({1, 1, 1}, torch::kFloat64);
  std::vector<torch::indexing::TensorIndex> all = {torch::indexing::Slice()};
  for (int attempt = 0; attempt < 2; ++attempt) {
    ledger.before(LimiterLedger::kEntry, 0, state);
    state[ICY].add_(100.);
    ledger.after(LimiterLedger::kEntry, 0, state);
    ledger.rollback();
    ledger.restore_before(state);
    state[ICY].add_(0.25);
    ledger.restore_after(state);
  }
  ledger.accept(vol, all);
  EXPECT_EQ(value(ledger.step(), 1, 0), 0.5);  // two restores, once each
  ledger.accept(vol, all);
  EXPECT_EQ(value(ledger.step(), 1, 0), 0.);
}

//! every site of a run, in the cell it repaired: a negative vapor (cell 5) that
//! the cells below repay
void every_site(torch::Device device) {
  int const cell = 5;
  auto spoil = [&](Variables& vars) {
    vars.at("hydro_u")[ICY].select(-1, cell).fill_(-1.e-3);
  };
  for (std::string scheme : {"rk1", "rk2", "rk3", "rk3s4"}) {
    Variables vars;
    auto block = column(vars, scheme, false, false, device);
    int n = block->pintg->stages.size();
    spoil(vars);
    block->make_outputs(vars, 0.);
    for (int s = 0; s < n; ++s) block->forward(vars, 1.e-3, s);
    auto slots = block->limiter_ledger->storage().clone();
    EXPECT_NEAR(value(slots[0], 1, cell), 1.e-3, 1e-12) << scheme << " entry";
    for (int s = 0; s < n; ++s) {
      // the combine brings the unlimited u0 back with weight w0
      double back = block->pintg->stages[s].wght0() * 1.e-3;
      double got = value(slots[2 * s + 1], 1, cell);
      if (back > 0.)
        EXPECT_GT(got, 0.) << scheme << " combine " << s;
      else
        EXPECT_EQ(got, 0.) << scheme << " combine " << s;
    }
    ASSERT_EQ(block->check_redo(vars), 0);
    // the cell's budget: 1 km cells of unit face area, u_start = -1.e-3
    auto S = block->phydro->flux_register().step_field(1);
    double out = (value(S, ICY, cell + 1) - value(S, ICY, cell)) / 1.e3;
    EXPECT_NEAR(value(block->limiter_ledger->step(), 1, cell),
                value(vars.at("hydro_u"), ICY, cell) + 1.e-3 + out, 1e-17)
        << scheme;
  }

  {  // the redo's restore
    Variables vars;
    auto block = column(vars, "rk3", true, false, device);
    spoil(vars);
    block->make_outputs(vars, 0.);
    int attempts = 0, err = 1;
    while (err == 1) {
      ++attempts;
      for (int s = 0; s < 3; ++s) block->forward(vars, 1.e-3, s);
      err = block->check_redo(vars);
      if (err == 1)
        EXPECT_EQ(block->limiter_ledger->storage().abs().max().item<double>(),
                  0.);
    }
    ASSERT_EQ(err, 0);
    EXPECT_EQ(attempts, 2);
    EXPECT_EQ(block->limiter_ledger->storage().abs().max().item<double>(), 0.);
    EXPECT_NEAR(value(block->limiter_ledger->step(), 1, cell), 1.e-3, 1e-15);
  }

  {  // with a nucleation: the call before the saturation adjustment comes right
     // after the last combine's, so it finds nothing to do
    Variables vars;
    auto block = column(vars, "rk3", false, true, device);
    spoil(vars);
    block->make_outputs(vars, 0.);
    for (int s = 0; s < 3; ++s) block->forward(vars, 1.e-3, s);
    auto slots = block->limiter_ledger->storage();
    EXPECT_GT(value(slots[0], 1, cell), 0.);
    EXPECT_GT(value(slots[5], 1, cell), 0.);
    EXPECT_EQ(slots[6].abs().max().item<double>(), 0.);
    ASSERT_EQ(block->check_redo(vars), 0);
  }
}

TEST(LimiterLedger, every_site_of_a_run_is_booked_cpu) {
  every_site(torch::kCPU);
}

TEST(LimiterLedger, every_site_of_a_run_is_booked_cuda) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "no CUDA device";
  every_site(torch::Device(torch::kCUDA, 0));
}

TEST(FaceFluxOutput, no_output_leaves_no_storage) {
  for (bool on : {true, false}) {
    auto d = YAML::LoadFile("test_fix_vapor_volume.yaml");
    if (on) d["outputs"] = YAML::Load("[{type: face_flux, dt: 1.}]");
    std::ofstream("test_face_flux_ledger.yaml") << d;
    auto block = MeshBlock(
        MeshBlockOptionsImpl::from_yaml("test_face_flux_ledger.yaml"));
    auto& freg = block->phydro->flux_register();
    EXPECT_EQ(block->limiter_ledger != nullptr, on);
    auto const& names = freg.monitor().amount_names();
    EXPECT_EQ(std::count(names.begin(), names.end(), "eos.limiter"), on);
    freg.begin_step();
    EXPECT_EQ(freg.has_step_field(1), on);
    EXPECT_TRUE(freg.step_part_storage().empty());  // nothing settles here
  }
}
