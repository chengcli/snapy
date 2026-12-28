# Density over reference pressure in the explicit x1 reconstruction (#494)

`dynamics/reconstruct/vertical/density-over-reference-pressure: true`, off by
default. It is for the explicit vertical step only and does not settle #494:
the column solve keeps the error, and is worse with this form.

## The error and the change

With x1 gravity, the well-balanced reconstruction subtracts a hydrostatic
reference from density and pressure, limits what is left, and adds the
reference back at the faces. The density reference of a cell is
`p_ref (rho / p)` of the same cell. It contains any jump in temperature or
composition. At the faces it is interpolated without a limiter, so the limiter
never sees the jump.

| | Default | With the key |
|---|---|---|
| limited in the cell | `rho - p_ref (rho / p)` | `rho / p_ref` |
| density at the face | limited value + interpolated reference | limited value x `p_f` |

`p_ref` and `p_f` are the hydrostatic reference pressures of the cell and the
face. They and the pressure reconstruction are unchanged. The jump now stays in
the limited quantity, and the hydrostatic slope stays in `p_ref` and `p_f`. There
is no column mean, so a column split in x1 needs no extra sum.

`scale: true` is required. The `weno5` weights carry an absolute 1e-6, and
`rho / p_ref` is itself of order 1e-6, so unscaled weights would not see the jump.
This follows from the code; it was not run.

## Verdict under the saved rule: FAIL, 410 of 415

The form was scored with a rule saved before any scored run ("rule 4", SHA-256
`09e914368df710c5b8a8e603d05990347f0dc641e917782bbfa45bb866f3252e`). The runs were
CPU, FP64, at cshsgy/snapy `bede14e9930a65ac6919b5128e00b9555191436a` plus a
private patch. The rule, the patch, every run and the scoring script are in
[the study notes](https://github.com/jihenghu/snapy/tree/74a2ae4cad650eddcd70cea6f4f7dc5b5f732aac/notes/494-density-reference).

The form was chosen after an earlier one, with a column mean, had failed its own
rule in 16 of 228 comparisons.

Five comparisons miss their limit:

| Missed | Default | With the key | Limit |
|---|---|---|---|
| order, temperature, smooth wave, vapour 0.30: finest two / fitted | 2.23 / 2.08 | 1.99 / 1.94 | default - 0.1 |
| order, density, same case | 2.24 / 2.10 | 1.99 / 1.93 | default - 0.1 |
| order, temperature, vapour 0.30 +- 0.10 | 2.10 / 2.12 | 2.00 / 1.95 | default - 0.1 |
| order, density, same case | 2.12 / 2.13 | 1.99 / 1.84 | default - 0.1 |
| last wind, isothermal 150 K column at rest, g = -25 m/s2, one of three seeds | 0.00103 m/s | 0.00103 m/s | 0.00022 m/s |

The wind miss is the same with the key off. It is not fixed here and has its own
issue, #497.

### Recorded exception to the order limit

The rule was amended on 2026-12-28, **after scoring**, as a condition of CANOE-245. The
[amended rule](https://github.com/jihenghu/snapy/blob/74a2ae4cad650eddcd70cea6f4f7dc5b5f732aac/notes/494-density-reference/rule-4.md)
(SHA-256 `a6f92827480267f08d951d6eec55b1057c125c211a9657b94065acd5a0af31ee`) keeps the
original text and adds the order range below as a recorded exception. No other limit is
changed, nothing was scored again, and **the verdict stays FAIL, 410 of 415**.
`--case order` checks the range:

- **With the key:** 1.84 to 2.00, over temperature and density, the finest two
  grids and the fit over 192 to 1536 layers, both vapour cases.
- **Default, same cases:** 2.08 to 2.24.
- **Size of the error:** at most 1.2 times the default's at every resolution, as in
  the saved rule. It is smaller at every resolution tested, by a factor of 8 to 38.

An order outside the range, on either side, fails the test.

## Results of the scored runs

Largest departure from the starting temperatures over the run, K, with gravity and
three seeds:

| Case | Default | With the key |
|---|---|---|
| moving temperature jumps, uniform vapour | 6.4 to 208 | 0.0072 to 0.042 |
| the same on stretched layers | 20 to 209 | 0.014 to 0.028 |
| temperature and vapour jump together | 0.87 to 264 | 0.031 to 0.145 |
| 2-D, jump of varying height | 6.7 to 9.1 | 0.36 to 0.42 |
| composition contact at rest | 0.0066 to 0.092 | 8e-6 to 7e-5 |
| **composition contact drifting at 0.5 m/s** | 68 and 128 | **6.3 and 8.9** |

The last row meets its limit only because the limit is relative to today's error.
**A drifting composition contact is improved, not repaired:** the 6.3 and 8.9 K that
remain still need the face-temperature closure (Sihe's work, CANOE-243). The study's other
runs combined this form with a face-temperature closure that is not on main. They
are part of the 415 comparisons and say nothing about main.

**With the column solve the form is worse than the default** in all nine cases run
(110 s steps, with the key of #454 on). An 0.80/0.05 vapour contact at rest reaches
9.2 to 9.5 K, against at most 0.0013 K with the default. A 0.90/0.05 contact reaches
69 to 202 K, against 0.008 to 13.5 K. The key therefore refuses any implicit scheme.

## At this change

`bede14e9` is not an ancestor of main. It is main
`5c9370f02d5034fec7521b1c0c0f11aec6ca56de` plus ten commits that add the
face-temperature closure. The patch was ported to main without that closure: the
numerical part is the same, the refusals are wider. All numbers here are CPU, FP64.

- **The scored runs repeated:** 239 of the 415 comparisons are without the closure, and
  all five misses are among them. Their 394 runs, repeated with this change on main,
  give the study's values in every recorded number, so 234 of 239 meet their limit
  and the same five miss.
- **RED/GREEN** (`--case jump`, limit 0.1 K):

| Moving jump | Main | With the key |
|---|---|---|
| 250/348 K, g = -10 m/s2 | 28.36 | 0.0069 |
| 348/250 K, g = -10 | 13.18 | 0.0090 |
| 250/348 K, g = -0.001 | 25.52 | 0.0055 |
| 348/250 K, g = -0.001 | 11.49 | 0.0073 |
| 200/500 K at -80 m/s, g = -10 | 188.5 | 0.019 |

- **Key off:** bitwise equal to main in 10 of 10 runs, seven explicit (1-D, stretched,
  2-D, split in x1, split in x2) and three with the column solve (schemes 1 and 9).
- **Split grid with the key** (`--case split`): 2 and 4 blocks in x2, and 2 in x1,
  agree with one block within 1e-9 K and 1e-9 m/s, the limits of the test. Measured: no
  difference for the x2 splits, 2.1e-12 K and 1.1e-11 m/s for the x1 split. A separate
  run with 2 processes, one x2 block each, showed no difference either.
- **Restart with the key** (`--case restart`): a run resumed from a restart file equals the
  uninterrupted run bit for bit, for the 1-D jump and for the 2-D jump on 2 x 2 blocks,
  40 steps before and 40 after. The limit is zero and was set before the first run: the
  file holds the FP64 state itself, a stage takes nothing from earlier steps, and each
  block runs on one thread. A separate run with 2 processes, one x2 block each, is also equal.
- **Restart with another key setting:** the file does not record the key, so **the deck that
  resumes decides**, without a message, as for the other reconstruction settings. The resumed
  run equals, bit for bit, a block with that setting given the same state in memory. It
  leaves the uninterrupted run by 7 to 64 K, so keep the key in the deck when resuming.
- `equation-of-state/limiter: false` and `face-event-counts: true` leave the state of a
  moving jump bitwise unchanged.

## Refused

The key is refused by name when the block is built, and again at every stage, so an
option changed from Python on a built block is caught too. `--case refusals` checks
each of these against a deck that builds with the key off, unless marked:

- `implicit-scheme` other than 0; an integrator other than `rk3`;
- `perturbation`, `perturbation-flux`, `anomaly`, `float32`, `conversion-order: 4`,
  `wb-wall-clamp: false`, `flux-covariance: false`, `x1-mass-covariance`,
  `acoustic-filter`, `disable-flux-x1`, `-x2` or `-x3` (x2 tested);
- sedimentation, cloud species, passive scalars, any equation of state but
  `ideal-moist`, any Riemann solver but `hllc`;
- a vertical reconstruction other than `weno5` with `scale` and `shock` true; in
  2-D the same for the horizontal one; the key under `horizontal`;
- every forcing but `const-gravity` (`coriolis`, `diffusion`, `body-heat`, `bot-heat`,
  `top-cool`, `relax-bot-temp`, `top-sponge-lyr` and a user forcing tested; the other
  ones share the same check); `grav1` above 0, `grav2` or `grav3` not 0,
  `non-hydrostatic` below 1;
- any grid but Cartesian; 3-D; periodic x1, x1 ends that are not reflecting; in
  2-D, x2 ends that are not periodic; an embedded boundary;
- the key switched on or off on a built block;
- any device but the CPU, at the first stage. `--case cuda` tests this on a CUDA
  build with a device, and is skipped elsewhere.

The study named two paths as neither refused nor tested:

1. **Other options changed from Python after the build**, such as the implicit
   scheme: now **refused**, by the check at every stage.
2. **A split in x2:** now **tested**, `--case split`.

## Limits

- CPU and FP64 only. **CUDA is refused, not supported**, and the refusal has not been
  run on a CUDA device by the author.
- Without x1 gravity the key does nothing, but the refusals still apply.
- Not run: a lasting wind, long 2-D runs, the cost at this change. The study
  measured no slowdown (-5 % in 1-D; the 2-D change was within the scatter).

## Commands

```sh
ctest --test-dir build/tests -R '^test_x1_density_over_pressure_' --output-on-failure
# the default reference on the same cases: must fail
python tests/test_x1_density_over_pressure.py --case jump --without-key
```
