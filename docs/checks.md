# How sqzcomb is checked

What the automated tests compare against and how closely, and the
corrections made in past versions. Back to the [README](../README.md).

## How the results are checked

414 automated tests run on every push and pull request, on Python 3.9,
3.10, 3.11, 3.12, 3.13 and 3.14, and once more on Python 3.10 with the
oldest versions the package allows (NumPy 1.22.0, SciPy 1.10.0, QuTiP
4.7.0). The five QuTiP tests are skipped when QuTiP is not installed,
which is the case in the main matrix; they run in the oldest-versions
job. The numerical checks compare the package with a closed-form
result, an exact identity, or a second, independent calculation; none
compares against a number stored from an earlier run. The main ones,
with the tolerances the tests use:

**Output spectra**

- A passive cavity returns vacuum (0.5) at 10 random couplings,
  frequencies and phases, to 1e-12; with thermal baths at `n_bar`,
  exactly `(2 n_bar + 1)/2` on a grid of couplings, frequencies and
  phases, to 1e-12.
- The single parametric mode matches the closed form
  `0.5 (1 - 4 eta mu / ((1 + mu)^2 + omega^2))` to a relative 1e-10.
- At critical coupling and `mu = 0.9999` the detected squeezing lies
  between -3.011 and -2.99 dB; with full extraction at `mu = 0.99` it
  is below -20 dB.
- With thermal inputs the parametric spectrum is `(2 n_bar + 1)` times
  the vacuum one, to 1e-12; a hot-loss / cold-port case matches a
  hand-derived formula to 1e-12; the Bose function equals 1 exactly
  where `h f = k_B T ln 2` (1e-12).
- The LLE solver's free decay matches `exp(-t)` (relative 1e-3), and
  its flat state matches the cubic root (relative 1e-4).

**Best quadrature angle (new in 0.14)**

- `optimal_quadrature` equals the eigenvalues of the 2x2 output
  covariance block from `output_covariance_xxpp` (a separate code
  path) to 1e-12, and its angle equals the eigenvector's to 1e-9, for
  a detuned squeezer with a complex gain and for the pumped line of a
  comb; through the molecule's port with `J = 0` it equals the
  single-mode closed forms (relative 1e-12). An angle scan never goes
  below it, and misses it by no more than the grid allows
  (`2 r (dphi/2)^2`). For the twin beam, `E_N = -ln(2 V_min)` now
  holds to 1e-10 (the scan-based test needed 1e-6).

**New in 0.15**

- `optimal_band_quadrature` equals the smallest eigenvalue, and its
  angle the eigenvector, of the band average of the 2x2 output
  covariance blocks from `output_covariance_xxpp` (a separate code
  path), to 1e-12 and 1e-9, with equal and with random weights; no
  angle of a 181-angle scan does better on the band. With a real gain
  and no detuning it gives `pi/2` and the closed form at every
  frequency (1e-12), and with one frequency, or all weight on one, it
  gives that frequency's `optimal_quadrature` (1e-14).
- `optimal_quadrature` now builds the output matrix once per frequency;
  its results equal the per-angle calls of 0.14 exactly (tested with
  `==`).
- With `calib_sigma_db`, the error bars of `fit_noise_spectra` and
  `plan_noise_measurement` equal `(J^T C^-1 J)^-1` built in the test
  from the closed-form spectra and the explicit matrix
  `C = sigma_db^2 I + calib_sigma_db^2 (all ones)` (planner 1e-4, fit
  2 %); the fitted offset and chi-square equal the closed-form optimum
  offset and `r^T C^-1 r` (relative 1e-6). In 30 seeded trials with a
  common 0.2 dB offset, the plain fit scatters more than 3 times its
  error bar, and the calibrated fit between 0.6 and 1.6 times its own.
- `infer_source` with `calib_sigma_db` matches the closed-form
  gradients of `eta = -2 s a / (s + a)` and of the source level
  `10 log10(-s / a)` (relative 1e-6), and 1500 seeded trials with a
  common offset (within 10 %); with `sigma_db` alone it is unchanged.
- The four fixes under [Corrections](#corrections) each have a test
  that fails on 0.14.0.

**New in 0.16**

- Close to threshold the output variance equals the closed form
  `0.5 (1 - 4 eta mu / ((1 + mu)^2 + omega^2))` and stays positive:
  relative 1e-10 at `eta = 0.99` up to `mu = 0.999999`; at `eta = 1`,
  1e-7 at `mu = 0.999`, 1e-6 at `0.9999` and 1e-3 at `0.99999`, through
  `output_quadrature_variance`, `optimal_quadrature`,
  `optimal_band_quadrature`, `output_variance_ports` and
  `quadrature_extremes`. Away from threshold the new summation agrees
  with 0.15.1 to rounding (largest relative difference 1.1e-14 over 900
  random single-ring, molecule and best-angle cases with `|mu| <= 0.95`).
- `E_N = 2r` for two-mode squeezed vacua up to `r = 6` (relative
  1e-7), and `E_N = -ln(2 V_min)` with the closed-form `V_min` for a
  twin beam at 90 % escape up to `mu = 0.9999` (relative 1e-6).
- `symplectic_eigenvalues` equals an independent Williamson
  calculation (the eigenvalues of `sigma^(1/2) (i Omega) sigma^(1/2)`)
  to 1e-10, and the product of its values squared equals `det sigma`.
- `through_transmission` equals the through-port amplitude
  `2 eta G - 1` built from the package's own drift matrix and
  resolvent (relative 1e-14 at 35 detunings and efficiencies), and its
  on-resonance value equals `((kappa_0 - kappa_ex) / (kappa_0 +
  kappa_ex))^2`. The phase of that amplitude turns by `2 pi` across an
  over-coupled resonance and returns across an under-coupled one.
  Noise-free scans give back the linewidth and the efficiency to a
  relative 1e-9 (1e-8 with a tilted baseline); over 120 seeded noisy
  scans the scatter of the linewidth, depth, center, efficiency and
  `kappa_ex` is between 0.75 and 1.3 times the reported error bars.
- `gain_for_squeezing` reproduces its target through
  `output_quadrature_variance` (1e-10 dB); without jitter its best
  value equals the threshold limit `10 log10(1 - 4 eta / (4 +
  omega^2))` (1e-6 dB); with jitter its best gain and its answer agree
  with a scan of 1501 gains (within two grid steps; the answer lies
  between the scan points around the first crossing).
- Speed changes are checked against the old code, kept in the tests:
  `fluctuation_matrix` is bit-identical to the old double loop
  (including modes off the grid), and `noise_spectrum_db` and
  `parametric_spectra_model` equal the per-frequency
  `output_quadrature_variance` path exactly.
- The two tutorials run, print exactly the output quoted in their
  docstrings and in the examples page, and recover their true values within
  three of their printed error bars.
- The three fixes under [Corrections](#corrections) each have a test
  that fails on 0.15.1.

**New in 0.17**

- `fit_squeezing_pairs`: pairs made through the package's own forward
  path (the output of `single_mode_parametric` from
  `output_quadrature_variance` at escape efficiency `eta_esc`, then
  `phase_noise_variance` and `detected_variance` at the detection
  efficiency) give back `eta_esc` times the detection efficiency to
  1e-8 and the jitter to a relative 1e-6, at three analysis
  frequencies including 0, with and without dark noise in both
  conventions; each fitted source equals the lossless output at the
  same gain and frequency (1e-6 dB). One pair without jitter
  reproduces `infer_source` (relative 1e-10). Over 150 seeded noisy
  sets of six pairs the scatter of the efficiency and of the mixing
  fraction is between 0.75 and 1.3 times the reported error bars, and
  chi-square averages to its degrees of freedom within 25 %.
- `split_transmission` equals the forward transmission built from the
  drift matrix of `photonic_molecule` (two passive modes coupled by
  `J`, the bus on one of them; relative 1e-13 at 140 combinations of
  efficiency, coupling and detuning), equals `through_transmission`
  without splitting, and is symmetric under `eta -> 1 - eta` only
  without splitting. Noise-free doublets give back the linewidth,
  efficiency and splitting to 1e-8 on the right branch, and the other
  branch fails the chi-square test (also with a tilted baseline, whose
  slope comes back to a relative 1e-7); over 40 seeded noisy scans the
  scatter of the efficiency, linewidth and splitting is between 0.7 and
  1.35 times the reported error bars (40 draws scatter by about 11 %).
- The error bars of `kappa_ex` and `kappa_0` (fixed, see
  [Corrections](#corrections)) equal first-order propagation written
  out in the test from the reported covariance (relative 1e-6) and the
  scatter of 200 seeded noisy scans (0.8 to 1.25 times), on both
  branches.
- `molecule_spectra_model`, now faster, agrees with the per-call
  `output_variance_ports` path kept in the test to a relative 1e-13,
  for both ports, with and without detuning.
- The new tutorial prints exactly the output quoted in its docstring
  and in the examples page, and recovers the true efficiency and jitter
  within three of its printed error bars.
- Two tolerances were set from the floating-point error they have to
  allow instead of a fixed number: the comparison of a variance at the
  best angle with `c0 - r` (an error of a few `eps * v_max`, which the
  old fixed relative bound of 1e-13 did not follow; measured up to
  1.1e-14 on one machine), and `dark_from_clearance_db(10.0)`, which
  is exactly 0.05 only with a correctly rounded `pow`.

**New in 0.18**

- `through_amplitude` equals the through-port amplitude `2 eta G - 1`
  built from the package's drift matrix and resolvent, with the sign
  reversed (to 1e-14 at 35 detunings and efficiencies), its conjugate
  convention equals the complex conjugate, its squared modulus equals
  `through_transmission` (relative 1e-13), and it lies on the circle
  of radius `eta` around `1 - eta` (1e-14).
- `fit_complex_transmission`: noise-free scans with a level, a phase
  and a 3 ns delay give back the efficiency, linewidth and level to a
  relative 1e-9, the phase to 1e-9 rad, the delay to a relative 1e-8
  and the center to 1e-6 linewidths, in both phase conventions, for
  efficiencies 0.1, 0.3, 0.5, 0.7 and 0.95. The efficiency and the
  linewidth come back to a relative 1e-9 also from a scan that reaches
  only about 1.5 linewidths beyond the resonance. On noisy scans it lands
  on the right one of the two answers of the power fit of the same
  data, within three combined error bars and more than 20 away from
  the other. Over 80 seeded noisy scans for each of two efficiencies,
  the scatter of the efficiency, linewidth, center, `kappa_ex`,
  `kappa_0` and delay is between 0.75 and 1.3 times the reported error
  bars (measured: 0.91 to 1.09), and chi-square averages to its degrees
  of freedom within 5 % (measured: 0.4 %). Critical coupling is
  reported as such, and a doublet is refused by chi-square.
- `optimal_band_quadrature` with `goal="worst"` and `"penalty"`: the
  angle search returns the known answer on hand-solvable pairs of
  curves (1e-12); on the detuned squeezer of example 20 the result is
  never worse than any of 200001 scanned angles, on variances built
  from the 2x2 blocks of `output_covariance_xxpp` (a separate code
  path), comes within a relative 1e-8 of the scan refined by a bounded
  minimizer, and has the same angle within 1e-6. The answer meets the
  optimality condition of a minimax (the leading frequency at its own
  best angle, or two frequencies tied); each goal is best at its own
  number; with no detuning every goal gives `pi/2` (1e-9) and the
  closed form (relative 1e-12); with one frequency, every goal gives
  `optimal_quadrature` (1e-9).
- The damping check: a parametric mode with decay `gamma` through
  `output_variance_ports` equals the closed form with its rates
  divided by `gamma` (relative 1e-12), and a passive one is vacuum
  (1e-14).
- The five fixes under [Corrections](#corrections) each have a test
  that fails on 0.17.0 (`tests/test_audit_018.py`; three of its 14
  tests are checks of calls that were already right).

**New in 0.21: the revised timing paper**

The revised paper (Supplement Sections S4, S7, S9, S10, S12 and S14)
adds numbers that 0.20 did not check; `tests/test_v021.py` reproduces
them. These tests were written after the paper's own cross-check of
sqzcomb 0.20.0 (its Section S5), so that check stays independent.

- Where the noise comes from: the share of `G` below 0.5, 1, 2, 3 and
  4 THz (HC, 300 K, 131 fs) is 0.0217, 0.1486, 0.6278, 0.9072, 0.9829,
  against the printed 0.022, 0.150, 0.629, 0.908, 0.983 (within
  0.0015). A second route, the noise factor of a response cut off at
  2 THz over the whole, gives the same share (relative 1e-6).
- `q-bar` of Eq. (S6), for HC and LA from 118 to 250 fs: 1.0026 to
  1.0106 at 300 K (printed 1.003 to 1.010) and 1.039 to 1.153 at 77 K
  (printed 1.04 to 1.15); it equals `G` over the law to 1e-12.
- The Boson-peak part of the LA model: its spectrum equals a direct
  numerical transform of its time-domain form (1e-9); the two parts
  add up to the whole model in shock time and `G` (relative 1e-9); the
  Boson part gives 50.9 % to 55.5 % of both from 118 to 245 fs
  (printed 51 to 56 %), and its gain peaks at 2.9 THz (as printed).
- The response of Bao et al.'s simulations (a line at 14 THz, 5 THz
  wide): shock time 0.621 fs and `G` 0.158 at 118 fs (printed 0.62 and
  0.16), 0.910 fs for `f_R = 0.22` (0.91); with their simulation set
  the full model gives `R` 2.158, a vacuum part 3.1 % low and a total
  of 3.06 (printed 2.16, 3 %, 3.1), 1.32 at 0 K (1.3) and 3.80 for
  `f_R = 0.22` (3.8).
- `kerr_shift_from_gamma`: 1.602e-3 rad/s for the comb of Jeong et al.
  (printed 1.60e-3), and the same number as `kerr_shift_from_n2` when
  `gamma` and `V_eff` are written from `n2` and the group index
  (relative 1e-12).
- `soliton_window` for the same comb: least power 32.7 mW (printed
  33), allowed linewidths 2.559 to 6.359 MHz (2.56 to 6.36), 74.8 mW
  for 16 MHz (75), `f^2` 1.24 against 5.94 needed (1.24, 5.94), 234
  mW in the fiber in the absorbed reading (about 235), at least 81.8 %
  absorbed (82 %), `f^2` 3.80 at critical coupling (3.80). A brute-force
  scan of 4000 linewidths through the two inequalities finds the same
  edges within one step; 1 % less than the least power leaves no
  range.
- `raman_shift_estimate` for the silicon nitride sample of Section
  S10: 4.9 nm gives 0.386 fs (printed 0.38), 0.452 fs at 131.6 fs
  (0.45); 0.64 and 0.73 fs give 6.94 and 7.92 nm (printed 7.0 and 8.0,
  which round the 0.45 fs step first). Against the full model the
  closed form is within 5 % for devices A and B at 0.5, 1.8 and 2.49 fs
  (measured 0.97 to 1.05).
- Section S7, device A at 2.49 fs: the total at twelve temperatures
  from 0 to 400 K and `R` and `V/V0` at seven linewidths, within
  0.3 % (Table 1's detuning is rounded to 9.5 linewidths).
- Section S14, device B: the linewidth scan (0.8 to 3.2 MHz, three
  shock times) within 0.005 of the printed values, and the device at
  2.4 MHz within 0.05 % of the Section S5 values; the detuning scan
  (2.25 to 18 MHz at 2.49 fs) with widths 490 to 173 fs, ratios within
  0.006 of the printed values and the ends within 0.05 % of Section
  S5; the vacuum-only noise rises 3.22 times (3.2) and the full model
  7.96 times (7.5 to 9.7 over the three shock times).
- `scan_rejection_chance` with the printed scan ratios: noncentrality
  50.7 to 52.7 (printed 51 to 53), and exact chances of 63.2 to 65.7 %
  (five readings, 20 %) and 83.7 to 95.4 % (seven readings), against
  the paper's simulations of 1000 sets, 64 to 67 % and 84 to 96 %,
  inside their sampling error. The exact value agrees with 200000
  simulated data sets within four standard errors, also with unequal
  errors, and with the hand formula for two readings (1e-9).
- Section S12: nine more crossing cases (shifts of -1, +1, +3 and +10
  linewidths 1 THz below the pump, -3 and +3 at 1.5 THz above, -3 and
  +3 at 2.5 THz below, +10 at 0.5 THz below) within 0.001 (worst
  5.5e-4), and -10 linewidths at 0.5 THz below the pump, which
  destroys the soliton in the paper, makes the solver stop with an
  error here. On the whole ring (2048 points, one grid line per comb
  line; about 90 s per run, so not in the test suite) the cases -3 and
  +3 at 1 THz below, -3 at 1.5 THz above and -3 at 2.5 THz below agree
  within 0.001; -10 linewidths at 1 THz below gives 0.549, 0.949,
  0.525 against the printed 0.536, 0.948, 0.512. That strong crossing
  sits next to the soliton's own band and is sensitive to the exact
  detuning, which Table 1 rounds.

**New in 0.20: Raman noise and soliton timing**

Every number of the timing paper (Mahim, Rahman and Mohsin, see the
reference page) that the package can compute is reproduced in the
tests, and the parts are also checked against independent
calculations:

- Response models: the closed-form spectra of the HC, LA and BW models
  equal a direct numerical transform of `h(t)` written from the printed
  formulas (1e-6; measured 1.0e-7), with unit area to 1e-12. Table S1 of
  the paper: peak `Im H` 1.336 / 1.197 / 1.449, `f_R` 0.219 / 0.244 /
  0.202, shock time 3.61 / 3.64 / 1.69 fs and `G` 0.91 / 0.92 / 0.43 at
  300 K and 0.133 / 0.136 / 0.064 at 0 K for a 131 fs soliton (all to
  the printed digits). The peak gain equals the fiber calibration it
  was set from (relative 1e-9).
- The law: `3 pi int x^4 / sinh^2(pi x/2) dx = 32/5` and
  `int x^4 / sinh^2 x dx = pi^4 / 30` (1e-12); the law never exceeds
  the exact `G` and agrees with it within 1.5 % from 118 to 250 fs at
  300 K (worst 0.9895), and within 0.1 % at 3000 K; the shock time
  tends to `f_R int t h dt` for long pulses (worst 4.1e-4); Corney and
  Drummond's one-line model gives 1.18 fs and `(k_B T / hbar) tau_R =
  0.0465`, their printed `F(0) = 4.6e-2`.
- The LLE with the response: with `f_R = 0` the matrices are the
  package's own, bit for bit; two code paths to the Raman matrix agree
  to 1.2e-16; the Jacobian matches central differences of the residual,
  with the error falling as the step squared (measured 4.6e-11); the
  Newton steady state, stepped in time by `raman_lle_evolve`, moves at
  the speed Newton found (relative 5e-6) and keeps its shape (1.1e-5,
  shrinking as the time step squared); the spectrum shifts to the red,
  and the repetition rate changes by `D2` times the shift within 2 %
  (measured 1.3 %); the shock-term model that gives the full response's
  drift needs a shock time within 1 % of Eq. (S5) (measured 0.74 %:
  3.579 fs against 3.606 fs; the paper reports 3.60 against 3.61).
- Raman noise in squeezing: a noise present only at zero frequency
  equals the classical detuning noise of `sqzcomb.technical` (relative
  1e-12); the noise carried to the output integrates to the solution of
  the Lyapunov equation (relative 1e-8); the covariance is Hermitian and
  positive; cooling lowers the added noise, and at 0 K the pump line
  alone gets none.
- Timing noise, exact ratios of Supplement S5 (Raman noise only, BW,
  `f_R = 0.18`): 1.1740 (paper 1.174) at a detuning of 6 and 3.1028
  (3.103) at 16; at 30.5, with the unstated pump fitted to the BW
  number 6.041, the HC number follows: 11.603 (11.605).
- Table S2, full model with a shock time of 2.49 fs: device A 0.8352,
  5.2007, 5.1786 (paper 0.836, 5.19, 5.17) and device B 0.9202, 6.6847,
  7.0711 (0.920, 6.71, 7.09; Table 1 rounds the detuning, which is why B
  differs by 0.4 %); 300, 77 and 0 K give 5.179, 2.080, 1.467 (5.17,
  2.08, 1.47); the soliton is stable and halving the grid changes the
  ratios by 6e-6.
- Absolute spectra: the vacuum-only spectra of Supplement S9 (1.10e-36,
  9.86e-38, 1.07e-38, 7.85e-40 s^2/Hz) within 0.23 %, the full model
  within 0.19 %, and the phase noise of the Kwon et al. cases within
  0.032 dB; the silicon nitride comb of Section 6 gives 2.095, 2.169,
  2.242 (2.09, 2.16, 2.24); the soliton energy of the Bao et al.
  simulation set is 146.13 pJ (146.1 pJ). Eq. (1) of Bao et al. agrees
  with the two-sided vacuum spectrum within 1 % below the linewidth.
- An avoided crossing (one grid line shifted by -3 and -10 linewidths)
  gives the window numbers of Supplement S12 within 1.5e-3 when the
  shifted line is placed 1 THz to the red of the pump. The paper labels
  this "+1 THz"; this package's axis is fixed by the red self-frequency
  shift (see the limits page).
- The grid: a window twice as long, and the whole ring, give the same
  ratios (relative 1e-6 and 1e-5); the low-offset coefficient from the
  zero modes equals the spectrum times `f^2` well below the linewidth
  (2.4e-4).
- Independent of the linearization: a Monte-Carlo simulation of the
  nonlinear LLE with both noises (100 runs, fixed seed) gives the
  vacuum and Raman diffusion within 25 % (measured -3.0 % and +6.4 %;
  with 1200 runs the vacuum part was within 1.2 %).

**New in 0.19**

- `optimal_band_angle` on the port of a detuned photonic molecule (15
  frequencies), for each goal: each frequency's own best variance
  equals a bounded minimization of the port variance at that frequency
  (relative 1e-9; measured 4e-16), and the result equals a scan of 721
  angles refined by a bounded minimizer on the port variances (relative
  1e-9; measured 9e-16, and for "penalty" 4e-11 better than the scan),
  with the same angle (1e-5; measured below 1e-9). Given a single-ring
  variance it returns exactly what `optimal_band_quadrature` returns
  (tested with `==`), and through a molecule with `J = 0`, a separate
  code path, the same angle (1e-9; measured 3e-15) and variances
  (relative 1e-12; measured 5e-15).
- The faster worst-case search returns bit for bit the angle of the
  0.18 code (kept in the test) on 400 random families of curves (with
  flat, nearly flat and repeated curves) and on the band of example 27
  at 400 frequencies.
- `gain_for_squeezing` with a detuning is checked against the output
  noise of the detuned mode written out in real quadratures, a 2 x 2
  calculation that does not use the package's complex form: the target
  (1e-9 dB; measured 3e-15), the antisqueezing (measured 4e-15) and the
  best value (measured 9e-14) at four settings with jitter, dark noise
  and both dark conventions, and a scan of 4000 gains, which finds
  nothing deeper than the reported best and reaches the target first
  within one grid step above the answer. The threshold moves to
  `sqrt(1 + delta^2)` (eigenvalues to 1e-12). Without loss the output is
  pure (`V_min V_max = 1/4`, measured 7e-16), so the antisqueezing at
  the target and the best value with jitter equal those without
  detuning (1e-9 dB; measured 4e-15). `delta = 0` gives the 0.18 result
  exactly, and `delta = 1e-6` agrees with it to a relative 1e-9
  (measured 7e-13).
- Traces averaged in dB: the 2.507 dB constant equals a numerical
  integral of `ln(x) e^-x` (relative 1e-10; measured 4e-15); seeded
  simulations of log-averaged Gaussian noise with 4 and with 4000
  readings per value give back the true level within 4 of the reported
  error bars (measured up to 1.3) and the true dark variance within 4 of
  its standard error (measured up to 1.04).
- The fixes under [Corrections](#corrections) each have a test
  (`tests/test_audit_019.py`) that fails on 0.18.0 (one of its 6 tests
  checks a call that was already right).

**Photonic molecules**

- With `J = 0` the molecule reproduces the single-mode closed form to
  1e-12; undriven, it returns vacuum at 25 random settings of every
  parameter, to 1e-12.
- The undriven supermodes split by `2 J` (1e-12); the threshold
  formula agrees with the eigenvalues just below and just above it
  (0.1 % either side) for four `(J, gamma)` pairs.
- At `omega = 0` the output through the second ring equals a single
  mode with decay `1 + J^2/gamma` and efficiency
  `eta (J^2/gamma)/(1 + J^2/gamma)`, to 1e-12, for four parameter sets;
  the `J^2/gamma = 3` molecule gives between -6.03 and -6.01 dB.
- With thermal baths the port spectra of a passive molecule are
  exactly `(2 n_bar + 1)/2` at 12 random settings (1e-12); with
  `J = 0` a hot loss bath and a colder port give the same result as
  the single-ring path (1e-12), and a resonant molecule with every bath
  at `n_bar` gives `(2 n_bar + 1)` times its vacuum spectrum (relative
  1e-12). At threshold (`allow_marginal=True`) the port path equals the
  single-ring path (1e-13) and the closed form (relative 1e-12).
- The multimode molecule equals the two-ring model at one line
  (1e-14), reduces to the plain comb machinery at `J = 0` (1e-12), and
  satisfies the same `omega = 0` equivalence for the twin-beam
  quadrature of a line pair (1e-12).

**Gaussian states and entanglement**

- Intracavity covariances of vacuum and of the parametric mode match
  closed forms (1e-12 and 1e-10); in the tested molecule and
  lossy-channel cases every symplectic eigenvalue stays at or above
  `hbar/2`.
- For the two-mode squeezed vacuum (the textbook entangled pair, with
  squeezing strength `r`), `E_N = 2r` and the Duan sum
  `= hbar e^{-2r}` to a relative 1e-12; the principal variances are
  `(hbar/2) e^{-/+2r}` to 1e-12.
- The fast PPT formula equals an explicit partial transposition on 10
  random states (relative 1e-9); `E_N` is unchanged by local
  operations (relative 1e-10).
- Every quadrature read off `output_covariance_xxpp` equals the
  separate `output_quadrature_variance` result to 1e-13; for a twin
  beam, `E_N(omega) = -ln(2 V_min)` to 1e-6 (limited by the phase grid
  used to find `V_min`); lowering the detection efficiency step by
  step (0.9, 0.5, 0.2) never increases `E_N`.
- The QuTiP adapter reproduces the parametric mode and the two-ring
  molecule, including the detuning sign, to 1e-9.

**Detection and phase noise**

- Vacuum is unchanged by loss (1e-15); two losses equal one of the
  product efficiency (1e-15 scalar, 1e-13 matrix); the scalar and
  matrix forms agree (1e-13).
- With `dark_in_reference=True` the result equals plain loss with
  efficiency `eta (1/2)/(1/2 + V_dark)` and the literal ratio of the
  two traces (1e-15). `required_efficiency` inverts loss, jitter and
  dark noise together on a grid of 2 sources, 3 jitters, 3 dark levels,
  both conventions and 3 efficiencies (1e-12; grid points whose
  target is not below shot noise are skipped), and `max_phase_noise`
  inverts jitter after loss and dark noise (relative 1e-9); their
  defaults are unchanged bit for bit.
- The jitter formula equals direct numerical integration over the
  Gaussian distribution to 1e-10; zero, static and very large jitter
  give the known limiting values (to 1e-12 or better); `max_phase_noise` inverts it to 1e-12; loss
  and jitter give the same result in either order (1e-12).

**Solitons**

- From a flat seed, Newton lands on the cubic root (1e-10); a soliton
  converges below 1e-12 and moves by less than 5e-3 when handed to the
  independent time-stepper for 20 time units.
- The translation mode (sliding the pulse around the ring) is a zero
  mode of the drift matrix, `M z = 0`, to a relative 1e-9, and the largest eigenvalue real part is below 1e-8 in
  size.
- The two-pulse crystal equals the single soliton at four times the
  dispersion, resampled, to 1e-8 in amplitude.

**Lab units, fitting, planning, inference**

- The frequency conversion round-trips (relative 1e-15), and `F`
  scales as the square root of power (relative 1e-12); at `threshold_power`,
  `F^2 = 1 + (alpha - 1)^2` (relative 1e-12) and the cubic has the
  root 1 (1e-10).
- The fit model equals the closed form to 1e-10 dB; noise-free spectra
  give back `mu`, `eta` and `kappa` to 1e-6; a dark floor is recovered
  to 1e-4. With 0.1 dB noise, the scatter of 40 seeded fits lies
  between 0.4 and 2 times the reported error bars.
- The planner's error bars equal the fit's within 2 %, also at
  `eta = 1`; one quadrature alone gives a scaled singular value below
  1e-8 of the largest. The greedy frequency choice was never beaten
  by any of 30 random subsets of the same size.
- `shot_noise_normalize` on noise-free traces built from
  `detected_variance` gives back `detected_squeezing_db` with
  `dark_in_reference=True` (no subtraction) or with no dark noise
  (subtraction) to 1e-12 dB, and the dark variance to a relative
  1e-12, which also equals `dark_from_clearance_db(gap,
  trace_gap=True)` for the shot-to-dark trace gap (relative 1e-12);
  over 400 seeded repetitions of 8 noisy sweeps, the scatter of
  the result is between 0.85 and 1.15 times the reported error bar.
- `ring_from_threshold` round-trips through `threshold_power` to a
  relative 1e-12; its error bar matches finite differences within
  0.1 %. The CSV round trip is bit-exact.
- `infer_source` inverts `detected_variance` on a grid of 4 sources
  times 4 efficiencies (efficiency to 1e-9, squeezed variance to 1e-12);
  its error bars match the scatter of 600 seeded Monte Carlo trials
  (repeated simulated measurements with random noise) within 20 %.
  With a known purity and jitter it inverts loss plus jitter on a grid
  of 3 squeezing levels, 4 purities, 4 efficiencies and 3 jitters
  (efficiency to 1e-9, source to a relative 1e-9), and the grid
  contains two-answer cases, which it flags; the pure default is
  unchanged digit for digit; assuming purity where there is none gives
  a lower efficiency and a source more than 1 dB better than the truth.
- `fit_spectra_model` with the single-mode model equals
  `fit_noise_spectra` (relative 1e-6); noise-free data give back the
  jitter model's and the molecule's parameters to a relative 1e-6; the
  scatter of 30 seeded fits matches the reported jitter error bar
  within 35 %; one trace is refused as unidentifiable; the detuned
  pair is refused as ambiguous (its mirror image fits to 1e-10 dB) and
  fitted to 1e-6 once the detuning is fixed. The jitter law equals
  direct numerical averaging to a relative 1e-10.
- `kerr_shift_from_n2` gives the package's threshold power the
  textbook form `kappa^2 n0^2 V_eff / (8 eta omega0 c n2)` (relative
  1e-12).

**Above threshold and non-Gaussian states**

- With no Kerr term, the exact master-equation spectrum equals the
  linearized one at four quadrature angles, three frequencies, and
  also for a complex pump with detuning (1e-8); the intracavity
  covariance matches too (1e-8), and so does the closed form of the
  parametric mode (1e-9).
- The steady state and the Wigner function agree with QuTiP's
  independent solvers (1e-8 and 1e-10). The Wigner function of one
  photon is `-1/pi` at the origin (1e-14), integrates to 1 (1e-9), has
  the exact position marginal (1e-9) and negative volume
  `2 exp(-1/2) - 1` (relative 1e-4).
- Lossless Kerr evolution equals the analytic phase pattern element by
  element (1e-10) and makes a cat state with negative volume above 0.2.
- Bright states solve the classical equation (1e-9), their drift
  matrix equals a finite-difference Jacobian (1e-6), and above
  threshold the exact photon number is within 12 % of the bright
  state's; the exact spectrum approaches the linearized one as `chi`
  shrinks, and the extra low-frequency noise has the width of the
  slowest master-equation rate (2 %). A too-small photon-number basis
  is refused, also by `master_output_spectrum`.
- Truncated Wigner (new in 0.22): for one driven Kerr mode with about
  4 photons and a Kerr shift of 0.2 per photon, the photon number, mean
  field and pair correlation of 20 000 trajectories agree with the
  exact master equation within 4 standard errors, and the photon number
  is at least 3 times closer to it than the classical one (which is
  0.08 off); on a 16-line flat state with a Kerr shift of 1e-4 per
  photon, the photon numbers and pair correlations of three line pairs
  agree with `intracavity_covariance` within 4.5 standard errors (4000
  trajectories); vacuum stays vacuum within 4 standard errors, and a
  seed gives the same samples. Done once outside the test suite (40 000
  trajectories, step 0.005): the photon number came out 4.294 +/- 0.010
  against the exact 4.300 at that point, 4.780 +/- 0.011 against 4.787
  with a shift of 0.1 per photon (pump 0.7), and 4.642 +/- 0.011
  against 4.644 with 0.05 (pump 0.5); on the comb with 8000 trajectories every compared moment was
  within 1.7 standard errors.

**Technical noise**

- A passive mode with mean field `c` gets exactly
  `4 eta |c|^2 S / (1 + omega^2)` in one quadrature and nothing in the
  other (relative 1e-12). A time-domain calculation (stationary
  covariance of the resonator plus a colored classical noise) equals
  the integral of the added spectrum (relative 1e-7), and a seeded
  simulation of 12 million time steps matches the spectrum within 4 %.
  A slow shift of the resonance or the gain moves the exact bright
  state of the parametric oscillator as the zero-frequency response
  predicts (relative 1e-4). The unit conversions keep the variance
  (Parseval, relative 1e-9).

**Pulsed pumping**

- A passive cavity returns exactly the vacuum value 0.5 for a pulsed
  LO mode (1e-12); with a steady pump the time-domain result converges
  to the steady covariance (1e-9) and a long pulse gives the steady
  spectrum weighted by the pulse's spectrum (relative 1e-8, also for
  a mode on two sidebands). A seeded simulation of 12 000 noisy
  trajectories with a pump pulse briefly above threshold matches the
  pulse's variance within four standard errors.
- A uniform pump profile equals a scalar pump (1e-13); with a uniform
  pump, `d1` only moves the pattern (1e-12); a moving pump profile seen
  from its own frame equals the `d1` equation (2e-5). That checks the
  change of frame behind `d1`; its conversion to `f_rep`, `f_FSR` and
  `kappa` is derived in the `lle` module's docstring. With a pulse-shaped pump, the soliton on the pulse
  peak is unstable along its translation direction, and the stable one
  sits beside the peak with every growth rate below -0.01 (so the
  spectra need no `allow_marginal`); its mirror image is also a steady
  state (1e-11).

**Two rings with different line spacings**

- With equal spacings the new builder equals the matched molecule
  (1e-12). For passive rings its eigenvalues equal those of the exact
  model with every line coupled to every line to within the neglected
  couplings (below `1e-2` here), and every port returns vacuum
  (1e-12).

## Corrections

**0.22.0 (this release)** adds a new module and changes no existing
function, so every earlier result is unchanged.

**0.21.0** adds new tools and changes no earlier
result: examples 1 to 34 print the same digits as with 0.20.0. One
statement in the documentation is corrected: `docs/limits.md` said the
side of a mode crossing in the paper seemed to be the opposite of this
package's; the revised paper states its convention, and it is the same.

**0.20.0** adds new tools and changes no earlier
result: examples 1 to 30 print the same digits as with 0.19.0.

**0.19.0** refuses inputs that gave a wrong or NaN
answer without an error. Each fix has a test
(`tests/test_audit_019.py`) that fails on 0.18.0:

- `noise_spectrum_db` accepted a negative linewidth and returned the
  curve of the positive one (the spectrum is even in the frequency),
  so `noise_spectrum_db(0.5, 0.8, -1e7, f)` looked valid; a negative
  gain swapped the two quadratures (`mu = -0.5` with `eta = 0.8` gave
  +8.14 dB as "squeezed" at 1 MHz with a 10 MHz linewidth); a negative
  dark floor lowered the noise. The ready-made models of
  `fit_spectra_model` accepted a negative linewidth too and returned
  the curves of the positive one. All are refused now;
  `fit_noise_spectra` and `plan_noise_measurement`, which keep their
  parameters in range, give the same numbers as before.
- `phase_noise_variance` accepted a negative variance and returned a
  negative one (-0.079 for `(-0.1, 2.0, 0.1)`), and a NaN offset;
  `detected_variance` passed a NaN variance.
- A NaN or infinite analysis frequency, a NaN angle or a NaN thermal
  occupation gave a NaN variance in `output_quadrature_variance`,
  `output_covariance_xxpp` and `output_variance_ports`, without an
  error (`optimal_quadrature` already refused, with a less clear
  message). `thermal_occupation`, `threshold_power` and
  `intracavity_photons` returned NaN for a NaN input.

**0.18.0** fixes five inputs that gave a wrong answer
without an error. Each fix has a test (`tests/test_audit_018.py`) that
fails on 0.17.0:

- A drift matrix whose damping was not the decay rate the formulas use
  gave wrong numbers. The single-ring functions take every mode to
  decay at rate 1, the port functions at the rates `gammas`; only then
  does a passive mode return vacuum. A passive mode damped at 0.5 gave
  4.500 instead of 0.5 through `output_quadrature_variance`
  (`eta = 1`, `omega = 0`), and the passive molecule
  `photonic_molecule(0, 1, gamma=9)` read through
  `output_variance_ports` with `gammas=[1, 1]` gave 0.340, an apparent
  -1.67 dB of squeezing from no pump at all (0.500 with the right
  `gammas`); `intracavity_covariance` gave that passive state negative
  photon numbers. Such inputs are now refused.
- `intracavity_covariance` returned a number for a marginally stable
  drift matrix. Around a soliton its free translation has a growth
  rate of zero, and the covariance is infinite along it; with a rate
  that rounded to -5.1e-14 the result had entries of 1.5e14. A growth
  rate within 1e-6 of zero is now refused unless `allow_marginal=True`,
  as in the spectra. A state that close to threshold and genuinely
  stable needs that flag now, and then gives the same numbers as
  before.
- `lle_evolve` stopped at `round(t_end / dt) dt` instead of `t_end`:
  `t_end = 0.25` with `dt = 0.1` ended at 0.2 (for a decaying flat
  field, 8.187e-4 instead of 7.788e-4), and `t_end = 0.04` returned the
  start unchanged. It now ends at `t_end` exactly; a `t_end` that is a
  whole number of steps gives the same result as before, bit for bit.
- `fluctuation_matrix` kept a mode listed twice as two coupled copies:
  for the flat state of example 3 at `eta = 0.8`, `modes=[0, 0]` gave
  -1.279 dB instead of -4.194 dB, and `modes=[0, 0.6]` was read as
  `[0, 0]`. Both are now refused.
- `max_phase_noise` returned NaN for a NaN target instead of an error.

**0.17.0** fixes one wrong answer. Its test
(`tests/test_audit_017.py`) fails on 0.16.0:

- `fit_resonance_transmission` with `branch` gave wrong error bars for
  `kappa_ex` and `kappa_0`. The derivative of the escape efficiency
  with respect to the dip depth had the wrong sign on both branches,
  which flipped the term that carries the (strong) correlation of the
  linewidth and the depth. For an over-coupled ring (`kappa = 100 MHz`,
  `eta = 0.8`, 121 points, 1 % noise) `kappa_0` came out with
  0.325 MHz instead of 0.171 MHz (Monte Carlo scatter 0.166 MHz) and
  `kappa_ex` with 0.768 MHz instead of 0.946 MHz (scatter 0.900 MHz);
  for an under-coupled one (`eta = 0.3`) `kappa_ex` came out with
  0.427 MHz instead of 0.197 MHz (scatter 0.189 MHz). The values
  themselves, the linewidth, the efficiency and its error bar were
  right.

**0.16.0** fixed three wrong answers. Each fix has a
test (`tests/test_audit_016.py`) that fails on 0.15.1:

- `symplectic_eigenvalues` returned the smallest eigenvalue twice and
  lost the larger ones whenever they differed: `diag(1, 3, 1, 3)` (two
  thermal modes) gave `[1, 1]` instead of `[1, 3]`, and example 5
  printed `[1.0484 1.0484]` instead of `[1.0484 1.2429]`. States whose
  eigenvalues are all equal (every pure state, vacuum, one mode) were
  not affected, and neither was the entanglement test, which uses the
  smallest one.
- Close to threshold the output variance lost its accuracy and could
  come out negative: `single_mode_parametric(0.9999)` at `eta = 1`,
  `omega = 0`, `phi = pi/2` gave -2.107e-8 instead of 1.250e-9, and
  `mu = 0.999999` at `eta = 0.99` gave 4.920e-3 instead of 5.000e-3
  (0.07 dB too much squeezing). The variance was read off the
  assembled output matrix, which subtracts numbers of the size of the
  antisqueezed variance. It is now summed from the rows of the
  transfer matrices, a sum of non-negative terms, in
  `output_quadrature_variance` and `output_variance_ports`, and
  `optimal_quadrature`, `optimal_band_quadrature` and (for a scalar
  function) `quadrature_extremes` evaluate the variance at the best
  angle instead of computing `c0 - r`. Away from threshold the
  numbers agree with 0.15.1 to rounding (see [How the results are
  checked](#how-the-results-are-checked)); every other example
  prints the same digits.
- The logarithmic negativity lost its accuracy for strongly entangled
  pairs: a two-mode squeezed vacuum with `r = 4` gave `E_N = 7.99931`
  instead of 8, and with `r = 5` gave `inf` instead of 10;
  `output_entanglement` for a twin beam at 90 % escape gave 2.31444
  instead of 2.30258 at `mu = 0.999` and `inf` at `mu = 0.9999`. The
  formula `nu^2 = (Delta - sqrt(Delta^2 - 4 det)) / 2` subtracts two
  nearly equal numbers there; the same number is now computed as
  `2 det / (Delta + sqrt(Delta^2 - 4 det))`. A matrix whose
  determinant rounds to zero or below is refused instead of giving
  `E_N = inf`.

**0.15.0** fixed four inputs that gave a wrong answer
without an error. Each fix has a test that fails on 0.14.0:

- `output_variance_ports` and `classical_noise_variance_ports` counted
  a mode twice when it was named twice among the modes read
  (`mode_index=[1, 1]`, or `port_mode=[1, 1]` with the default
  `mode_index`), and so returned twice the variance: 3.8444 instead
  of 1.9222 for the twin beam of example 5 at `eta = 0.8`, `omega = 0`,
  `phi = 0.3`. This is now refused. A repeated port with distinct
  modes read still works and gives the same number as before.
- `noise_spectrum_db` returned the antisqueezed curve for every
  quadrature name other than `"squeezed"`. A typo such as
  `"Squeezed"` gave +8.141 dB at 1 MHz where the squeezed trace is
  -5.210 dB (`mu = 0.5`, `eta = 0.8`, `kappa_hz = 10e6`). Unknown
  names are now refused; `"anti"` and `"antisqueezed"` work as before.
- A NaN detection efficiency passed `lossy_channel_xxpp`, and the
  entanglement functions turned the resulting NaN matrix into
  `E_N = 0`, "not entangled" (the twin beam above has `E_N = 1.2417`,
  or 0.6887 at 70 % detection). Both are now refused.
- `soliton_seed` returned an all-NaN seed for a negative detuning
  (with only a NumPy warning) and raised `ZeroDivisionError` at zero
  detuning. It now refuses both with a message, and also refuses
  fewer than one pulse.

The `soliton` module docstring gave the seed's width as
`sqrt(|d2| / alpha)`; the code uses, correctly, `sqrt(|d2| / (2
alpha))`, the exact width of the sech solution of the conservative
part of the equation in this package's convention (derived in the
docstring). Only the docstring changed.

**0.14.0** fixed inputs that gave wrong answers without an error:

- `output_quadrature_variance`, `output_covariance_xxpp` and the
  output-entanglement functions accepted an escape fraction `eta`
  outside [0, 1]. The variance and the covariance came out NaN (with
  only a NumPy warning), and `output_entanglement_spectrum` then
  reported `E_N = 0`, "not entangled" (for example for the twin beam
  of example 5 at `eta = 1.5`). They now refuse.
- A negative mode index (`mode_index=-1`) was accepted by
  `output_quadrature_variance`, `output_variance_ports` and the
  technical-noise functions and read the last mode at the angle `-phi`
  instead of `phi` (for `photonic_molecule(0.5, 1.0, delta_a=0.4)`,
  `eta = 0.5`, `omega = 0`, `phi = 0.4`: 0.5098, which belongs to
  `-phi`, instead of 0.4347 for mode 1). Naming the same mode twice
  for a joint quadrature returned twice the single-mode variance. Both are now refused, as is an `n_modes`
  that does not match the drift matrix.
- `output_variance_ports` refused a marginally stable drift matrix
  (for example a soliton's) as "above threshold" and had no
  `allow_marginal`; it now uses the same stability test as the
  single-ring spectra, so a largest growth rate within 1e-6 of zero
  needs `allow_marginal=True` (before, any negative value, even
  `-4.9e-32` from rounding exactly at threshold, was accepted).
- `load_spectra_csv` accepted `nan` or `inf` in the dB columns and a
  zero or negative `sigma_db`; it now refuses them.

**0.13.0** fixed one bug: `output_quadrature_variance`
and `output_variance_ports` read the quadrature at angle `-phi`
instead of the documented `phi` (`X_phi = cos phi x + sin phi p`, the
convention of `output_covariance_xxpp`). The two readings agree at
`phi = 0` and `pi/2`, for the best angle found by scanning all angles,
and at every angle when the pump parameter is real and there is no
detuning, so examples 1 to 10 and `fit_noise_spectra` are unchanged.
Otherwise (a complex pump parameter or a detuning, read at some other
angle) a result at `phi` from 0.12.1 or earlier belongs to `-phi`.
Every Lugiato-Lefever comb state has a detuning, so comb results read
at a fixed angle other than 0 or `pi/2` did change. The exact
master equation of 0.13.0 confirmed the fix independently.

**0.12.1** fixed one bug:
`plan_noise_measurement` computed its sensitivities with a step that
went past `eta = 1`. At `eta = 1`, which the function accepts, the
model then returned NaN, the planner reported a measurable design as
"not identifiable", and `design_noise_frequencies` refused it. It now
steps backward at that edge. The fit itself was not affected.

That release also corrected the documentation. The old README's short
prediction example stopped with an "unstable" error (its 256-line
state is above threshold); it said the xxpp export uses `hbar = 2`,
which is true of `covariance_xxpp` but not of `output_covariance_xxpp`
(vacuum 0.5 I); it listed Python 3.9-3.14 in CI, but 3.10 was not
tested; and several "every" or "exact" statements were stronger than
the tests (see [How the results are checked](#how-the-results-are-checked)
for the real tolerances). The full history is in
[CHANGELOG.md](../CHANGELOG.md).
