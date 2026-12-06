# Changelog

## 0.22.0 (2026-12-06)

The quantum noise of a whole comb without linearizing. Every earlier
result is unchanged.

### Added

- `truncated_wigner` (returns `WignerSamples`) and `tw_mode_moments`:
  the truncated Wigner method for the LLE. Trajectories of the LLE
  start from vacuum noise around a classical state, get the vacuum
  noise of the loss at each step (drawn exactly for the step), and use
  the Kerr phase `|psi|^2 - n eps` of the symmetrically ordered
  multimode Kerr Hamiltonian; averages are symmetrically ordered
  moments, returned with standard errors. Checked against the exact
  master equation for one driven mode with about 4 photons (photon
  number 4.281 +/- 0.014 against 4.300; classical 4.380) and against
  the linearized covariance of a 16-line comb.
- Example 39; 4 new tests (414 in all).

## 0.21.0 (2026-12-04)

New tools from the revised Raman timing paper (T. M. Mahim, M. M.
Rahman and A. S. M. Mohsin, "The Raman self-frequency shift predicts
thermal timing noise in soliton microcombs", manuscript, 2026). The
tests reproduce its new numbers (`tests/test_v021.py`). No earlier
result changes: examples 1 to 34 print the same as with 0.20.0.

### Added

- `soliton_window`: the least pump power and the range of loaded
  linewidths that can hold a soliton at a given detuning, in laboratory
  units, with the power read in the fiber or as absorbed, and whether a
  stated linewidth can work (`SolitonWindow`). Reproduces the analysis
  of the comb of Jeong et al. in Supplement S9.
- `kerr_shift_from_gamma`: `g0` from a waveguide's `gamma`, the
  wavelength, the line spacing and the ring length.
- `raman_shift_estimate` and `shock_time_from_shift_estimate`: the
  closed-form (shock-term) self-frequency shift and its inverse, next
  to the full-model `shock_time_from_shift`; within 5 % of the full
  model for the silica devices of the paper.
- `detuning_scan`: the full model at several detunings of one device
  (fixed D2 and pump-to-threshold ratio, response scaled to a shock
  time at each width), with absolute coefficients when `g0` is given
  (`DetuningScan`).
- `scan_rejection_chance`: the exact chance that a scan with a given
  error per reading rejects the wrong model (one free scale per model,
  chi-squared test), with an optional simulation as a check
  (`ScanTest`). Reproduces Section S14.
- `noise_share_below`: the share of the noise from vibrations below a
  frequency. `law_correction`: the factor `q-bar` between the exact
  noise and the simple law (Eq. (S6)). `lin_agrawal_parts`: the
  Lin-Agrawal model split into its oscillator and Boson-peak parts.
- Examples 35 to 38 in `docs/examples.md`.
- Tests of further paper numbers with tools that already existed: the
  temperature and linewidth series of device A (Section S7), the
  linewidth and detuning scans of device B (Section S14), the
  response of Bao et al.'s simulations and its full-model result, and
  nine more mode-crossing cases (Section S12).

### Changed

- `docs/limits.md` and a test comment no longer say that the paper's
  side of a mode crossing seems to differ from this package's: the
  revised paper states that "below the pump" means lower optical
  frequency, which is the negative offsets here.

## 0.20.1 (2026-12-03)

Documentation only: no code, results or printed output changed.

### Changed

- Plainer wording in `docs/`: the double hyphen used as a dash is
  replaced by a colon, a comma or parentheses, and units use American
  spelling.

## 0.20.0 (2026-11-28)

The Raman noise of glass, and what it does to a soliton comb's timing
and to squeezed light. Silica's delayed (Raman) response drags a
soliton's spectrum to the red; by the fluctuation-dissipation theorem
the same response also kicks the soliton at random, with a size fixed
by the measured drag. This release follows T. M. Mahim, M. M. Rahman
and A. S. M. Mohsin, "The Raman self-frequency shift predicts thermal
timing noise in soliton microcombs" (manuscript, 2026), and reproduces
its numbers in the tests. The README is now short, with the details in
`docs/`, as in kpenvelope.

### Added

- `sqzcomb.raman`: the Raman response of silica in three published
  models (`silica_response("hc" | "la" | "bw")`, Hollenbeck-Cantrell
  with the mode table printed in the py-fmas reference manual,
  Lin-Agrawal, Blow-Wood), with the fraction `f_R` set from the Raman
  gain of fibers (0.219, 0.244, 0.202); any other response through
  `RamanResponse.damped_oscillator` or `RamanResponse.from_function`,
  each with a required `reference`. `raman_noise_spectrum` (the noise
  from the fluctuation-dissipation theorem, Drummond and Corney 2001),
  `shock_time` and `noise_factor` (the drag and the noise of a sech
  soliton, Eqs. (S5) and (3) of the paper), `noise_factor_from_shock_time`
  and `timing_noise_ratio_estimate` (the law
  `R = (32/5)(k_B T / hbar) tau_R delta_omega / kappa`, Eq. (4)),
  `scaled_to_shock_time`, `raman_gain`, `raman_fraction_from_gain`, and
  the measured shock times of silica and silicon nitride resonators
  with their sources (`MEASURED_SHOCK_TIMES`). Example 31.
- `sqzcomb.raman_lle`: the LLE with the delayed response.
  `raman_steady_state` finds a soliton under the Raman drag together
  with its drift speed (Newton's method bordered by a fixed position,
  continued in `f_R`); `raman_lle_evolve` steps the same equation in
  time; both take shifts of single resonances (an avoided crossing).
  `raman_fluctuation_matrix` (equal to `fluctuation_matrix` for
  `f_R = 0`), `raman_noise_covariance` and `raman_output_variance` add
  the Raman noise to any squeezing spectrum (example 33);
  `spectral_center` and `raman_kernel`.
- `sqzcomb.timing`: `SolitonComb` (a soliton microcomb in laboratory
  units, with a required `reference`) and `soliton_timing_noise`, the
  timing noise from the exact linear theory: vacuum and Raman parts,
  with the full Raman drag or without it (`drag=False`), as one-sided
  spectra in s^2/Hz (with `g0_hz`) and as low-offset ratios, plus the
  self-frequency shift, the change of the repetition rate, a grid check
  on half the points and the soliton's stability. A list of
  temperatures solves the soliton once; `mode_shifts` adds an avoided
  crossing; `window="ring"` uses the whole ring. Also
  `shock_time_from_shift` (the shock time a measured shift implies),
  `soliton_pump_range`, `phase_noise_dbc` and `bao_vacuum_timing_psd`
  (Eq. (1) of Bao et al. 2021). Examples 32 and 34.
- `docs/examples.md`, `docs/reference.md`, `docs/checks.md` and
  `docs/limits.md`, which hold what the README held, now with examples
  31 to 34; the source distribution ships `docs/`.
- New test files `tests/test_raman.py` (15 tests),
  `tests/test_raman_lle.py` (11), `tests/test_timing.py` (18) and
  `tests/test_timing_monte_carlo.py` (1).

### Changed

- The README is a short overview (what it can do, install, two worked
  examples, how it is checked, what it does not do, citing); the
  examples, reference, checks, corrections and limits moved to `docs/`
  unchanged apart from their links and the new material. Examples 1 to
  30 print the same as with 0.19.0 (all rerun).
- The limit "the spectrum itself (thermorefractive, Raman, laser noise)
  is not computed from material physics" now excludes the Raman noise
  of glass, which is computed from a cited response; and the package
  ships its first material numbers, the published Raman models of
  silica and the measured shock times, each with its source.
- pyproject description and keywords; 376 tests (331 in 0.19.0).

### Not included

- Raman responses of materials other than silica: none ship, because
  a response for a crystal line needs its measured position, width and
  strength, which you supply (`damped_oscillator`).
- The low-frequency Raman scattering of silica (below about 0.5 THz),
  Brillouin scattering and guided acoustic waves: the shipped models
  are fitted at terahertz frequencies and say nothing reliable there.
- Dispersive waves beyond single shifted resonances, dispersion beyond
  D2 in `SolitonComb`, the coupling of counter-propagating solitons and
  the measurement chain in the timing model.
- A check against a measured timing spectrum: the paper finds that the
  measurement it can compare with matches the vacuum-only model, in
  tension with the prediction, and proposes tests that can decide;
  there is no data yet that the package could be checked against.

### Checks (tests)

- Response models against a direct transform of `h(t)` (1.0e-7);
  Table S1 of the paper to its printed digits; the 32/5 and `pi^4/30`
  integrals (1e-12); the law never above the exact factor and within
  1.5 % from 118 to 250 fs (worst 0.9895); the long-pulse limit (worst
  4.1e-4); Corney and Drummond's printed `F(0) = 4.6e-2` (0.0465).
- The Raman LLE: `f_R = 0` gives the package's own matrices bit for
  bit; two paths to the Raman matrix (1.2e-16); the Jacobian against
  central differences (4.6e-11, falling as the step squared); the
  Newton state drifts in time at the speed Newton found (5e-6) and
  keeps its shape (1.1e-5); red shift, and a repetition-rate change of
  `D2` times the shift (within 1.3 %); the shock-term drift against
  Eq. (S5) (0.74 %).
- Raman noise in squeezing: equal to the classical detuning noise of
  `sqzcomb.technical` when only its zero-frequency part is kept
  (1e-12); the output noise integrates to the Lyapunov solution
  (1e-8).
- Timing: Supplement S5 ratios 1.1740 and 3.1028 (paper 1.174 and
  3.103), and 11.603 (11.605) with the pump fitted to the BW value at
  a detuning of 30.5; Table S2 for devices A and B within 0.4 %; 300,
  77 and 0 K for device A; the absolute spectra of Supplement S9
  within 0.23 % and the Kwon et al. phase noise within 0.032 dB; the
  silicon nitride comb of Section 6 within 0.4 %; the 146.1 pJ soliton
  energy; Bao et al.'s Eq. (1) against the two-sided vacuum spectrum
  (1 %); the crossing numbers of Supplement S12 (1.5e-3, with the
  crossing on the red side, see the limits page); window, longer window
  and whole ring agree (1e-5); a Monte-Carlo simulation of the
  nonlinear LLE within 25 % (measured -3.0 % and +6.4 %).

## 0.19.0 (2026-11-25)

The best fixed local-oscillator angle over a band for any model (the
port of two coupled rings included), a much faster worst-case angle
search, the gain a target squeezing needs with a detuned mode, the
answer to "what about an analyzer that averaged in dB?", and checks on
inputs that gave a wrong or NaN answer without an error.

### Added

- `optimal_band_angle(variance_at, weights=None, goal="mean")`: the
  best fixed angle over a band of frequencies, with the goals "mean",
  "worst" and "penalty" of `optimal_band_quadrature`, for a band given
  as any function of the angle (for example the variances at the port
  of a photonic molecule from `output_variance_ports`). It closes the
  0.18 limit "for the molecule's ports only the band average is
  offered". Solved exactly as for the single ring; the function is
  called about `n + 7` times for `n` frequencies, and its values are
  checked to have the form `c0 + c1 cos 2phi + c2 sin 2phi`. With a
  single-ring variance it returns exactly what
  `optimal_band_quadrature` returns, which now shares its code. README
  example 28.
- `gain_for_squeezing(..., delta=0.0)`: the detuning of the squeezed
  mode, in units of kappa/2 as in `single_mode_parametric`. The
  threshold moves to `sqrt(1 + delta^2)` (returned as `mu_threshold`),
  the local oscillator is taken to sit at the best angle for the chosen
  frequency and gain, and the jitter to scatter it around that angle.
  `mu_max` now defaults to None, which means just below that threshold
  (`1 - 1e-9` without detuning, as before). With `delta = 0` the
  function runs exactly as before. It closes the 0.16 limit "uses the
  single-mode model without detuning". README example 29.
- README example 30 and the docstring of `shot_noise_normalize`:
  traces from an analyzer that averaged in dB need no correction. A
  log-averaged value of Gaussian noise reads `10 gamma / ln 10 =
  2.507 dB` low when many readings are averaged (`gamma` is Euler's
  constant; HP Application Note 1303, "Spectrum Analyzer Measurements
  and Noise", literature number 5966-4008E, 1998, p. 8, gives 2.51 dB),
  but every noise trace reads low by the same factor, which cancels in
  the ratios the function returns, the dark subtraction included. This
  closes the 0.14 limit "it does not correct for an analyzer that
  averaged in dB"; no code changed for it.
- New test files `tests/test_band_angle_any.py` (11 tests),
  `tests/test_gain_detuned.py` (8), `tests/test_log_average.py` (3) and
  `tests/test_audit_019.py` (6).

### Changed

- The worst-case search of `optimal_band_quadrature` (`goal="worst"`
  and `"penalty"`) rules out most candidate angles before evaluating
  them: the largest curve at an angle is at least the largest of the
  few curves that top the band on a coarse grid, and a candidate whose
  bound is above the best own-minimum value cannot win. It returns
  the same angle as 0.18 bit for bit (tested against the 0.18 code on
  400 random curve families and at 400 frequencies). Measured on a
  shared machine with 2 CPUs, median of 5 calls, old and new code run
  in turn three times (the range over the runs is given): 400
  frequencies 0.34-0.47 s -> 0.04-0.13 s, 1000 frequencies
  5.0-10.3 s -> 0.13-0.50 s, 21 frequencies unchanged (2 to 8 ms
  either way, set by the machine load). `optimal_band_quadrature` also
  no longer evaluates the largest variance at each frequency, which no
  result used.
- `gain_for_squeezing`: `mu_max` defaults to None instead of
  `1 - 1e-9` (the same value when there is no detuning).
- README: examples 28 to 30, the new refusals, checks, corrections and
  limits; the note on the cost of example 27; 331 tests (303 in
  0.18.0). Examples 1 to 27 print the same as with 0.18.0.

### Fixed

- `noise_spectrum_db` accepted a negative linewidth and returned the
  curve of the positive one (the spectrum is even in the frequency); a
  negative gain swapped the two quadratures (`mu = -0.5`, `eta = 0.8`
  read +8.14 dB as "squeezed" at 1 MHz with `kappa_hz = 1e7`); a
  negative dark floor lowered the noise; a NaN frequency gave NaN. All
  are refused. `parametric_spectra_model` and `molecule_spectra_model`
  refuse a linewidth that is not positive. The fit and the planner use
  the unchecked path internally and give the same numbers as before.
  Tests: `test_noise_spectrum_db_refuses_a_negative_linewidth_gain_or_floor`,
  `test_spectra_models_refuse_a_negative_linewidth`,
  `test_planner_with_a_dark_floor_still_works` (a check of a call that
  was already right).
- `output_quadrature_variance`, `output_covariance_xxpp` and
  `output_variance_ports` returned NaN for a NaN or infinite analysis
  frequency, a NaN angle or a NaN thermal occupation, without an error.
  They now refuse; `optimal_quadrature` and the band functions refuse a
  non-finite frequency with a clear message. Test:
  `test_spectra_refuse_nan_frequency_angle_and_occupation`.
- `phase_noise_variance` accepted a negative variance and returned a
  negative one (`(-0.1, 2.0, 0.1)` gave -0.079), and a NaN offset;
  `detected_variance` let a NaN variance through. Test:
  `test_phase_noise_variance_refuses_negative_variances_and_nan`.
- `thermal_occupation` (NaN frequency or temperature),
  `threshold_power` (NaN detuning) and `intracavity_photons` (NaN
  intensity) returned NaN instead of an error;
  `thermal_occupation` also refuses an infinite frequency or
  temperature now. Test: `test_unit_helpers_refuse_nan`.

### Not included

- Converting the parametric gain into a pump power in
  `gain_for_squeezing`: it depends on the device (for a Kerr comb, on
  the detuning and the comb state), not on numbers the package has.
- A worst-case bound on the cost of the band search: the faster search
  is exact and much quicker on the bands tried, but when many curves
  share the top of the band few candidates can be ruled out, and the
  cost can still grow with the cube of the number of frequencies.
- A correction for analyzer traces that are not pure Gaussian noise
  (a laser tone or a pickup line in the trace) when averaged in dB:
  such a trace reads low by an amount that depends on the signal, which
  the package cannot know.
- The other open limits of earlier versions (see the README): material
  constants, a whole comb above threshold beyond one or two modes, a
  pump that changes within one round trip, the purity from one measured
  pair, a calibration error that differs between traces or with
  frequency, and transmission scans bent by heating or with a second
  light path. Each needs data or a model the package does not have.

### Checks (tests)

- `optimal_band_angle` on the port of a detuned molecule against a
  721-angle scan refined by a bounded minimizer on the port variances
  (relative 1e-9; measured 9e-16), each frequency's own optimum against
  a bounded minimization (measured 4e-16), exact equality with
  `optimal_band_quadrature` for a single-ring variance, and agreement
  through a molecule with `J = 0` (angle measured 3e-15, variances
  5e-15).
- `gain_for_squeezing` with a detuning against the output noise written
  out in real quadratures (a 2 x 2 calculation independent of the
  package's complex form): target measured 3e-15 dB, antisqueezing
  4e-15 dB, best value 9e-14 dB; a 4000-point scan of the gain; the
  threshold `sqrt(1 + delta^2)`; the purity of the lossless output
  (`V_min V_max = 1/4`, measured 7e-16), which makes the antisqueezing
  at the target and the best value with jitter independent of the
  detuning (measured 4e-15 dB); `delta = 1e-6` against `delta = 0`
  (relative 7e-13).
- The log-averaging bias against a numerical integral (measured
  relative 4e-15) and seeded simulations of log-averaged Gaussian
  noise with 4 and 4000 readings per value (results within 1.3 of their
  error bars of the truth).
- The faster search against the 0.18 code, bit for bit.
- Each fix above has a test that fails on 0.18.0.
- Results: 326 passed and 5 skipped (the QuTiP tests) on Python 3.13
  with NumPy 2.5.5 and SciPy 1.18.1, and on Python 3.9 with NumPy 2.0.2
  and SciPy 1.13.1; 331 passed on Python 3.10 with the oldest pinned
  versions (NumPy 1.22.0, SciPy 1.10.0, QuTiP 4.7.0). All 30 README
  examples rerun in both the current and the oldest environment print
  exactly the output shown.

## 0.18.0 (2026-11-10)

The escape efficiency and the coupling regime from the phase of a
transmission scan, the fixed local-oscillator angle with the best worst
case over a band, five inputs that gave a wrong answer without an error,
and a CI runner that still has Python 3.9.

### Fixed

- A drift matrix whose damping was not the decay rate the input-output
  relations use gave a wrong number without an error. The single-ring
  functions couple every mode to its port and loss baths with a total
  decay rate of 1 (in units of kappa/2), and the port functions with
  the rates `gammas`; vacuum comes out right only when M damps each
  mode at that same rate (the Hermitian part of each diagonal block of
  M equal to -I, or to -diag(gammas)). A passive mode with damping 0.5
  (for example from `drift_from_qutip(H, [0.5])`) gave 4.500 instead of
  the vacuum level 0.5 through `output_quadrature_variance` (`eta = 1`,
  `omega = 0`);
  the passive molecule `photonic_molecule(0, 1, gamma=9)` read through
  `output_variance_ports` with `gammas=[1, 1]` gave 0.340, an apparent
  -1.67 dB of squeezing with no pump at all, instead of 0.500;
  `gammas=[1, -9]` gave NaN; and `intracavity_covariance` with
  `gammas=[1, 1]` gave `<a a^dag>` = 0.92 and 0.12 for that passive
  (vacuum) state instead of 1 and 1, i.e. negative photon numbers. Such
  inputs are now refused, by `output_quadrature_variance`,
  `output_covariance_xxpp`, `optimal_quadrature`,
  `optimal_band_quadrature`, the output-entanglement functions,
  `output_variance_ports`, `intracavity_covariance`,
  `covariance_evolution` and `temporal_mode_variance` (the drift
  matrices the package builds pass, with the decay rates they come
  with). The classical-noise functions are unchanged: their added
  variance is a linear response that does not rely on this balance.
  Tests:
  `test_single_ring_functions_refuse_a_damping_other_than_one`,
  `test_port_functions_refuse_gammas_that_do_not_match_m`,
  `test_intracavity_and_pulsed_refuse_mismatched_gammas`.
- `intracavity_covariance` accepted a marginally stable drift matrix.
  Around a soliton the translation mode has a growth rate of exactly
  zero, and the steady covariance is infinite along it; where rounding
  put that rate just below zero (-5.1e-14 for the soliton with
  `F = 1.9`, `alpha = 3`, `d2 = -4` on 48 points) the solve returned
  entries up to 1.5e14, set by rounding. A largest growth rate within
  1e-6 of zero is now refused as marginal (the tolerance of the
  spectra), unless `allow_marginal=True` (new argument) says the state
  is genuinely stable this close to threshold; a rate of zero or more
  is refused regardless. Calls within 1e-6 of threshold, which were
  right before, now need that flag and then give the same numbers:
  `single_mode_parametric(1 - 5e-7)` gives the antisqueezed variance
  1.0000000000839e6 against the closed form `1 / (2 (1 - mu))` = 1e6.
  Test: `test_intracavity_covariance_refuses_a_marginal_drift_matrix`.
- `lle_evolve` ran `round(t_end / dt)` steps of `dt` and so stopped
  early or late. For a flat field without pump (`F = 0`, `alpha = 0.3`,
  `|psi0| = 1e-3`), where `|psi(t)| = |psi0| e^{-t}` exactly,
  `t_end = 0.25` with `dt = 0.1` gave 8.187e-4 (the value at
  `t = 0.2`) instead of 7.788e-4, and `t_end = 0.04` with `dt = 0.1`
  returned `psi0` unchanged (1.000e-3 instead of 9.608e-4). The step is
  now shortened to `t_end / ceil(t_end / dt)` when `t_end` is not a
  whole number of steps; when it is (to a relative 1e-9), `dt` is kept
  and the result is the same as before, bit for bit. A step `dt <= 0`
  (a negative one returned `psi0`) and a negative or infinite `t_end`
  are refused. Test: `test_lle_evolve_ends_at_t_end`.
- `fluctuation_matrix` (and through it `molecule_fluctuation_matrix`
  and `vernier_molecule_fluctuation_matrix`) accepted a mode listed
  twice and kept it as two copies coupled to each other, which doubled
  its Kerr coupling: for the flat state of README example 3 at
  `eta = 0.8`, `modes=[0, 0]` read -1.279 dB at the best angle instead
  of the -4.194 dB of `modes=[0]`. A fractional mode number was cut to
  an integer (`modes=[0, 0.6]` was `[0, 0]`, the same wrong answer).
  Both are now refused, as is an empty list. Test:
  `test_fluctuation_matrix_refuses_repeated_and_fractional_modes`.
- `max_phase_noise` returned NaN for a NaN target instead of an error.
  Test: `test_max_phase_noise_refuses_a_nan_target`.

### Added

- `fit_complex_transmission(f_hz, transmission, sigma=None,
  fit_delay=True)` and `through_amplitude(...)`: the loaded linewidth,
  the escape efficiency and the coupling regime from a scan of the
  complex through-port transmission (amplitude and phase). The power
  transmission cannot tell an over-coupled ring from an under-coupled
  one (`eta` and `1 - eta` give the same dip); the complex transmission
  traces a circle of radius `eta` around `1 - eta` that holds the
  origin only when `eta > 1/2`, so the fit returns one `eta` with one
  error bar, `regime` ("over", "under", or "critical" within 3 sigma of
  1/2), `kappa_ex`, `kappa_0`, and allows for an unknown level, phase
  and delay of the setup and either phase convention of the instrument.
  Checked against the through-port amplitude built from the package's
  drift matrix and resolvent (relative 1e-14), the circle identity
  (1e-14), noise-free recovery in both phase conventions for five
  efficiencies including critical coupling (relative 1e-9), the power
  fit of the same noisy scans (it lands on the right one of the two
  power-fit answers), and 80 seeded noisy scans for each of two
  efficiencies (scatter between 0.91 and 1.09 times the reported error
  bars of the efficiency, linewidth, center, `kappa_ex`, `kappa_0` and
  delay; mean chi-square within 0.4 % of its degrees of freedom).
  README example 26.
- `optimal_band_quadrature(..., goal="worst")` and `goal="penalty"`:
  the fixed local-oscillator angle with the best worst case over the
  band, either the least squeezed frequency as squeezed as possible, or
  the largest shortfall from each frequency's own best angle as small
  as possible. Both are solved exactly: each variance, divided by its
  reference, is `c0 + c1 cos 2phi + c2 sin 2phi`, and the largest of
  such curves is lowest at the minimum of one of them or where two of
  them cross, both found in closed form. The default `goal="mean"` is
  unchanged; every goal now also returns `worst_db` and
  `worst_penalty_db`. Checked against hand-solvable envelopes, a scan
  of 200001 angles refined by a bounded minimizer on variances built
  from `output_covariance_xxpp` (never worse; within a relative 1e-8;
  angle within 1e-6), the optimality conditions of a minimax, and the
  limits with one best angle. For the band of README example 20 the
  largest shortfall drops from 0.271 dB (best average) to 0.108 dB,
  for 0.008 dB of band average. README example 27.
- New test files `tests/test_audit_018.py` (14 tests),
  `tests/test_complex_resonance.py` (19) and
  `tests/test_band_worst_case.py` (10).

### Changed

- CI: the test workflow runs on `ubuntu-24.04` instead of
  `ubuntu-latest`, which is now Ubuntu 26.04 and has no Python 3.9 (so
  every run failed). The publish workflow is unchanged.
- `intracavity_covariance` calls a largest growth rate between 0 and
  1e-6 marginal instead of above threshold (still refused).
- README: examples 26 and 27, the new refusals, checks, corrections and
  limits, a note on decay rates under "Units and conventions"; 303
  tests (260 in 0.17.0). Examples 1 to 25 print the same as with
  0.17.0.

## 0.17.0 (2026-10-18)

Loss and phase jitter told apart from squeezing pairs at several pump
levels, resonances split by backscattering, a wrong error bar of the
transmission fit fixed, a faster photonic-molecule model, two test
tolerances tied to their floating-point limits, and a third tutorial.

### Fixed

- `fit_resonance_transmission(..., branch=...)` gave wrong error bars
  for `kappa_ex_hz` and `kappa_0_hz`. The derivative of the escape
  efficiency with respect to the dip depth D, which is
  `-1 / (4 sqrt(1 - D))` on the over-coupled branch and
  `+1 / (4 sqrt(1 - D))` on the under-coupled one, had the opposite
  sign on both, which flipped the term that carries the (strong,
  negative) correlation of the linewidth and the depth. Over-coupled
  ring (`kappa = 100 MHz`, `eta = 0.8`, 121 points over +/- 300 MHz,
  1 % noise): `kappa_0_hz_sigma` 0.325 MHz -> 0.171 MHz (Monte Carlo
  scatter of 400 scans: 0.166 MHz), `kappa_ex_hz_sigma` 0.768 MHz ->
  0.946 MHz (scatter 0.900 MHz). Under-coupled ring (`eta = 0.3`):
  `kappa_ex_hz_sigma` 0.427 MHz -> 0.197 MHz (scatter 0.189 MHz),
  `kappa_0_hz_sigma` 0.452 MHz -> 0.735 MHz (scatter 0.695 MHz). The
  fitted values, `kappa_hz`, `eta_esc` and `eta_sigma` were right and
  are unchanged. Test: `test_kappa_ex_and_kappa_0_error_bars`.

### Added

- `fit_squeezing_pairs(sq_db, anti_db, sigma_db, sigma_anti_db=None,
  fit_jitter=True, dark_noise=0, dark_in_reference=False)`: the total
  efficiency and the local-oscillator phase jitter shared by squeezed /
  antisqueezed pairs measured at several pump levels, with error bars,
  each pair's source level, and a chi-square check. One pair cannot
  separate loss from jitter (`infer_source` needs the jitter given);
  several pairs can, because loss pulls every pair toward shot noise by
  the same fraction while jitter mixes in a part of the antisqueezing,
  which grows with the pump. Model: a pure source per pair (no law
  between pump power and gain assumed), the jitter law of
  `phase_noise_variance`, then the efficiency and a stated dark noise
  as in `detected_variance`. Checked against the package's own forward
  path (the output of `single_mode_parametric` behind an escape
  efficiency, at three analysis frequencies, is exactly such a source:
  efficiency to 1e-8, jitter to a relative 1e-6), against
  `infer_source` for one pair without jitter (relative 1e-10), and by
  150 seeded noisy sets (scatter 0.75 to 1.3 times the error bars). The
  analysis follows how experiments describe loss and jitter, for
  example B. Shajilal et al., arXiv:2211.06632 (2022), who model their
  squeezing and antisqueezing against pump power with a total
  efficiency and a jitter angle. README example 24.
- `split_transmission(...)` and `fit_split_resonance(f_hz,
  transmission, sigma, fit_slope=False)`: a through-port dip split into
  a doublet by backscattering, the coupled-mode model of the clockwise
  and counterclockwise modes of T. J. Kippenberg, S. M. Spillane and
  K. J. Vahala, Opt. Lett. 27, 1669 (2002). Returns the linewidth of
  each standing-wave mode, the escape efficiency, the splitting and
  the center with error bars, for the under- and the over-coupled
  regime (a resolved doublet is not symmetric under
  `eta -> 1 - eta`, so a regime that does not fit is reported as such),
  and their chi-square difference. The transmission is derived in the
  `sqzcomb.resonance` docstring and checked against the drift matrix
  of `photonic_molecule` (relative 1e-13 at 140 points), noise-free
  recovery (1e-8) and 40 seeded noisy scans. `fit_resonance_transmission`
  now names it when it refuses a doublet. README example 25.
- New test files `tests/test_squeezing_pairs.py` (9 tests),
  `tests/test_split_resonance.py` (9) and `tests/test_audit_017.py`
  (6), and one more test in `tests/test_tutorials.py`.

### Changed

- `through_transmission` (and the new `split_transmission`) refuse a
  center frequency or baseline that is not finite (it returned an
  all-NaN curve).
- `output_variance_ports` is split into its input checks, the
  resolvent and the evaluation (private helpers); its operations and
  results are unchanged. `molecule_spectra_model` uses the helpers (see
  Performance) and has type hints.
- Tests: two tolerances now follow the floating-point error they have
  to allow. The comparison of the variance at the best angle with
  `c0 - r` in `test_optimal_quadrature_is_bit_identical_to_the_per_angle_path`
  used a fixed relative 1e-13, but the error of `c0 - r` is a few
  `eps * v_max`, which relative to `v_min` grows with `v_max / v_min`
  (about 40 there; measured differences up to 1.1e-14 on one machine,
  2.2e-15 on another); the bound is now `64 eps v_max`.
  `dark_from_clearance_db(10.0) == 0.05` held only with a correctly
  rounded `pow`; it is now compared to two units of rounding. An audit
  of every `approx`, `isclose` and `allclose` in the suite, run on this
  machine with and without its AVX-512 code paths (NumPy and OpenBLAS)
  and with the oldest dependencies, found no other comparison using
  more than a third of its tolerance on rounding error.
- Packaging: a new `MANIFEST.in` puts `examples/` into the source
  distribution, so that the tutorial tests run from an unpacked sdist
  instead of being skipped (checked with `python -m build` and by
  running `tests/test_tutorials.py` from the unpacked archive).
- README: examples 24 and 25, the third tutorial, the new refusals,
  checks, correction and limits; 260 tests (235 in 0.16.0).

### Performance

Measured on the same machine (2 shared CPUs), old and new code run in
turn, three times; the range over the three runs is given:

- `molecule_spectra_model` (30 frequencies, both traces): 5.0 to 5.3
  times faster (99-108 ms -> 20 ms per call, median of 9 calls). The
  input checks and the stability test now run once per call and the
  resolvent is built once per frequency for both angles, instead of
  once per frequency and angle. Each value comes from the same
  operations as `output_variance_ports`; tested against the old
  per-call path, kept in the test, to a relative 1e-13
  (`test_molecule_model_matches_the_per_call_path`).
- As a result a five-parameter molecule fit with `fit_spectra_model`
  (the model of `test_molecule_model_round_trip`, 25 frequencies) is
  3.9 to 5.5 times faster (20-27 s -> 4.5-5.6 s, one fit per run),
  with the same fitted parameters.

### Tutorials

- `examples/tutorial_loss_and_jitter.py`: raw analyzer traces at six
  pump levels -> squeezed and antisqueezed levels with error bars ->
  the total efficiency and RMS jitter they share -> each pair alone,
  which reads the jitter as loss -> the gain for -6 dB and the deepest
  reachable squeezing, with error bars that carry the correlation of
  efficiency and jitter (checked against a Monte Carlo over the fitted
  covariance). Synthetic data with a fixed seed; runs in a few
  seconds; `tests/test_tutorials.py` checks its output.

## 0.16.0 (2026-10-17)

Three wrong answers fixed (symplectic eigenvalues, the output variance
close to threshold, the negativity of strongly entangled pairs), the
linewidth and escape efficiency from a transmission scan, the gain a
target squeezing needs, faster drift matrices and noise models, and
two end-to-end tutorials.

### Fixed

- `symplectic_eigenvalues` returned the smallest eigenvalue twice and
  dropped the larger ones whenever they differed: `diag(1, 3, 1, 3)`
  gave `[1, 1]` instead of `[1, 3]`, and README example 5 printed
  `[1.0484 1.0484]` instead of `[1.0484 1.2429]` (the product of the
  correct pair, squared, is `det sigma` = 1.6980). States whose
  eigenvalues are all equal (pure states, vacuum, one mode) and the
  entanglement test, which uses the smallest one, were not affected.
  It now also refuses a matrix that is not square with an even size,
  or holds NaN or infinity. Test:
  `test_symplectic_eigenvalues_are_not_duplicated`.
- Close to threshold the output variance lost its accuracy and could
  be negative. `output_quadrature_variance` for
  `single_mode_parametric(0.9999)` at `eta = 1`, `omega = 0`,
  `phi = pi/2` gave -2.107e-8 instead of 1.250e-9 (closed form), and
  for `mu = 0.999999`, `eta = 0.99` gave 4.920e-3 instead of 5.000e-3
  (0.07 dB too much squeezing); `optimal_quadrature` gave -2.98e-8 and
  4.883e-3 for the same cases. Cause: the variance was read off the
  assembled output matrix (`u^dag S u`), which subtracts numbers of the
  size of the antisqueezed variance, and the best-angle functions
  computed `c0 - r`, the same subtraction. The variance is now summed
  from the rows `u^dag T` of the transfer matrices (a sum of
  non-negative terms, with the reflected input subtracted after the
  projection) in `output_quadrature_variance` and
  `output_variance_ports`; `optimal_quadrature`,
  `optimal_band_quadrature` and, for a scalar function,
  `quadrature_extremes` evaluate the variance at the best angle. After
  the fix the two cases above give 1.250e-9 (relative error 2e-9) and
  5.000e-3 (relative 1e-14). Away from threshold the results agree
  with 0.15.1 to rounding: largest relative difference 1.1e-14 over
  900 random single-ring, molecule and best-angle cases with
  `|mu| <= 0.95`; fitted values move at the 1e-10 level (README
  example 7: `mu` 0.54736251263 -> 0.54736251266), and every README
  example and `examples/squeezing_vs_coupling.py` print the same
  digits as before. Test:
  `test_near_threshold_variance_is_accurate_and_positive`.
- The logarithmic negativity of strongly entangled pairs lost its
  accuracy: a two-mode squeezed vacuum (`E_N = 2r`) gave 7.99931 at
  `r = 4` and `inf` at `r = 5`; `output_entanglement` for a twin beam
  at 90 % escape gave 2.31444 instead of 2.30258 at `mu = 0.999` and
  `inf` at `mu = 0.9999` (exact: `-ln(2 V_min)`). Cause:
  `nu^2 = (Delta - sqrt(Delta^2 - 4 det)) / 2` subtracts two nearly
  equal numbers. It is now `2 det / (Delta + sqrt(Delta^2 - 4 det))`,
  the same number without the subtraction: 8.000000000, 10.00000001,
  2.302582842 and 2.302585152. A matrix whose determinant rounds to
  zero or below (beyond double precision, or not a covariance) is now
  refused instead of giving `E_N = inf`. Tests:
  `test_strong_tmsv_negativity_equals_2r`,
  `test_output_entanglement_near_threshold`,
  `test_singular_covariance_is_refused_not_infinite`.

### Added

- `fit_resonance_transmission(f_hz, transmission, sigma=None,
  branch=None, fit_slope=False)` and `through_transmission(...)`
  (new module `sqzcomb.resonance`): the loaded linewidth and the
  escape efficiency from a laser sweep across one resonance, the
  measurement `RingSpec` needs. The through-port dip
  `1 - 4 eta (1 - eta) / (1 + x^2)`, `x = 2 (f - f0) / kappa`, is the
  mean-field form of the package's input-output relation
  `T_ex = 2 eta G - 1`. Both escape efficiencies that fit the dip
  (over- and under-coupled) are returned with error bars, and
  `eta_esc` only for the branch named; a chi-square test refuses a
  split or distorted resonance. Checked against the transfer matrix
  built from the package's drift matrix (relative 1e-14), the
  on-resonance form `((kappa_0 - kappa_ex) / (kappa_0 + kappa_ex))^2`
  (critical coupling as observed by M. Cai, O. Painter
  and K. J. Vahala, Phys. Rev. Lett. 85, 74 (2000),
  doi:10.1103/PhysRevLett.85.74), noise-free recovery (relative
  1e-9) and 120 seeded noisy scans (scatter within 0.75 to 1.3 times
  the reported error bars). README example 22.
- `gain_for_squeezing(target_db, eta, omega=0, theta_rms=0,
  dark_noise=0, dark_in_reference=False)`: the smallest parametric
  gain that gives a target detected squeezing, and the best gain when
  phase jitter limits it, with a refusal (and the best reachable value)
  for a target no gain reaches. Checked against
  `output_quadrature_variance` (1e-10 dB), the threshold limit
  `10 log10(1 - 4 eta / (4 + omega^2))` and a 1501-point scan of the
  gain. README example 23.
- New test files `tests/test_audit_016.py` (21 tests),
  `tests/test_resonance.py` (9), `tests/test_gain_planning.py` (8)
  and `tests/test_tutorials.py` (2).

### Changed

- `fluctuation_matrix` builds its matrix with index arrays instead of
  a double Python loop; `noise_spectrum_db` and
  `parametric_spectra_model` run the input checks once and build each
  frequency's resolvent once (see Performance).
- `optimal_quadrature`: `v_min` and `v_max` are the variances at
  `phi_min` and `phi_max` (exactly `output_quadrature_variance` there)
  instead of `c0 -/+ r`; the angles and `mean` are unchanged. The 0.15
  test that compared `v_min` with `c0 - r` bit for bit now checks the
  angles bit for bit and the variances against the scalar path.
- `quadrature_extremes` with a scalar function makes two more calls,
  at the two angles it found.
- Type hints on the new functions and on `output_quadrature_variance`,
  `optimal_quadrature`, `quadrature_extremes`, `output_variance_ports`,
  `symplectic_eigenvalues` and `fluctuation_matrix`.
- README: examples 22 and 23, a Tutorials section, the corrected line
  of example 5, the new refusals, checks, corrections and limits;
  235 tests (195 in 0.15.1).

### Performance

Measured on the same machine (2 shared CPUs) as the median of 9 to 31
calls, old and new code run in turn, three times; the range over the
three runs is given because the machine was shared:

- `fluctuation_matrix`: 40 to 57 times faster at 64 modes (13 ms ->
  0.2 ms), 6 to 20 times at 128 and 10 times at 256 (0.17-0.26 s ->
  16-25 ms). Bit-identical, including modes off the grid: tested
  against the old loop, kept in the test
  (`test_fluctuation_matrix_is_bit_identical_to_the_loop`).
- `noise_spectrum_db` (25 frequencies): 2.7 to 9 times faster.
  Bit-identical to calling `output_quadrature_variance` at each
  frequency, the old structure, kept in the test
  (`test_noise_models_are_bit_identical_to_the_per_call_path`); the
  same holds for `parametric_spectra_model`.
- As a result `fit_noise_spectra` (README example 7) is 1.8 to 2.2
  times faster and `plan_noise_measurement` 1.9 to 2.9 times.

### Tutorials

- `examples/tutorial_ring_calibration.py`: transmission scan ->
  linewidth and escape efficiency, threshold -> `g0`, then the gain
  for -4 dB with loss and jitter, all with error bars.
- `examples/tutorial_squeezing_measurement.py`: raw analyzer traces in
  dBm -> shot-noise-normalized spectra -> fit with a shot-noise
  calibration error -> the efficiency again from one measured pair.
- Both use synthetic data made with a fixed seed from stated true
  values, run in a few seconds, and print the output quoted in their
  docstrings and in the README; `tests/test_tutorials.py` checks it.

## 0.15.1 (2026-10-10)

Citation corrections and packaging.

### Fixed (documentation)

- `detection.py`: the comment on phase noise said that D. J. Dean et
  al., "Practical limits on integrated squeezers" (npj Nanophotonics 3,
  31 (2026)) reach the same Gaussian-average expression and call phase
  noise "a dominant practical limit". The paper uses the same rotation
  law for a phase error, finds that phase noise matters mainly at very
  high gain, and names external loss as what has limited most
  integrated measurements. The comment now says that, and gives the
  volume and article number.
- `inference.py`: Karnik et al., arXiv:2605.27607 was cited as an
  example of the lumped-loss, pure-state inversion this module does.
  They infer their 18 dB with a distributed loss-and-squeezing model
  that also includes phase noise; the docstring now says so.
- Packaging: the license is now given as the SPDX expression
  `license = "Apache-2.0"` with `license-files = ["LICENSE"]`, and the
  old license table and license classifier are gone. Building no longer
  prints setuptools' deprecation warnings (their support ends on
  2027-02-18). Building from source now needs setuptools 77 or newer;
  installing the package is unchanged.

## 0.15.0 (2026-10-10)

Four silent wrong answers fixed, the uncertainty of the shot-noise
reference carried through fitting, planning and inference, and the
best fixed local-oscillator angle for a band.

### Fixed

- `output_variance_ports` and `classical_noise_variance_ports` gave a
  mode named twice among the modes read twice its weight, so the
  variance came out doubled: for the twin beam of README example 5
  (`eta = 0.8`, `omega = 0`, `phi = 0.3`) `mode_index=[1, 1]`, or
  `port_mode=[1, 1]` with the default `mode_index`, returned 3.84444
  instead of 1.92222 (the single-mode value, which the separate
  `output_quadrature_variance` path also gives). The noise added by
  `classical_noise_variance_ports` doubled the same way (0.061779
  instead of 0.030889 in the test case). Now a ValueError. A repeated
  port with distinct modes read is still accepted and gives the same
  number as before. Test: `test_repeated_read_mode_is_refused_not_doubled`.
- `noise_spectrum_db` returned the antisqueezed curve for every
  quadrature name other than `"squeezed"`: `"Squeezed"` gave +8.141 dB
  at 1 MHz instead of the squeezed -5.210 dB (`mu = 0.5`,
  `eta = 0.8`, `kappa_hz = 10e6`). Unknown names are now refused;
  `"anti"` and `"antisqueezed"` give the same curve as before. Test:
  `test_noise_spectrum_db_refuses_unknown_quadrature`.
- A NaN efficiency passed `lossy_channel_xxpp`, and
  `ppt_symplectic_eigenvalue` let a NaN matrix through, so
  `output_entanglement(..., detection_efficiency=nan)`,
  `logarithmic_negativity` and `entanglement_report` reported
  `E_N = 0`, "not entangled" (the README twin beam has `E_N = 1.2417`,
  0.6887 at 70 % detection). Both now raise ValueError; a non-finite
  covariance is refused by `lossy_channel_xxpp` too. Test:
  `test_nan_efficiency_or_covariance_gives_no_entanglement_verdict`.
- `soliton_seed` returned an all-NaN seed for `alpha < 0` (only a
  RuntimeWarning) and raised ZeroDivisionError for `alpha = 0`; it now
  refuses a detuning that is not positive, and `n_pulses < 1` (which
  returned a flat seed with no pulse). Test:
  `test_soliton_seed_refuses_nonpositive_detuning`.
- The `soliton` module docstring gave the seed width as
  `sqrt(|d2| / alpha)`; the code's `sqrt(|d2| / (2 alpha))` is the
  exact sech width in this package's convention (derivation added to
  the docstring). Docstring only.
- `master_output_spectrum`'s docstring said `eta` in (0, 1]; the code
  accepts [0, 1], and `eta = 0` correctly gives the vacuum level.
  Docstring only.

### Added

- `optimal_band_quadrature(M, eta, omegas, mode_index, n_modes,
  weights=None, ...)`: the fixed LO angle that minimizes the
  (optionally weighted) band average of the output variance, exactly
  (the average keeps the form `c0 + c1 cos 2phi + c2 sin 2phi`), with
  the per-frequency variance at that angle, the per-frequency optimum
  and the penalty in dB. Checked against the eigenvectors of the
  band-averaged covariance blocks of `output_covariance_xxpp`, a
  181-angle scan, the real-gain closed form and the single-frequency
  limit. README example 20.
- `calib_sigma_db` for `fit_noise_spectra`, `plan_noise_measurement`
  and `infer_source`: the 1-sigma error of the shot-noise reference,
  an offset in dB shared by every point of both traces. The fit adds
  the offset as a parameter constrained by `N(0, calib_sigma_db^2)`,
  which is exactly the generalized least-squares fit with
  `C = diag(sigma_db^2) + calib_sigma_db^2 (all ones)`; the planner
  removes the offset by the Schur complement of the information
  matrix; `infer_source` propagates it with full correlation,
  `sigma_db^2 |g|^2 + calib_sigma_db^2 (g_sq + g_anti)^2`.
  `NoiseFit` gets the field `calib_offset_db` (default None). Checked
  against the explicit matrix formula built from the closed-form
  spectra, closed-form gradients of the pure-state inversion, and
  seeded Monte Carlo with a common offset (where the plain fit
  scatters more than 3 times its own error bar). README example 21.
- New test file `tests/test_calibration_band.py` (12 tests).

### Changed

- `optimal_quadrature` checks its inputs and builds the output matrix
  once per frequency instead of once per frequency and angle; its
  results are identical to 0.14.0 (tested with exact equality).
- Type hints on `noise_spectrum_db`, `plan_noise_measurement`,
  `infer_source` and the new function.
- `CITATION.cff` lists the associated Optics Express paper under
  `references`.
- README: examples 20 and 21, the new refusals, checks, corrections
  and limits; 195 tests (183 in 0.14.0). Examples 1 to 19 and
  `examples/squeezing_vs_coupling.py` print the same as with 0.14.0
  (checked by running them).
- Nothing else changes: apart from the fixes above and the other new
  refusal of invalid input (a non-finite covariance in
  `lossy_channel_xxpp`), which now raise ValueError, no existing call
  returns a different number.

## 0.14.0 (2026-09-30)

Exact best quadrature angle, the whole detection budget at once, raw
analyzer traces, thermal baths and marginal stability for the
molecule's ports, and input checks that close silent wrong answers.

### Fixed

- `output_quadrature_variance`, `output_covariance_xxpp`,
  `output_entanglement` and `output_entanglement_spectrum` accepted an
  escape fraction `eta` outside [0, 1]: the variance and covariance
  came out NaN (only a NumPy RuntimeWarning), and the entanglement
  functions returned `E_N = 0` (twin beam of README example 5 at
  `omega = 0`: 0.0 at `eta = 1.5`; 2.1972 at `eta = 1`). Now a
  ValueError.
- A negative mode index was accepted by `output_quadrature_variance`,
  `output_variance_ports`, `classical_noise_variance` and
  `classical_noise_variance_ports`; in the doubled vector it read the
  last mode at `-phi` (for `photonic_molecule(0.5, 1.0, delta_a=0.4)`,
  `eta = 0.5`, `omega = 0`, `phi = 0.4`: 0.50975, the value at `-phi`,
  instead of 0.43468). `mode_index_b == mode_index` returned twice the
  single-mode variance (2.7778 instead of 1.3889 in a twin-beam case);
  an `n_modes` that does not match the drift matrix failed with a
  shape error or, in `output_covariance_xxpp`, after the stability
  check. All are now refused up front with a message.
- `output_variance_ports` refused a marginally stable drift matrix as
  "above threshold" and had no `allow_marginal`.
- `load_spectra_csv` accepted `nan`/`inf` in the dB columns and a
  non-positive `sigma_db`.
- The `pulsed` module docstring referred to a `homodyne_readout`
  function that does not exist.
- The package docstring (`sqzcomb.__init__`) still called the
  associated paper "under review"; it now cites it as published,
  consistent with the README: Optics Express 34(18), 34822-34834
  (2026), doi:10.1364/OE.612248.

### Added

- `quadrature_extremes(variance_at)`: exact smallest and largest
  variance over the LO angle and their angles, from three evaluations
  (every quadrature variance is `c0 + c1 cos 2phi + c2 sin 2phi`), with
  a fourth evaluation that refuses a function without that form.
  `optimal_quadrature(M, eta, omega, ...)`: the same for the output
  spectra, over an array of frequencies.
- `output_variance_ports(..., n_th_port=, n_th_loss=,
  allow_marginal=)`: thermal baths and marginal matrices, as the
  single-ring spectra already had.
- `detected_variance` / `detected_squeezing_db(...,
  dark_in_reference=True)`: the result against a shot-noise trace that
  carries the same dark noise, i.e. dark noise as the equivalent loss
  `dark_equivalent_efficiency(V_dark) = (1/2) / (1/2 + V_dark)` (the
  equivalence of J. Appel, D. Hoffman, E. Figueroa and A. I. Lvovsky,
  Phys. Rev. A 75, 035802 (2007); the formula is derived from the
  two-trace ratio in the docstring and tested).
- `required_efficiency(..., dark_noise=, v_antisqueezed=, theta_rms=,
  dark_in_reference=)` and `required_efficiency_db(..., anti_db=)`:
  the efficiency a target needs with dark noise and LO jitter too,
  exactly (the budget stays linear in the efficiency).
  `max_phase_noise(..., efficiency=, dark_noise=,
  dark_in_reference=)`: the jitter a target allows after loss and dark
  noise.
- `dark_from_clearance_db(clearance_db, trace_gap=True)`: a clearance
  read as the gap between an analyzer's shot-noise trace (which carries
  the dark noise) and its dark trace, V_dark = 0.5 / (10^(c/10) - 1);
  the default still reads it from the pure shot-noise level,
  V_dark = 0.5 * 10^(-c/10) (15 dB: 0.01633 against 0.01581). The
  docstring and README now say which is which.
- `lab.shot_noise_normalize`: raw analyzer traces in dBm (one row per
  repeated sweep) to dB relative to shot noise, averaged in linear
  power, with optional dark-trace subtraction, the dark variance in
  vacuum units, and a first-order standard error from the sweep
  scatter.

### Behavior changes

- `output_variance_ports` now uses the stability test of
  `output_quadrature_variance`: a largest eigenvalue real part within
  1e-6 of zero is marginal and needs `allow_marginal=True`. Before, any
  negative value was accepted (for `single_mode_parametric(1.0)`,
  exactly at threshold, the rounding gives -4.9e-32, and 0.13.0
  returned 0.21765 at `omega = 0.5`, `phi = pi/2`, `eta = 0.6`; 0.14.0
  refuses unless told, and then returns the same 0.21765 =
  0.5 (1 - 2.4 / 4.25)).
- The refusals listed under Fixed: calls that returned NaN, a wrong
  number or `E_N = 0` now raise ValueError. `dark_noise` must now be
  finite (infinity used to pass through), and a NaN clearance in
  `dark_from_clearance_db` is refused (it used to return NaN).
- `examples/squeezing_vs_coupling.py` uses `optimal_quadrature`
  instead of a 60-angle scan; its printed values change by at most
  0.001 dB (for example -2.125 -> -2.126 dB at eta = 0.5, -6.459 ->
  -6.460 dB at eta = 1.0).
- Nothing else changes: every README example 1 to 17 prints the same
  as with 0.13.0, and the defaults of `detected_variance`,
  `required_efficiency` and `max_phase_noise` return the same numbers
  bit for bit (tested).

### Tests

183 tests (164 in 0.13.0; with QuTiP 5.3.1 installed all ran, none
skipped). New files: `test_optimal_quadrature.py`,
`test_input_checks_ports.py`, `test_budget_traces.py`. References:
eigenvalues and eigenvectors of the output covariance (a separate code
path), single-mode closed forms, angle scans with their exact grid
error bound, the twin-beam identity `E_N = -ln(2 V_min)` (now 1e-10,
was 1e-6 with a scan), the single-ring path for the molecule's ports,
the exact thermal fixed point, round trips through the forward
detection maps, and a seeded Monte Carlo of repeated sweeps.

### Changed

- README: examples 18 and 19, the dark-noise convention, new refusals,
  checks and limits, and the 0.14.0 corrections.

## 0.13.0 (2026-09-23)

Beyond the limits listed in 0.12.1: above threshold, non-Gaussian
states, technical noise, pulsed pumping, rings with different line
spacings, more general inference and fitting. One bug fix.

### Fixed

- `output_quadrature_variance` and `output_variance_ports` read the
  quadrature at angle `-phi` instead of the documented `phi`
  (`X_phi = cos phi x + sin phi p`, the convention of
  `output_covariance_xxpp`). Results at `phi = 0`, `pi/2`, for the best
  angle over a scan, and at any angle with a real pump parameter and
  no detuning are unchanged (so is `fit_noise_spectra`); otherwise a
  0.12.1 result at `phi` belongs to `-phi`. The existing two-path test
  used only symmetric cases and missed it. New test:
  `test_phi_convention_scalar_equals_covariance_path`; the exact master
  equation (below) confirms the fix independently.

### Added

- `kerrpo`: `kerr_parametric_states`, `kerr_parametric_drift` -- bright
  steady states of the Kerr parametric oscillator above threshold, by
  algebra, and the drift matrix around each.
- `master`: exact Fock-space master equation -- `steady_state` and
  `master_evolve` (refuse a too-small basis when given the mode
  dimensions; `master_output_spectrum` always checks the detected
  mode), `master_moments`,
  `master_output_spectrum` (quantum regression theorem),
  `kerr_parametric_master`, `fock_operators`, `liouvillian`,
  `fock_state`, `coherent_state`, `wigner`, `wigner_negativity`.
- `technical`: classical (technical) noise carried through the
  linearized resonator -- `classical_noise_variance` (and `_ports`),
  drive vectors for resonance-frequency noise, pump amplitude/phase
  noise (one line, or every line a pulsed pump feeds) and
  parametric-gain noise, `lle_mode_amplitudes`,
  `normalized_psd`.
- `pulsed`: time-dependent Gaussian dynamics -- `covariance_evolution`,
  `temporal_mode_variance` (noise of a pulse-shaped output mode,
  including the reflected input noise and its correlation),
  `parametric_pulse_drift`.
- LLE: the pump may be a profile `F(theta)` (synchronous pulse
  pumping) or a function `F(t)`; `d1` adds the drift between pump
  pulses and the round trip, `d1 = 4 pi (f_rep - f_FSR) / kappa`.
  `lle_evolve`, `newton_state`, `continuation`, `fluctuation_matrix`
  and `molecule_fluctuation_matrix` accept them; defaults reproduce
  0.12.1 exactly.
- `vernier_molecule_fluctuation_matrix`, `ring_line_frequencies`: two
  rings with different line spacings (nearest-line pairing, refused
  when the pairing is not valid).
- `infer_source(purity=, theta_rms=, branch=)`: known source purity and
  LO phase jitter; two-answer cases are refused unless `branch` is
  given. The default is unchanged digit for digit.
- `fit_spectra_model`, `ModelFit`, `parametric_spectra_model`
  (optional detuning, jitter, dark floor), `molecule_spectra_model`
  (optionally detuned),
  `jitter_average`: fitting any spectrum model, with an
  identifiability check (scaled Jacobian condition number) and a
  multi-start check for equally good, different answers.
- `kerr_shift_from_n2`: `g0 = hbar omega0^2 c n2 / (n0^2 V_eff)` (as in
  I. S. Grudinin et al., Optica 4, 434 (2017), and Phys. Rev. A 105,
  053530 (2022)). Still no material values ship.

### Tests

164 tests (96 in 0.12.1). New files: `test_master_kerrpo.py`,
`test_technical.py`, `test_pulsed.py`, `test_vernier.py`,
`test_fitmodel.py`, `test_kerr_shift.py`; new cases in
`test_inference.py`. Independent references used: closed forms, QuTiP
(optional), analytic Kerr evolution, finite-difference Jacobians,
Lyapunov (time-domain) calculations, seeded simulations of the
equivalent classical noise equations, and the exact all-pairs model of
two passive rings. Passed on Python 3.9 and 3.11 and on the oldest
allowed versions (Python 3.10, NumPy 1.22.0, SciPy 1.10.0, QuTiP
4.7.0) before release.

### Changed

- README: seven new examples (11 to 17) with checked output, new
  glossary entries, the checks and refusals of the new functions, and
  a rewritten Limits section.

## 0.12.1 (2026-09-22)

A bug fix, a wider CI matrix, and a rewritten README.

### Fixed

- `lab.plan_noise_measurement` took its central-difference step in
  `eta` past 1. At `eta = 1`, which it accepts, the model returned NaN
  there, so the planner reported an identifiable design as not
  identifiable (`sigma` None) and `design_noise_frequencies` refused it
  ("even the full candidate list cannot determine the parameters").
  At that edge it now uses a backward difference. `fit_noise_spectra`
  was not affected.

### Tests

- `test_plan_and_design_work_at_full_efficiency` (tests/test_lab.py):
  at `eta = 1` the planner is identifiable, its information matrix is
  finite, its error bars match the fit's within 2 %, and
  `design_noise_frequencies` returns a design. It fails on 0.12.0.
  96 tests in total.

### Changed

- CI now also runs Python 3.10 (the matrix is 3.9 to 3.14), and a new
  `oldest-dependencies` job runs the suite on Python 3.10 with
  NumPy 1.22.0, SciPy 1.10.0 and QuTiP 4.7.0, the lowest versions
  `pyproject.toml` allows. No code change was needed for them.
- README rewritten for readers outside the field: a guide to the terms,
  units and conventions, ten examples each with the output it prints,
  the refusals, and the test checks with their real tolerances. The old
  README's short prediction example stopped with an "unstable" error;
  it said the xxpp export uses hbar = 2, which holds for
  `covariance_xxpp` but not for `output_covariance_xxpp` (vacuum
  0.5 I); and it listed Python 3.9-3.14 in CI, but 3.10 was not run.
- CONTRIBUTING.md: the dependency note said "NumPy only"; SciPy has
  been required since 0.9.0.

### Notes on earlier entries

- 0.12.0: "exact inverse ... machine precision" -- the test holds the
  efficiency to 1e-9 and the source variance to 1e-12, and the pure-state
  product V_s V_a = 1/4 to 1e-9. The error bars are central differences
  of the closed form, not exact derivatives; they match seeded Monte
  Carlo within 20 %.
- 0.11.0: "the greedy design never loses to a random subset" -- the
  test compares it with 30 random subsets of the same size.
- The old README: "Monte-Carlo scatter matching its reported
  uncertainties" (of the 0.9.0 noise-spectrum fit) -- the test accepts
  a scatter between 0.4 and 2 times the reported error bars (40 fits).

## 0.12.0 (2026-09-18)

Source inference, and a future-proofing pass.

- `inference.infer_source`: the closed-form inversion of a measured
  squeezing/anti-squeezing pair under the standard pure-state-plus-
  loss model -- the routine "inferred on-chip squeezing" of the
  2025-2026 literature (usage context: Ulanov et al., Nat. Commun.
  16, 10791 (2025); Karnik et al., arXiv:2605.27607) -- with its
  pure-state assumption stated, exact error propagation, and
  refusals for everything the algebra can catch (sub-vacuum
  uncertainty products, missing antisqueezing, implied efficiency
  outside (0, 1]).
- CI now also runs on Python 3.14.
- Anchors: the inversion is the exact inverse of the package's own
  `detected_variance` over a grid of sources and efficiencies (two
  code paths, machine precision); the inferred source restores
  V_s V_a = 1/4 exactly; error bars match seeded Monte Carlo; the
  published Ulanov pair runs to a physical efficiency with no paper
  number asserted; every refusal pinned.

## 0.11.0 (2026-09-17)

Lab adaptability: plan the measurement before taking it, and
calibrate the hardest ring number from a routine one.

- `lab.plan_noise_measurement`: predicted error bars for a planned
  noise-spectrum measurement -- the same (J^T W J)^-1 matrix the fit
  reports, evaluated before any data exists -- with a scale-invariant
  identifiability verdict. The single-quadrature degeneracy that
  `fit_noise_spectra` refuses after the fact is reported here before
  the beam time, by exact rank arithmetic.
- `lab.design_noise_frequencies`: greedy D-optimal choice of analysis
  frequencies (Pukelsheim, Optimal Design of Experiments, SIAM
  (2006)), refusing candidate lists that cannot identify the
  parameters.
- `lab.ring_from_threshold`: g0 calibrated from the measured comb
  threshold power by exact inversion of `threshold_power`'s
  F_th^2 = 1 + (alpha - 1)^2 identity, returning a ready-to-use
  `RingSpec` whose `reference` records the calibration, with the
  exactly propagated error bar.
- `lab.save_spectra_csv` / `load_spectra_csv`: a plain, checked CSV
  contract for measured spectrum pairs; round trips are exact.
- Anchors: planner and fit sigmas agree as two code paths of one
  matrix; the single-quadrature information matrix is exactly
  rank-deficient (unit-free singular value below 1e-8 of the largest)
  while the two-quadrature one is not; the greedy design never loses
  to a random subset; the g0 round trip through `threshold_power` is
  exact to machine precision and its error bar matches finite
  differences; CSV round trips are bit-exact.

## 0.10.0 (2026-09-13)

Physics upgrade from the 2026 literature: local-oscillator phase
noise, the practical limit the unified variance budget of integrated
squeezers identifies once loss is tamed (D. J. Dean et al.,
"Practical limits on integrated squeezers", npj Nanophotonics (2026),
doi:10.1038/s44310-026-00125-5; the mixing law itself is the standard
one of Dwyer et al., Opt. Express 21, 19047 (2013) and Oelker et al.,
Optica 3, 682 (2016)).

### Added

- `phase_noise_variance` / `phase_noise_squeezing_db`: the detected
  quadrature variance under Gaussian local-oscillator phase jitter
  (plus an optional static offset), via the exact closed-form
  Gaussian average <cos 2 theta> = exp(-2 sigma^2) of the rotation
  law V(theta) = V_sq cos^2 + V_anti sin^2. Works on scalars or
  whole spectra.
- `max_phase_noise`: the largest RMS jitter that still delivers a
  target variance -- the phase-noise counterpart of
  `required_efficiency`, closed-form inverted, refusing targets that
  are not phase-noise-limited (reachable only by fixing the loss
  budget) or that phase noise could never worsen a source into.

### Anchors (asserted in `tests/test_phase_noise.py`, not stated)

- The closed form equals direct numerical integration over the
  Gaussian jitter distribution (two independent code paths) to 1e-10
  at several jitters and offsets.
- Exact limits: zero jitter returns the source variance exactly; the
  static-offset case is the plain rotation law; infinite jitter gives
  the quadrature-blind (V_sq + V_anti)/2; vacuum is a fixed point at
  every jitter; degradation is monotone in jitter.
- The `max_phase_noise` inversion round-trips to 1e-12 and both
  refusals fire.
- Composition with the loss channel commutes exactly (both are affine
  maps sharing the vacuum fixed point), asserted rather than assumed.

## 0.9.0 (2026-09-12)

Adaptability release: the exact bridge between laboratory ring
parameters and the package's normalized units, and the fit that
extracts squeezer parameters from measured noise spectra.

### Added

- `RingSpec` and conversion helpers (`normalized_pump`,
  `normalized_detuning`, `normalized_dispersion`,
  `normalized_frequency`/`physical_frequency`, `threshold_power`,
  `intracavity_photons`). Anchors: exact round trips; the derived
  scaling structure of F; `threshold_power` cross-validated through
  the package's own flat-state cubic (rho = 1 root at the returned
  power); mandatory provenance (`reference`) on every RingSpec;
  hbar and c from scipy.constants, no hand-typed constants.
- `fit_noise_spectra` / `NoiseFit` / `noise_spectrum_db`: (mu, eta,
  kappa) with uncertainties from measured homodyne spectra in dB
  relative to shot noise, optional common dark-noise floor, model
  curves generated by the package's own input-output solver and
  cross-checked against the independent closed form in the tests.
  Identifiability handled by refusal: one quadrature alone (two
  Lorentzian shape numbers, three unknowns) is rejected unless the
  linewidth is supplied; a systematically sub-shot-noise
  antisqueezed trace is rejected as unphysical for this model.

### Changed

- The package now depends on scipy (>= 1.10) alongside numpy: the
  physical bridge takes hbar and c from `scipy.constants` rather than
  typing them, and the spectrum fit uses
  `scipy.optimize.least_squares`. (Every sibling package in the
  organization already carries this dependency.)
## v0.8.0 - 2026-09-10

Detected entanglement: the entanglement certified at the OUTPUT, not
inside the cavity.

- `output_covariance_xxpp`: full symmetrized xxpp covariance of the
  output field at analysis frequency omega (vacuum 0.5 I), composing
  the validated input-output spectra with the validated xxpp
  conversion; every single- and joint-quadrature entry equals the
  independent `output_quadrature_variance` path to 1e-13 (asserted).
- `output_entanglement` / `output_entanglement_spectrum`:
  frequency-resolved logarithmic negativity between output comb
  lines, with an optional detection-efficiency channel applied
  through the exact Gaussian lossy map before the PPT test. Anchors:
  passive thermal outputs are exactly ((2 nbar + 1)/2) I and
  separable at every frequency and coupling; symmetric twin-beam
  E_N(omega) = -ln(2 V_EPR_min(omega)) against the independent
  joint-quadrature spectra path (1e-6, phase-grid limited); E_N -> 0
  at large omega; detection loss never creates entanglement
  (monotone, asserted stepwise); above-threshold drift matrices are
  refused as everywhere else in the package.

Every physical claim added in any release is pinned by a test against
an exact result; the release notes on GitHub carry the full anchor
lists. Versions below 1.0 may move the API between minor versions;
such changes are called out here and in the release notes.

## v0.7.0 - 2026-09-05

- Soliton and soliton-crystal steady states by verified Newton
  continuation (`newton_state`, `soliton_seed`, `continuation`): the
  Jacobian is the exact discrete form of the package's own
  fluctuation matrix; anchors include the exact cubic root from a
  flat seed, confirmation by the independent split-step evolver, the
  exact translation (Goldstone) zero mode, and the exact rescaling
  identity between an N-pulse crystal and the single soliton at
  N^2-scaled dispersion.
- Marginal-vs-unstable distinction in the spectra: a soliton's
  Goldstone-marginal drift matrix is refused with an explanation
  unless `allow_marginal=True`; genuine instability stays refused.
- Supermode decomposition (`principal_quadratures`): the exact
  deepest-squeezing collective quadrature of any multimode covariance,
  pinned to the two-mode squeezed vacuum closed form.
- Thermal input noise: Bose occupations in the spectra and the
  intracavity covariance, `thermal_occupation` from SI-exact
  constants; anchors are the thermal fixed point of a passive cavity,
  the exact (2 n_bar + 1) scaling of the parametric oscillator, and
  the hand-derived hot-loss/cold-port mixture.
- CI now tests Python 3.9, 3.11, 3.12 and 3.13.

## v0.6.0

- Two-mode Gaussian entanglement of the comb (`entangle`): PPT
  symplectic eigenvalue via Simon invariants, logarithmic negativity,
  Duan-Simon EPR sum; cross-checked against explicit partial
  transposition and the two-mode squeezed vacuum (E_N = 2r exactly).

## v0.5.0

- Imperfect detection (`detection`): beamsplitter loss, dark noise,
  the lossy Gaussian channel on covariance matrices, and the inverse
  loss budget `required_efficiency`.

## v0.4.0

- Gaussian-state interop (`gaussian`): intracavity covariance
  (numpy-only Lyapunov solve), xxpp export with explicit hbar,
  Williamson symplectic spectra, and the QuTiP drift adapter that
  refuses non-quadratic Hamiltonians.

## v0.3.0

- Multimode comb molecule (`molecule_fluctuation_matrix`): every
  retained comb line coupled to a matching auxiliary-ring mode, with
  multi-line bus detection and twin-beam quadratures.

## v0.2.0

- Two-ring photonic molecule (`photonic_molecule`,
  `output_variance_ports`, `molecule_threshold`): the extraction
  mechanism in its simplest form, driven past the single-ring 3 dB
  detected-squeezing limit in the tests.

## v0.1.0

- Lugiato-Lefever solver, homogeneous steady states against the exact
  cubic, linearized fluctuation matrix with stability guard, and
  input-output quadrature spectra with extraction port and intrinsic
  loss.
