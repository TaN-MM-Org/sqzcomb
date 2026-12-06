# sqzcomb reference

The words, units and conventions used in the package, every function
by topic, the cases where it refuses to answer, and where the methods
come from. Back to the [README](../README.md).

## A short guide to the words used here

- **Microring, Kerr microcomb**: a small ring-shaped optical
  resonator. Its material has the **Kerr effect** (the refractive index
  changes slightly with light intensity), which lets a strong pump
  laser create light at new, evenly spaced frequencies (a **comb** of
  **lines**, or **modes**).
- **Linewidth (kappa)**: how fast light leaks out of the ring; the
  width of its resonance. **Escape efficiency** `eta = kappa_ex /
  kappa` is the fraction of that leakage that goes into the useful
  output port; the rest is lost inside the ring. `eta = 1/2` is
  **critical coupling**; a ring with `eta > 1/2` is **over-coupled**,
  one with `eta < 1/2` **under-coupled**.
- **Pump, detuning, threshold**: the pump is the driving laser. Its
  **detuning** is how far it sits from the ring's resonance. Above the
  **threshold** pump power the ring starts to oscillate on new comb
  lines. Most of this package describes the noise around a stable
  steady state (below threshold, or a soliton); the above-threshold
  tools are described in examples 11 and 12. In the model,
  `F` is the pump strength and `alpha` the detuning, both in
  normalized units; `mu` is the pump strength seen by the quantum
  noise (the "parametric gain"), with `mu = 1` the threshold of a
  single squeezed mode.
- **Dispersion**: how the ring's resonance spacing changes from line
  to line (`D2` in Hz, `d2` in normalized units). "Anomalous"
  dispersion is what bright solitons need.
- **Lugiato-Lefever equation (LLE)**: the standard equation for the
  field inside such a ring. `sqzcomb` solves it in its usual
  dimensionless ("normalized") form.
- **Soliton**: a single stable pulse circulating in the ring; a
  **soliton crystal** is several equally spaced pulses.
- **Quadrature**: light's noise can be split into two components,
  like the cosine and sine parts of a wave, selected by a phase `phi`.
  **Vacuum** (no light) has equal noise in every quadrature; this is
  the **shot-noise** level.
- **Squeezing / antisqueezing**: noise below / above vacuum in a
  quadrature, quoted in **dB relative to vacuum** (negative is
  squeezed). The squeezed and antisqueezed quadratures are 90 degrees
  apart.
- **Homodyne detection**: the standard way to measure one
  quadrature: the light is mixed with a strong reference beam, the
  **local oscillator (LO)**, whose phase selects the quadrature. The
  noise is recorded against **analysis frequency** (offset from the
  carrier, `omega` in normalized units, `f` in Hz).
- **Detection efficiency**: the fraction of the light that reaches
  and is counted by the detector. Any loss mixes in vacuum noise and
  washes squeezing out.
- **Covariance matrix**: a table of all the quadrature noises and
  their correlations; it fully describes the (Gaussian) states used
  here. **xxpp** is the ordering (all `x` quadratures, then all `p`).
- **Entanglement**: quantum correlations between two lines stronger
  than any classical ones. **Logarithmic negativity** `E_N` measures
  it (0 means not entangled); it comes from the **PPT test** (positive
  partial transpose), a standard mathematical check for entanglement
  of such states. The **Duan test** is a simpler check based on the
  noise of sums and differences of the two lines' quadratures; it can
  miss entanglement that the PPT test finds.
- **Symplectic eigenvalues**: numbers computed from a covariance
  matrix that say how noisy (mixed) a state is; all equal to the
  vacuum value means a pure state.
- **Photonic molecule**: two coupled rings. Here the second ring is
  passive and can act as the output channel for the first. `J` is the
  rate at which light hops between the rings and `gamma` the decay
  rate of the second ring (both in units of `kappa/2`).
- **Drift matrix**: the matrix `M` of the linear equations that the
  small quantum fluctuations obey. Almost every function here takes or
  returns one. It must be **stable** (all eigenvalues with negative
  real part) for a steady noise level to exist.
- **Gaussian state, linearization**: the usual approximation for
  bright light: small noise around a large classical field, whose
  statistics are then fully set by the covariance matrix. It fails when
  individual photons matter.
- **Master equation, Fock basis, Wigner function**: the full quantum
  description of a few modes: the state is a matrix over photon
  numbers 0, 1, 2, ... (the **Fock basis**, cut off at some maximum).
  The **Wigner function** is a picture of that state over the two
  quadratures; where it goes **negative** the state is not Gaussian
  and has no classical counterpart.
- **Technical noise**: classical noise added by the hardware, such as the
  resonance frequency wandering with temperature
  (**thermorefractive noise**), pump-laser intensity and phase noise. It
  is given as a **power spectral density (PSD)**: noise power per unit
  bandwidth.
- **Temporal mode**: with a pulsed local oscillator the detector
  measures one pulse-shaped mode of the output light, set by the LO's
  pulse shape.
- **Purity**: 1 for a pure quantum state; lower when the state also
  carries classical randomness (a squeezed state with excess noise).
- **Raman response** (new in 0.20): the part of the glass's Kerr
  effect that comes from atomic vibrations and so lags the light by
  tens of femtoseconds. `f_R` is the fraction it carries. It drags a
  soliton's spectrum to lower frequencies, the **self-frequency
  shift**, which is usually summed up by one number, the **shock
  time** `tau_R` (a few femtoseconds for silica).
- **Raman noise**: the same vibrations are thermally (and at zero
  temperature, quantum mechanically) excited, so the refractive index
  flickers. The **fluctuation-dissipation theorem** fixes the size of
  that flicker from the response itself.
- **Timing noise, timing diffusion**: the wandering of a soliton's
  arrival time. Random kicks to its frequency change its speed, so its
  position does a random walk; well below the linewidth its spectrum
  falls as `1/f^2`. The **vacuum-only model** is the usual
  "fundamental" floor, where only the vacuum noise of the losses kicks
  it.

## Units and conventions

- **Model units.** The physics runs in the normalized units of the
  LLE: rates in units of `kappa/2` (so a single ring's field decays at
  rate 1 and a single parametric mode reaches threshold at `mu = 1`),
  time in units of `2/kappa`, analysis frequency `omega` in units of
  `kappa/2`. The dispersion sign follows the LLE module: `d2 < 0` is
  anomalous.
- **Lab units.** `RingSpec` and its helpers take ordinary Hz (the
  linewidth `kappa_hz` is the full width at half maximum, `g0_hz` is
  `g0/2pi`), watts and meters, and convert once. `hbar` and `c` come
  from `scipy.constants`.
- **Noise level.** A quadrature variance of **0.5 is vacuum**
  (`squeezing_db(v) = 10 log10(v / 0.5)`). With a real pump parameter
  `mu > 0`, the quadrature at `phi = pi/2` is squeezed and `phi = 0`
  antisqueezed.
- **Covariance matrices** are in xxpp order with vacuum `(hbar/2) I`.
  `covariance_xxpp` and the entanglement functions use `hbar = 2` by
  default (vacuum = identity); `output_covariance_xxpp` returns
  `hbar = 1` (vacuum = 0.5 I, the same scale as the variances above).
- **Measured traces** (`fit_noise_spectra`, `infer_source`, the CSV
  files) are in dB relative to shot noise, the way a spectrum analyzer
  trace is calibrated. `shot_noise_normalize` makes them from the raw
  traces in dBm.
- **Dark noise and the reference level.** By default
  `detected_variance` adds the dark (electronic) noise to the signal
  and quotes it against the pure vacuum level. A laboratory ratio to a
  shot-noise trace taken through the same receiver carries the dark
  noise in the reference too; `dark_in_reference=True` gives that
  number (example 19).
- **Decay rates in a drift matrix.** The single-ring functions
  (`output_quadrature_variance` and the ones built on it) take every
  mode to decay at rate 1, in units of `kappa/2`; the port functions
  (`output_variance_ports`) and `intracavity_covariance` take the rate
  of each mode as `gammas`. The damping in the drift matrix must be
  that same rate, or even a passive mode would not return vacuum.
  Since 0.18 a mismatch is refused. The model builders
  (`photonic_molecule` and the others) return matching `gammas`.
- **Raman conventions** (new in 0.20). The response spectrum is
  `H(Omega) = integral of h(t) exp(+i Omega t) dt` with `H(0) = 1`, so
  `Im H > 0` for `Omega > 0`. Mode number `k > 0` is a line above the
  pump in optical frequency, at `Omega = 2 pi k` times the line
  spacing; the self-frequency shift comes out negative (to the red),
  which the tests check. The Raman noise `Phi` is in units of the vacuum
  noise of the losses. Shock times include `f_R`, as the measured values
  do. Soliton widths are sech widths (0.567 of the full width at half
  maximum).
- **Timing spectra** are one-sided, in s^2/Hz; phase noise is
  single-sideband, `L(f) = (2 pi f_c)^2 S_t(f) / 2`.

## What is in the package

**Classical field**

- `lle_evolve(psi0, F, alpha, dispersion, t_end, dt, d1, t0)`: time-steps
  the LLE (split-step method; the Kerr half-steps and the linear step
  are each solved exactly). The pump `F` can be a number, a profile
  around the ring, or a function of time (see "Pulsed pumping" below).
- `homogeneous_steady_states(F, alpha)`: the flat-state intensities,
  roots of `rho (1 + (alpha - rho)^2) = F^2`.
- `newton_state`, `soliton_seed`, `continuation`: solitons and
  soliton crystals by Newton's method, a pulse-shaped (sech) starting guess, and a
  sweep over detuning; unconverged states are never returned.

**Quantum noise and output spectra**

- `fluctuation_matrix(psi_s, alpha, dispersion, modes, d1)`: the
  drift matrix around a steady state.
- `single_mode_parametric(mu, delta)`: the drift matrix of one
  below-threshold parametric mode (the textbook squeezer).
- `output_quadrature_variance`: the noise of one output quadrature
  (or the joint quadrature of two lines) at frequency `omega`, with
  optional thermal baths; `squeezing_db` converts to dB.
- `optimal_quadrature`, `quadrature_extremes`: the most squeezed and
  most antisqueezed quadrature and their angles, exactly, at one
  frequency or over a spectrum (example 18).
- `optimal_band_quadrature` (new in 0.15): the one fixed angle that
  gives the lowest (optionally weighted) average noise over a band of
  frequencies, and what it costs at each frequency (example 20). Since
  0.18 it also finds the angle with the best worst case, `goal="worst"`
  (the least squeezed frequency as squeezed as possible) or
  `goal="penalty"` (no frequency far short of its own best angle),
  exactly (example 27).
- `optimal_band_angle` (new in 0.19): the same three goals for any
  variance given as a function of the angle, such as the port of a
  photonic molecule (example 28).
- `output_covariance_xxpp`: the full output covariance matrix;
  `output_entanglement`, `output_entanglement_spectrum`: `E_N`
  between two output lines, optionally after detection loss.

**Photonic molecules**

- `photonic_molecule(mu, J, delta_a, delta_b, gamma)`: two coupled
  rings; `molecule_threshold(J, gamma)`: its exact threshold on
  resonance; `output_variance_ports`: the detected noise when rings
  have different decay rates and the output port sits on one (or
  several) of them, with optional thermal baths and `allow_marginal`
  as for a single ring.
- `molecule_fluctuation_matrix`: the multimode version, with every
  retained comb line coupled to a matching line of an auxiliary ring.
- `vernier_molecule_fluctuation_matrix`, `ring_line_frequencies`:
  the same when the two rings' line spacings differ: each auxiliary
  line is paired with its nearest main line.

**Above threshold and non-Gaussian states**

- `kerr_parametric_states`, `kerr_parametric_drift`: the bright
  steady states of a Kerr parametric oscillator and the drift matrix
  around each.
- `kerr_parametric_master`, `fock_operators`, `liouvillian`,
  `steady_state`, `master_evolve`, `master_moments`,
  `master_output_spectrum`: the exact master equation of one or two
  modes in a photon-number basis: steady state, time evolution,
  moments, and the output noise spectrum.
- `fock_state`, `coherent_state`, `wigner`, `wigner_negativity`:
  states to start from, the Wigner function, and its negative volume.
- `truncated_wigner` (returns `WignerSamples`), `tw_mode_moments`
  (new in 0.22): the quantum noise of every line of the comb without
  linearizing, by sampling the Wigner function with the stochastic LLE
  (truncated Wigner method), and the photon numbers and pair
  correlations of chosen lines with their statistical errors
  (example 39).

**Technical noise**

- `classical_noise_variance`, `classical_noise_variance_ports`: the
  variance a classical noise adds at the output (one port, or the
  molecule's ports).
- `resonance_noise_drive`, `pump_noise_drive`, `gain_noise_drive`:
  how a wandering resonance, pump amplitude or phase noise (on one
  line, or on every line a pulsed pump feeds), or noise on the
  parametric gain enters; `lle_mode_amplitudes`: the comb's
  mean field in photon units; `normalized_psd`: laboratory PSD to
  model units.

**Pulsed pumping**

- `covariance_evolution`, `temporal_mode_variance`,
  `parametric_pulse_drift`: the quantum noise followed in time for a
  pump that changes in time, and the noise of a pulse-shaped output
  mode.
- A pulse train repeating once per round trip enters the LLE as a pump
  profile `F(theta)`; `d1` is the drift when the pulse repetition rate
  `f_rep` differs from the ring's free spectral range `f_FSR`,
  `d1 = 4 pi (f_rep - f_FSR) / kappa`. `newton_state` and
  `fluctuation_matrix` accept both, so solitons driven by pulses and
  their noise spectra work as for a steady pump.

**Gaussian states and entanglement**

- `intracavity_covariance`, `covariance_xxpp`,
  `symplectic_eigenvalues`, `principal_quadratures`: the state
  inside the ring, its covariance matrix, how mixed it is, and its
  most-squeezed collective quadratures.
- `drift_from_qutip`: a drift matrix from a quadratic QuTiP
  Hamiltonian.
- `two_mode_reduction`, `ppt_symplectic_eigenvalue`,
  `logarithmic_negativity`, `duan_epr_sum`, `entanglement_report`:
  two-mode entanglement measures.
- `thermal_occupation(frequency_hz, temperature_k)`: the
  thermal (Bose-Einstein) photon number, from the exact SI values of `h` and
  `k_B`.

**Imperfect detection**

- `detected_variance`, `detected_squeezing_db`,
  `dark_from_clearance_db`, `lossy_channel_xxpp`: loss and
  electronic noise, on single variances or on covariance matrices
  (`trace_gap=True` for a clearance read as the gap between the
  shot-noise and dark traces);
  `dark_in_reference=True` and `dark_equivalent_efficiency` for a
  result quoted against a shot-noise trace that carries the dark noise.
- `required_efficiency`, `required_efficiency_db`: the efficiency a
  target needs, optionally with dark noise and phase jitter too.
- `phase_noise_variance`, `phase_noise_squeezing_db`,
  `max_phase_noise`: LO phase jitter, and the jitter a target
  allows (optionally after loss and dark noise).

**Lab units, fitting and planning**

- `RingSpec`, `normalized_pump`, `threshold_power`,
  `normalized_detuning`, `normalized_dispersion`,
  `normalized_frequency`, `physical_frequency`, `intracavity_photons`:
  conversions between lab and model units.
- `fit_noise_spectra`, `NoiseFit`, `noise_spectrum_db`: fit
  `(mu, eta, kappa)` and optionally a dark-noise floor to measured
  spectra, and the model curve itself. With `calib_sigma_db` (new in
  0.15) the fit also carries the uncertainty of the shot-noise
  reference, an error shared by every point (example 21).
- `fit_spectra_model`, `ModelFit`, `parametric_spectra_model`,
  `molecule_spectra_model`, `jitter_average`: fit any spectrum model
  (ready-made: the single-mode model with optional detuning, LO jitter
  and dark floor; the two-ring molecule, optionally detuned), with
  checks that the data determine the parameters.
- `infer_source`: the source behind a measured squeezed /
  antisqueezed pair, optionally with a known purity and phase jitter,
  and (new in 0.15, `calib_sigma_db`) a shot-noise calibration error
  that moves both levels together.
- `kerr_shift_from_n2`: `g0` from `n2`, the refractive index and the
  mode volume that you supply.
- `plan_noise_measurement`, `design_noise_frequencies`,
  `ring_from_threshold`, `save_spectra_csv`, `load_spectra_csv`:
  measurement planning (with `calib_sigma_db` since 0.15), `g0`
  calibration, and a checked CSV format for spectra.
- `shot_noise_normalize`: raw analyzer traces in dBm (repeated
  sweeps allowed) to dB relative to shot noise, with optional dark
  subtraction and standard errors; traces averaged in dB need no
  correction (example 30).
- `fit_resonance_transmission`, `through_transmission` (new in 0.16):
  the loaded linewidth and the escape efficiency (both the over- and
  the under-coupled answer) from a transmission scan across one
  resonance, with error bars and a model check (example 22).
- `gain_for_squeezing` (new in 0.16): the smallest parametric gain
  that gives a target detected squeezing after loss, jitter and dark
  noise, and the best gain when jitter limits it (example 23); since
  0.19 also for a detuned mode (`delta`, example 29).
- `fit_squeezing_pairs` (new in 0.17): the total efficiency and the
  phase jitter from squeezed / antisqueezed pairs measured at several
  pump levels, with error bars and a chi-square check (example 24).
- `fit_split_resonance`, `split_transmission` (new in 0.17): the
  linewidth, escape efficiency and splitting of a resonance split into
  a doublet by backscattering, fitted for both coupling regimes
  (example 25).
- `fit_complex_transmission`, `through_amplitude` (new in 0.18): the
  linewidth, the escape efficiency and whether the ring is over- or
  under-coupled, from a scan of the transmission with its phase, with
  error bars and a model check (example 26).

**Raman response and noise of glass (new in 0.20; more in 0.21)**

- `silica_response(model, fraction)`: the three standard Raman models
  of silica: Hollenbeck-Cantrell ("hc", 13 vibrational modes),
  Lin-Agrawal ("la") and Blow-Wood ("bw"), with `f_R` from the fiber
  gain calibration (0.219, 0.244, 0.202) unless you give it.
- `RamanResponse`: any response. `damped_oscillator` builds a single
  Raman line from its center and width (for a crystal whose line you
  know), `from_function` takes any spectrum; each needs a `reference`.
- `raman_noise_spectrum(response, omega, T)`: the noise `Phi`, from
  the fluctuation-dissipation theorem; `raman_gain` and
  `raman_fraction_from_gain` connect `f_R` to a measured Raman gain.
- `shock_time(response, width)`, `noise_factor(response, width, T)`:
  the drag and the noise of a sech soliton of that width (Eqs. (S5) and
  (3) of the paper); `noise_factor_from_shock_time` and
  `timing_noise_ratio_estimate` give the simple law (Eq. (4)) from a
  measured shock time (example 31).
- `scaled_to_shock_time`: rescale a response to a measured shock
  time; `MEASURED_SHOCK_TIMES` lists the values measured in silica and
  silicon nitride resonators, with their sources.
- `noise_share_below(response, width, T, frequency_hz)` (new in 0.21):
  the share of the noise that comes from vibrations below a frequency,
  so you can see which part of a glass model must be right.
- `law_correction(response, width, T)` (new in 0.21): the factor by
  which the exact noise exceeds the simple law (`q-bar` of Eq. (S6));
  within 1 % at room temperature, up to 15 % at 77 K.
- `lin_agrawal_parts()` (new in 0.21): the Lin-Agrawal model split
  into its oscillator part and its Boson-peak part, whose drag and
  noise add up to the whole (example 36).

**The LLE with the Raman response (new in 0.20)**

- `raman_steady_state(psi0, F, alpha, dispersion, spacing_hz,
  response)`: a soliton under the Raman drag and the speed at which
  it drifts, by Newton's method; `raman_lle_evolve` steps the same
  equation in time. Both take optional `shifts` of single resonances
  (an avoided mode crossing).
- `raman_fluctuation_matrix`: the drift matrix with the delayed
  response (equal to `fluctuation_matrix` for `f_R = 0`);
  `raman_noise_covariance`: the Raman noise of the retained lines;
  `raman_output_variance`: an output quadrature with both the vacuum
  and the Raman noise (example 33). `spectral_center` gives the
  self-frequency shift of a state, `raman_kernel` the response on the
  grid.

**Soliton timing noise (new in 0.20; more in 0.21)**

- `SolitonComb`: a soliton microcomb in laboratory units, with line
  spacing, linewidth, detuning, and either `d2_hz` or the soliton width;
  `g0_hz` for absolute spectra; the pump as a multiple of the least
  pump that holds a soliton, or as a power with the escape efficiency.
- `soliton_timing_noise(comb, offsets_hz, temperature, response)`:
  the vacuum and Raman parts of the timing noise from the exact linear
  theory, with the full Raman drag, as spectra and as low-offset ratios,
  plus the self-frequency shift, the change of the repetition rate, a
  grid check and the soliton's stability (example 32). A list of
  temperatures solves the soliton once. `mode_shifts` adds an avoided
  mode crossing; `drag=False` keeps only the noise.
- `shock_time_from_shift`: the shock time that a measured
  self-frequency shift implies (example 34).
- `raman_shift_estimate`, `shock_time_from_shift_estimate` (new in
  0.21): the same link in closed form, `Omega = 8 tau_R D2 / (15 kappa
  D1^2 tau_s^4)`, for a quick number; within 5 % of the full model for
  the silica devices of the paper (example 37).
- `soliton_window(intrinsic_linewidth_hz, detuning_hz, g0_hz,
  wavelength_m, pump_power_w)` (new in 0.21): the least pump power and
  the loaded linewidths that can hold a soliton, with the power read in
  the fiber or as absorbed, and whether a stated linewidth can work
  (example 35). `kerr_shift_from_gamma` gives `g0` from the waveguide's
  `gamma`.
- `detuning_scan(comb, detunings_hz, shock_time_s)` and
  `scan_rejection_chance(ratios, relative_error)` (new in 0.21): the
  full model at several detunings of one device, and the chance that
  such a scan, with a given error per reading, rejects the wrong model
  (exact, with an optional simulation as a check; example 38).
- `soliton_pump_range`, `phase_noise_dbc`, and
  `bao_vacuum_timing_psd` (Eq. (1) of Bao et al., Nat. Phys. 17, 462
  (2021), for comparison).

Each function's docstring (`help(sqzcomb.output_quadrature_variance)`,
for example) gives its inputs, units and conventions.

## When it refuses, and why

`sqzcomb` raises an error instead of guessing when:

- a drift matrix is unstable (above threshold), where a linearized
  noise level does not exist: in the spectra, the port spectra, the
  output covariance and the intracavity covariance;
- a drift matrix is only marginally stable (an eigenvalue with zero
  real part, as around a soliton), unless `allow_marginal=True` says
  that direction is understood;
- a thermal occupation or dark noise is negative, a decay rate
  (`gamma`, `gamma_b`) is not positive, a detection efficiency is
  outside (0, 1], a port's escape fraction `eta` is outside [0, 1]
  (in every spectra function; before 0.14 the single-ring spectra
  returned NaN, and `output_entanglement` 0), a variance or a dark
  clearance is negative, or `thermal_occupation` gets a non-positive
  frequency or a negative temperature;
- a mode index is not an integer in `[0, n_modes)` (a negative index
  used to read the wrong quadrature), `n_modes` does not match the
  drift matrix, or a joint quadrature names the same mode twice;
- a detector is placed on a line that never enters its bus
  (`output_variance_ports`);
- a matrix is not a valid covariance matrix (odd size, not symmetric,
  not positive semidefinite, not real, invalid for the entanglement
  formulas);
- a QuTiP Hamiltonian is not quadratic, or a mode has fewer than 3
  Fock (photon-number) levels;
- Newton's method does not reach its tolerance (also inside
  `continuation`, naming the failing detuning), or a soliton seed is
  asked for with normal dispersion (`d2 >= 0`);
- a `RingSpec` has no `reference`, a non-positive linewidth, `g0` or
  wavelength, or an escape efficiency outside (0, 1]; a pump power or
  intensity is negative;
- a loss or jitter budget is asked for a target the source cannot
  reach, or one that loss or jitter could never produce;
- `fit_noise_spectra` gets only one trace and no known `kappa_hz`,
  an antisqueezed trace whose mean is more than 0.25 dB below shot
  noise, fewer than 5 frequencies, or non-positive `sigma_db`; it also
  stops if the fit fails or the data do not determine the parameters;
- `infer_source` gets a non-finite value, a non-positive `sigma_db`,
  an antisqueezed level at or below shot noise, a
  squeezed level at or above it, a squeezed-times-antisqueezed product
  below the vacuum value (impossible after loss), or a pair implying an
  efficiency outside (0, 1];
- `plan_noise_measurement` and `design_noise_frequencies` get `mu`
  outside (0, 1), `eta` outside (0, 1], a non-positive `kappa_hz`,
  frequency or `sigma_db`, unknown quadratures, a bad `n_pick`, or
  (design only) candidate frequencies that cannot determine the
  parameters at all;
- a spectra CSV file is empty, has the wrong header, no data rows,
  rows of the wrong length, a non-numeric value or a non-positive
  frequency, or the columns to be saved differ in length;
- `steady_state` or `master_evolve` (given `dims`) find more than
  `trunc_tol` (default `1e-6`) of the population in the top levels of
  the photon-number basis; `master_output_spectrum` is given a thermal
  bath; `kerr_parametric_states` is given `chi = 0` (nothing would stop
  the growth);
- `infer_source` is given a purity outside (0, 1], a negative jitter, a
  jitter too large for the measured pair, a purity that no efficiency
  can match, or a purity that allows two answers without `branch`;
- `fit_spectra_model` finds that the data do not determine the
  parameters (it names the combination), or that clearly different
  parameter sets fit equally well;
- `vernier_molecule_fluctuation_matrix` finds an auxiliary line too
  close to midway between two main lines for the pairing to hold;
- `newton_state` does not converge, for example because a pulse drift
  `d1` is too large for the soliton to lock, so that no steady state
  exists (a refusal can also just mean the starting guess was too far
  off: let `lle_evolve` settle the state first);
- a pump profile has the wrong length or is not finite; a PSD is
  negative; a mode function vanishes on the time window;
- `quadrature_extremes` is given a function of the angle that is not
  of the form `c0 + c1 cos 2phi + c2 sin 2phi` (for example one that
  returns dB);
- `required_efficiency` is given jitter without the antisqueezed
  level, or a target that even efficiency 1 cannot reach with the
  stated dark noise and jitter; `max_phase_noise` a target that the
  loss and dark noise alone already miss;
- `shot_noise_normalize` gets traces of different lengths, a
  non-finite value, or a dark trace that is not below the others;
  `load_spectra_csv` a non-finite value or a non-positive `sigma_db`;
- (new in 0.15) the modes read by `output_variance_ports` or
  `classical_noise_variance_ports` name the same mode twice (a repeated
  port alone is fine); `noise_spectrum_db` gets a quadrature name other
  than `"squeezed"` or `"anti"` (`"antisqueezed"` also works);
  `lossy_channel_xxpp` or `output_entanglement` gets a NaN efficiency,
  and the entanglement functions a covariance matrix with NaN or
  infinite entries; `soliton_seed` gets a detuning that is not
  positive or fewer than one pulse;
- (new in 0.15) `calib_sigma_db` is not finite and positive, or is
  given to `fit_noise_spectra` without `sigma_db`;
  `optimal_band_quadrature` gets an empty or non-finite frequency
  list, or weights that are negative, not finite, all zero or of the
  wrong length.
- (new in 0.16) the entanglement functions get a covariance matrix
  whose determinant rounds to zero or below: it is not a valid
  covariance, or it is so badly conditioned that double precision
  cannot resolve its smaller symplectic eigenvalue (0.15.1 reported
  `E_N = inf` there); `symplectic_eigenvalues` gets a matrix that is
  not square with an even size, or holds NaN or infinity;
- (new in 0.16) `fit_resonance_transmission` gets fewer than 8 points,
  a scan that does not reach one linewidth beyond the resonance on both
  sides, fewer than 5 points inside the linewidth, no dip significantly
  deeper than zero, or (with `sigma`) data that one Lorentzian does
  not describe (chi-square p-value below `min_p_value`, default
  1e-6); `gain_for_squeezing` gets a target that is not negative or
  that no gain below threshold reaches (the message gives the best
  reachable value);
- (new in 0.17) `fit_squeezing_pairs` gets fewer than 2 pairs (1 with
  `fit_jitter=False`), inputs of different lengths or not finite, a
  squeezed level at or above shot noise or an antisqueezed one at or
  below it, a non-positive error, or pairs that do not separate the
  efficiency from the jitter (for example all at about the same pump
  level); `fit_split_resonance` gets no `sigma`, fewer than 12 points,
  a splitting that is not resolved (use `fit_resonance_transmission`
  then), a scan that does not reach one linewidth beyond both dips, or
  data the doublet does not describe; `through_transmission` and
  `split_transmission` get a center frequency or baseline that is not
  finite;
- (new in 0.18) a drift matrix does not damp each mode at the decay
  rate the function uses (1 for the single-ring functions, `gammas`
  for `output_variance_ports`, `intracavity_covariance`,
  `covariance_evolution` and `temporal_mode_variance`), or `gammas` are
  negative or not finite; `intracavity_covariance` gets a largest
  growth rate within 1e-6 of zero (as around a soliton, whose
  covariance is infinite along its free translation) without
  `allow_marginal=True`, or one of zero or more with it;
  `fluctuation_matrix` (and the molecule builders) gets a mode listed
  twice, a mode number that is not an integer, or no modes;
  `lle_evolve` gets a step `dt` that is not positive or a `t_end` that
  is negative or not finite; `max_phase_noise` gets a target that is
  not finite; `fit_complex_transmission` gets a transmission that is
  not complex, a resonance it cannot resolve, or the refusals of
  `fit_resonance_transmission`; `optimal_band_quadrature` gets a
  `goal` other than "mean", "worst" or "penalty".
- (new in 0.19) a NaN or infinite analysis frequency, angle or thermal
  occupation in the spectra (`output_quadrature_variance`,
  `output_covariance_xxpp`, `optimal_quadrature` and the functions built
  on them, `output_variance_ports`), which gave NaN; `noise_spectrum_db`
  gets a linewidth that is not positive (a negative one gave the curve
  of the positive one), a gain outside [0, 1) (a negative one swapped
  the two quadratures), a negative or non-finite dark floor, or a
  non-finite frequency; the ready-made spectrum models get a linewidth
  that is not positive; `phase_noise_variance` gets a negative or
  non-finite variance or a non-finite offset (a negative variance gave
  a negative result), and `detected_variance` a NaN variance;
  `thermal_occupation` a NaN frequency or temperature,
  `threshold_power` a NaN detuning, `intracavity_photons` a NaN
  intensity; `optimal_band_angle` a function that does not return a
  1-D array of finite variances of one length, or is not of the form
  `c0 + c1 cos 2phi + c2 sin 2phi`; `gain_for_squeezing` a non-finite
  `delta`, or a `mu_max` at or above the threshold `sqrt(1 + delta^2)`.
- (new in 0.20) a Raman response without unit area, with the opposite
  sign convention (negative `Im H` above zero frequency), with `f_R`
  outside [0, 1) or without a `reference`; a shock time that would need
  `f_R >= 1`; a negative temperature or soliton width. A `SolitonComb`
  with a detuning below `sqrt(3)/2` linewidths (no soliton exists
  there), with neither or both of `d2_hz` and the width, with a pump at
  or below the least pump that holds a soliton, with a pump power but
  no `g0_hz` or wavelength, or without a `reference`. A grid with fewer
  than three points per soliton width; a soliton that turns out
  unstable (its noise would not be a small fluctuation); a Newton
  solution that does not converge (nothing unconverged is returned).
  `soliton_timing_noise` warns when halving the grid changes the
  results by more than 1e-3.

## Where it comes from

The methods were developed for the associated paper:

> T. M. Mahim, M. M. Rahman and A. S. M. Mohsin, "Overcoming the 3 dB
> squeezing extraction limit in silicon carbide microcombs with a
> photonic molecule," Optics Express 34(18), 34822-34834 (2026),
> https://doi.org/10.1364/OE.612248 (open access); code for the paper:
> https://github.com/Tanvir-Mahmud-Mahim/sic-molecule-squeezer

This package is the general-purpose engine; the paper repository
reproduces the specific published study.

The Raman noise and timing tools of 0.20 follow

> T. M. Mahim, M. M. Rahman and A. S. M. Mohsin, "The Raman
> self-frequency shift predicts thermal timing noise in soliton
> microcombs" (manuscript, 2026), with its Supplement 1,

whose numbers the tests reproduce. They rest on the Raman noise of P.
D. Drummond and J. F. Corney, J. Opt. Soc. Am. B 18, 139 and 153
(2001); the silica models of D. Hollenbeck and C. D. Cantrell, J. Opt.
Soc. Am. B 19, 2886 (2002) (mode table as printed in the py-fmas
reference manual of O. Melchert and A. Demircan), Q. Lin and G. P.
Agrawal, Opt. Lett. 31, 3086 (2006), and K. J. Blow and D. Wood, IEEE J.
Quantum Electron. 25, 2665 (1989); the soliton existence range of T.
Herr et al., Nat. Photonics 8, 145 (2014); and the measured shock times
listed in `MEASURED_SHOCK_TIMES`. Other literature the methods rely on
is cited in the docstrings and in [CHANGELOG.md](../CHANGELOG.md).
