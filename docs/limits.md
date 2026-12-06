# What sqzcomb leaves out

The limits of the models, in detail, release by release. Back to the
[README](../README.md).

## Limits

What 0.20.0 adds to the picture (Raman noise and soliton timing):

- **Which glass.** Only silica's Raman response ships (three published
  models, each with its source), with the fiber calibration of its
  strength and the shock times measured in silica and silicon nitride
  resonators. For silicon nitride the Raman effect comes mainly from
  the silica cladding, which is why the silica shape scaled to a
  measured shock time is used there. Other materials need a response
  you supply (`RamanResponse.damped_oscillator` for a known line, or
  `from_function`).
- **Low frequencies.** The models are fitted to the Raman gain spectrum
  at terahertz frequencies. The timing noise comes mostly from 1 to
  3 THz, where they are anchored. Below about 0.5 THz they are
  extrapolations: the extra low-frequency scattering that Stolen and
  Bosch found in silica at low temperature is not in them, and neither
  are Brillouin scattering or guided acoustic waves. This matters most
  for the Raman noise of closely spaced lines in a squeezing spectrum
  (example 33), and for the pump line itself, which sees only the
  zero-frequency limit.
- **What the timing model leaves out.** One soliton, with dispersion up
  to `D2` in `SolitonComb` (the lower-level functions take higher
  orders). Dispersive waves enter only as shifts of single resonances
  (`mode_shifts`); with the default window one grid line stands for a
  few comb lines, so a shift there is a crossing of moderate width
  (`window="ring"` shifts exactly one comb line, at a much larger
  cost). The coupling between counter-propagating solitons, the
  thermal noise of the resonator, the pump laser's noise and the
  measurement chain are not modeled (the last three can be added as
  technical noise, example 13, for squeezing).
- **The pump.** By default the pump is 1.38 times the least pump that
  holds a soliton at the given detuning, the choice of the paper. The
  ratios depend on it only weakly (at a detuning of 30.5 linewidths
  the Blow-Wood ratio goes from 6.00 to 6.32 when the pump goes from
  1.38 to 8 times the least), but give `pump_power_w` when you know it.
- **The side of a crossing.** This package puts lines above the pump
  (higher optical frequency) at positive offsets, a sign fixed by the
  red self-frequency shift, so a crossing "1 THz below the pump" is
  `mode_shifts=[(-1e12, shift_hz)]`. The revised paper states the same
  reading (below the pump means lower optical frequency; its own code
  counts those lines with positive mode numbers), and the tests
  reproduce all its crossing cases with this sign. Up to 0.20 this page
  said the paper's sign seemed to differ: the earlier version of the
  paper gave signed offsets ("+1 THz") without saying which side was
  positive.
- **Closed-form shift.** `raman_shift_estimate` is the first-order
  (shock-term) formula. It leaves out the shift's own effect on the
  soliton, recoil from dispersive waves and mode crossings, so a
  measured shift read with it can give a shock time that is too low;
  for a final number use `shock_time_from_shift`.
- **Soliton window.** `soliton_window` uses the standard existence
  range of the plain model (sqrt(3) < zeta_0 < pi^2 f^2 / 8). Thermal
  effects, mode crossings and the Raman shift move the real edges.
- **Scan planning.** `scan_rejection_chance` assumes independent
  Gaussian errors in the logarithm of each reading, the same model
  shape at every detuning, and a fixed pump-to-threshold ratio; a
  changed pump level moved the total by about 5 % in the paper's test.
- **Shift to shock time.** `shock_time_from_shift` keeps the shape of
  the response you give and fits its strength. It takes the shift as
  the power-weighted center of the soliton's lines (the pump line
  removed); a shift read another way (the peak of a sech fit, say) can
  differ by a little.
- **Cost.** The timing calculation uses dense matrices: about 7 s for
  one device on the default 1024 points (twice that with the grid
  check), and memory that grows with the square of the points. The
  whole ring of a long resonator needs many points; the default window
  avoids that, and the tests show it gives the same answer.
- **The Monte-Carlo check** of the nonlinear equation lives in the
  tests, not in the package.

What 0.19.0 adds to the picture:

- **Worst case over a band, any model.** The 0.18 limit "for the
  molecule's ports only the band average is offered" is closed:
  `optimal_band_angle` takes any variance as a function of the angle
  (example 28). It calls that function once per frequency and a few
  times more. The worst-case search is much faster (example 27), but
  in the worst case its cost still grows with the cube of the number
  of frequencies: when many curves share the top of the band, few
  candidate angles can be ruled out early.
- **Analyzer averaging in dB.** The 0.14 limit "it does not correct
  for an analyzer that averaged in dB" is closed by showing that no
  correction is needed for the ratios `shot_noise_normalize` returns
  (example 30). That holds for traces of Gaussian noise taken with the
  same settings; a trace holding a laser tone or a pickup line is not
  covered, and absolute levels in dBm from such an analyzer still read
  low.
- **Gain planning with a detuning.** The 0.16 limit "uses the
  single-mode model without detuning" is closed (example 29). The
  local oscillator is assumed to sit at the best angle for the chosen
  frequency and gain; with a fixed angle across a band, use
  `optimal_band_quadrature` instead. The gain is still not converted
  into a pump power, because that depends on the device (for a Kerr
  comb, on the detuning and the comb state), and the model is still
  one mode.

What 0.18.0 added:

- **Coupling regime.** The 0.16 limit "the scan cannot decide between
  over- and under-coupling" still holds for a power scan, and is closed
  for a scan that records the phase too (example 26). The fit assumes
  one resonance on a bus with a flat level, a constant phase and a
  linear phase from a delay. A second light path that interferes with
  the resonance (it tilts and moves the circle), a doublet, or a dip
  bent by heating is not modeled; with `sigma` the chi-square test
  refuses such data, without it look at the residuals. The noise is
  taken to be equal and independent on the real and the imaginary
  part.
- **Worst case over a band.** The 0.15 limit "other goals, such as the
  best worst case in dB, are not offered" is closed for the single
  ring (example 27). For the molecule's ports only the band average is
  offered (through `quadrature_extremes`). The worst case counts every
  frequency of the list equally, whatever its weight, and its cost
  grows with the cube of the number of frequencies.
- **Decay rates.** A drift matrix must damp each mode at the rate the
  function uses (1, or `gammas`); models with any other damping (for
  example a loss that the bath couplings do not carry) are refused, not
  computed. The classical-noise functions do not check it: the
  variance they add is a linear response, computed the same way for
  any drift matrix, so keeping that matrix consistent is up to you.

What 0.17.0 added:

- **Loss and jitter from pairs.** `fit_squeezing_pairs` assumes a pure
  source behind one efficiency and one Gaussian jitter that are the
  same for every pair, and a dark noise you state. That is exact for
  the package's single-mode squeezer without detuning, at any analysis
  frequency; a detuned squeezer, an impure source (excess noise that
  grows with the pump) or a jitter that changes with the pump level
  would be read as loss or jitter. The chi-square tells you when the
  model does not fit. Two pairs are the minimum; pairs that span a
  wide range of antisqueezing separate the two effects best.
- **Split resonances.** `fit_split_resonance` assumes two
  standing-wave modes of equal linewidth coupled without loss, and
  transmission only (no reflection data). A splitting much smaller
  than the linewidth is not resolved and is refused. The squeezing
  models of the package describe a single, unsplit mode; with a large
  splitting the pumped mode itself is changed, which the package does
  not model.

What 0.16.0 added:

- **Precision near threshold.** The output variances now keep their
  accuracy close to threshold, but a covariance matrix cannot: its
  entries carry a rounding error of about 1e-16 times the antisqueezed
  variance, so the squeezed direction is lost once the ratio of the
  two passes about 1e14. `output_covariance_xxpp`, `output_entanglement`
  and the other matrix functions are affected there (for example the
  twin beam at full escape and `mu = 0.9999`, where the ratio is near
  1e17). The negativity refuses a matrix whose determinant has
  rounded to zero; short of that, expect an error of roughly 1e-16
  times that ratio, relative in the smallest variance and absolute in
  `E_N` (at `mu = 0.999` and full escape, a ratio of 1.6e13: `E_N` is
  15.20156 against the exact 15.20080).
- **Transmission scans.** The fit assumes one Lorentzian dip on a
  flat or linearly tilted background. A doublet, a dip bent by heating
  or Kerr shifts, or a Fano shape is not modeled; with measurement
  errors given, such data are refused by the chi-square test, but
  without them the fit cannot tell, so look at the residuals. The
  scan cannot decide between over- and under-coupling.
- **Gain planning.** `gain_for_squeezing` uses the single-mode model
  without detuning, with the same efficiency for the whole chain. It
  does not convert the gain into a pump power, because that depends
  on the device (for a Kerr comb, on the detuning and the comb state).

What 0.15.0 added:

- **One angle for a band.** The 0.14 limit "the package does not yet
  choose the best single angle for a band" is closed for the single
  ring (example 20), and for the molecule's ports through
  `quadrature_extremes` (see the docstring of
  `optimal_band_quadrature`). The angle minimizes the average
  variance over the band. Other goals, such as the best worst case in
  dB, are not offered.
- **Calibration error.** Only an error of the shot-noise reference is
  modeled, as one offset in dB shared by every point of both traces
  (both traces divided by the same reference). An error that differs
  between the traces, or that changes with frequency, is not. Its
  size, `calib_sigma_db`, has to come from your own calibration
  record; the package cannot know it.

What 0.14.0 added:

- **Quadrature angle.** The best and worst angle are now found exactly
  (example 18), so results no longer carry the error of an angle scan.
  In an experiment the local oscillator usually sits at one angle for
  all frequencies; with a detuning that angle cannot be the best one
  everywhere, and 0.14 did not choose the best single angle for a
  band (0.15 does; see above).
- **Dark noise.** Two conventions are available (example 19); the
  default is still the one of earlier versions. Which one matches a
  published number depends on how that number was normalized, which
  the package cannot know.
- **Raw traces.** `shot_noise_normalize` assumes the traces were
  averaged in linear power, taken with the same analyzer settings, and
  independent from sweep to sweep; its error bar is first order in the
  scatter and needs at least two sweeps of every trace.

What 0.13.0 changed about the limits of earlier versions, and what is
left:

- **Above threshold and non-Gaussian states.** The Kerr parametric
  oscillator's bright states and the exact master equation (examples
  11 and 12) cover these for one or two modes. The exact model's cost
  grows as `cutoff^(2n)` for `n` modes. For a whole comb,
  `truncated_wigner` (since 0.22, example 39) samples the quantum noise
  without linearizing, but it is an approximation that drops the
  third-order terms of the Wigner equation: it is good when the lines
  that matter hold many photons, it cannot show a negative Wigner
  function, and its averages carry the statistical error of the number
  of trajectories (about 1 % of a sideband's photon number with 4000).
  It gives intracavity moments at one time, not output spectra; the
  output spectra of a comb are still the linearized ones, around a
  stable steady state, and they still refuse an unstable drift matrix.
- **Technical noise.** Any classical noise with a known spectrum can
  now be carried through the resonator (example 13). The spectrum
  itself (thermorefractive, laser noise) is not computed from
  material physics: you supply it, with its source. The Raman noise of
  glass is computed since 0.20, from a cited response.
- **Pulsed pumping.** A pump that changes over many round trips
  (example 14) and a pulse train repeating once per round trip (pump
  profile and `d1`) are covered. A pump that changes during a single
  round trip in any other way is not.
- **Two rings with different line spacings** are covered (example 15)
  within the pairing approximation, which the builder checks.
- **Inference and fitting.** `infer_source` takes a known purity and
  jitter, and `fit_spectra_model` fits other models. One measured pair
  still cannot determine the purity, and a detuned squeezer's two
  fixed-angle traces cannot determine the detuning; the functions say
  so rather than guess.
- **Material constants.** None ship for the ring itself, on purpose:
  `n2`, loss and dispersion depend on the material, its fabrication and
  the wavelength, and a published value for one device is not a value
  for yours. `kerr_shift_from_n2` computes `g0` from numbers you supply;
  every `RingSpec` and `SolitonComb` requires a `reference`. The one
  exception (since 0.20) is the published Raman response of silica and
  the measured shock times, each with its source.
