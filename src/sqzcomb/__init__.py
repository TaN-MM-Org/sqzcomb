"""sqzcomb: squeezed light in Kerr microcombs, from steady state to detected noise.

Solves the Lugiato-Lefever equation for the classical intracavity field,
linearizes the quantum fluctuations around that steady state, and computes
output quadrature-noise spectra through the standard input-output relations,
so that a resonator design can be judged by the number a homodyne detector
would actually report.

Methodological basis: T. M. Mahim, M. M. Rahman and A. S. M. Mohsin,
"Overcoming the 3 dB squeezing extraction limit in silicon carbide
microcombs with a photonic molecule," Optics Express 34(18),
34822-34834 (2026), https://doi.org/10.1364/OE.612248 (open access).
The Raman noise of glass and the soliton timing noise (new in 0.20)
follow T. M. Mahim, M. M. Rahman and A. S. M. Mohsin, "The Raman
self-frequency shift predicts thermal timing noise in soliton
microcombs" (manuscript, 2026).
"""
from .lle import lle_evolve, homogeneous_steady_states
from .linearize import fluctuation_matrix, single_mode_parametric
from .molecule import (molecule_fluctuation_matrix, molecule_threshold,
                       output_variance_ports, photonic_molecule,
                       ring_line_frequencies,
                       vernier_molecule_fluctuation_matrix)
from .spectra import (optimal_band_angle, optimal_band_quadrature,
                      optimal_quadrature,
                      output_covariance_xxpp,
                      output_entanglement, output_entanglement_spectrum,
                      output_quadrature_variance, quadrature_extremes,
                      squeezing_db)
from .detection import (dark_equivalent_efficiency,
                        dark_from_clearance_db, detected_squeezing_db,
                        detected_variance, lossy_channel_xxpp,
                        max_phase_noise, phase_noise_squeezing_db,
                        phase_noise_variance, required_efficiency,
                        required_efficiency_db)
from .entangle import (duan_epr_sum, entanglement_report,
                       logarithmic_negativity, ppt_symplectic_eigenvalue,
                       two_mode_reduction)
from .gaussian import (covariance_xxpp, drift_from_qutip,
                       intracavity_covariance, principal_quadratures,
                       symplectic_eigenvalues)
from .soliton import continuation, newton_state, soliton_seed
from .thermal import thermal_occupation
from .physical import (RingSpec, intracavity_photons, kerr_shift_from_n2,
                       kerr_shift_from_gamma,
                       normalized_detuning,
                       normalized_dispersion, normalized_frequency,
                       normalized_pump, physical_frequency, threshold_power)
from .fitnoise import (ModelFit, NoiseFit, fit_noise_spectra,
                       fit_spectra_model, jitter_average,
                       molecule_spectra_model, noise_spectrum_db,
                       parametric_spectra_model)
from .inference import fit_squeezing_pairs, infer_source
from .lab import (design_noise_frequencies, gain_for_squeezing,
                  load_spectra_csv,
                  plan_noise_measurement, ring_from_threshold,
                  save_spectra_csv, shot_noise_normalize)
from .kerrpo import kerr_parametric_drift, kerr_parametric_states
from .master import (coherent_state, fock_operators, fock_state,
                     kerr_parametric_master, liouvillian, master_evolve,
                     master_moments, master_output_spectrum, steady_state,
                     wigner, wigner_negativity)
from .wigner_sde import WignerSamples, truncated_wigner, tw_mode_moments
from .technical import (classical_noise_variance,
                        classical_noise_variance_ports, gain_noise_drive,
                        lle_mode_amplitudes, normalized_psd,
                        pump_noise_drive, resonance_noise_drive)
from .pulsed import (covariance_evolution, parametric_pulse_drift,
                     temporal_mode_variance)
from .raman import (FIBER_GAIN_CALIBRATION, MEASURED_SHOCK_TIMES,
                    RamanResponse, noise_factor,
                    noise_factor_from_shock_time, raman_fraction_from_gain,
                    raman_gain, raman_noise_spectrum, scaled_to_shock_time,
                    shock_time, silica_response, timing_noise_ratio_estimate,
                    noise_share_below, law_correction, lin_agrawal_parts)
from .raman_lle import (raman_fluctuation_matrix, raman_kernel,
                        raman_lle_evolve, raman_noise_covariance,
                        raman_output_variance, raman_steady_state,
                        spectral_center)
from .timing import (SolitonComb, TimingNoise, bao_vacuum_timing_psd,
                     phase_noise_dbc, shock_time_from_shift,
                     soliton_pump_range, soliton_timing_noise,
                     SolitonWindow, soliton_window, raman_shift_estimate,
                     shock_time_from_shift_estimate, DetuningScan,
                     detuning_scan, ScanTest, scan_rejection_chance)
from .resonance import (fit_complex_transmission,
                        fit_resonance_transmission, fit_split_resonance,
                        split_transmission, through_amplitude,
                        through_transmission)

__version__ = "0.22.0"
__all__ = [
    "lle_evolve", "homogeneous_steady_states",
    "fluctuation_matrix", "single_mode_parametric",
    "photonic_molecule", "output_variance_ports", "molecule_threshold",
    "molecule_fluctuation_matrix",
    "newton_state", "soliton_seed", "continuation",
    "output_quadrature_variance", "squeezing_db",
    "output_covariance_xxpp", "output_entanglement",
    "output_entanglement_spectrum",
    "intracavity_covariance", "covariance_xxpp",
    "symplectic_eigenvalues", "principal_quadratures",
    "thermal_occupation",
    "RingSpec", "normalized_pump", "threshold_power",
    "normalized_detuning", "normalized_dispersion",
    "normalized_frequency", "physical_frequency", "intracavity_photons",
    "NoiseFit", "fit_noise_spectra", "noise_spectrum_db", "drift_from_qutip",
    "two_mode_reduction", "ppt_symplectic_eigenvalue",
    "logarithmic_negativity", "duan_epr_sum", "entanglement_report",
    "detected_variance", "detected_squeezing_db", "dark_from_clearance_db",
    "lossy_channel_xxpp", "required_efficiency", "required_efficiency_db",
    "phase_noise_variance", "phase_noise_squeezing_db", "max_phase_noise",
    "plan_noise_measurement", "design_noise_frequencies",
    "ring_from_threshold", "save_spectra_csv", "load_spectra_csv",
    "infer_source",
    # new in 0.13
    "ring_line_frequencies", "vernier_molecule_fluctuation_matrix",
    "ModelFit", "fit_spectra_model", "parametric_spectra_model",
    "molecule_spectra_model", "jitter_average",
    "kerr_parametric_drift", "kerr_parametric_states",
    "fock_operators", "liouvillian", "steady_state", "master_evolve",
    "fock_state", "coherent_state", "kerr_parametric_master",
    "master_moments", "master_output_spectrum", "wigner",
    "wigner_negativity",
    "classical_noise_variance", "classical_noise_variance_ports",
    "resonance_noise_drive", "pump_noise_drive", "gain_noise_drive",
    "lle_mode_amplitudes", "normalized_psd",
    "covariance_evolution", "temporal_mode_variance",
    "parametric_pulse_drift", "kerr_shift_from_n2", "kerr_shift_from_gamma",
    # new in 0.14
    "quadrature_extremes", "optimal_quadrature",
    "dark_equivalent_efficiency", "shot_noise_normalize",
    # new in 0.15
    "optimal_band_quadrature",
    # new in 0.16
    "fit_resonance_transmission", "through_transmission",
    "gain_for_squeezing",
    # new in 0.17
    "fit_squeezing_pairs", "fit_split_resonance", "split_transmission",
    # new in 0.18
    "through_amplitude", "fit_complex_transmission",
    # new in 0.19
    "optimal_band_angle",
    # new in 0.20
    "RamanResponse", "silica_response", "raman_noise_spectrum",
    "shock_time", "noise_factor", "noise_factor_from_shock_time",
    "timing_noise_ratio_estimate", "scaled_to_shock_time",
    "raman_fraction_from_gain", "raman_gain", "MEASURED_SHOCK_TIMES",
    "FIBER_GAIN_CALIBRATION",
    "raman_kernel", "raman_lle_evolve", "raman_steady_state",
    "raman_fluctuation_matrix", "raman_noise_covariance",
    "raman_output_variance", "spectral_center",
    "SolitonComb", "TimingNoise", "soliton_timing_noise",
    "soliton_pump_range", "phase_noise_dbc", "bao_vacuum_timing_psd",
    "shock_time_from_shift", "noise_share_below", "law_correction",
    "lin_agrawal_parts", "SolitonWindow", "soliton_window",
    "raman_shift_estimate", "shock_time_from_shift_estimate",
    "DetuningScan", "detuning_scan", "ScanTest", "scan_rejection_chance",
    # new in 0.22
    "truncated_wigner", "WignerSamples", "tw_mode_moments",
]
