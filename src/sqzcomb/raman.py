"""The Raman response of glass, and the random noise that comes with it
(new in 0.20).

Silica (and the silica cladding of silicon nitride rings) does not
respond to light instantly. A small part of its Kerr effect, the
fraction f_R, comes from atomic vibrations that take tens of
femtoseconds to follow the light. That delayed part is the Raman
response h(t), normalized here to unit area. It has two effects on a
soliton:

* a steady drag: the soliton's spectrum slides to lower frequencies
  (the Raman self-frequency shift), usually described by one number,
  the shock time tau_R;
* random kicks: the same vibrations are thermally (and at zero
  temperature, quantum mechanically) excited, so the refractive index
  flickers. By the fluctuation-dissipation theorem the size of this
  flicker is fixed by the same response, with no free parameter.

This module gives both, for any response, and the link between them.

Convention. The spectrum of the response is
H(Omega) = integral over t >= 0 of h(t) exp(i Omega t) dt, with Omega in
rad/s, so H(0) = 1 and Im H(Omega) > 0 for Omega > 0 for any glass with
Raman gain. A line at mode number k above the pump has
Omega = 2 pi k FSR.

The noise. The random phase rate per unit length of glass has the
symmetric spectrum 2 hbar omega_0 gamma f_R |Im H(Omega)|
[n_th(|Omega|) + 1/2] (P. D. Drummond and J. F. Corney, J. Opt. Soc. Am.
B 18, 139 (2001)), where n_th is the Bose occupation of the vibrations.
In the resonator equation, measured in units of the vacuum noise that
enters through the losses, every device factor cancels and the noise is

    Phi(Omega, T) = f_R |Im H(Omega)| [n_th(|Omega|) + 1/2]

(`raman_noise_spectrum`): the random phase rate xi of the normalized
equation has <xi xi> = 2 Phi (Supplement 1, Section S1, of Mahim,
Rahman and Mohsin, cited below).

The link (Eqs. (3) and (4) of the same paper). For a sech soliton of
width tau_s, both the drag and the noise are averaged over the same
band of frequencies, with weight Omega^4 / sinh^2(pi Omega tau_s / 2).
The drag gives the shock time

    tau_R(tau_s) = f_R  int Omega^3 Im H / sinh^2  /  int Omega^4 / sinh^2

(`shock_time`), and the noise gives the factor

    G(tau_s, T) = 3 pi tau_s^5 int Omega^4 Phi / sinh^2 dOmega

(`noise_factor`). The ratio of Raman to vacuum timing noise of the
soliton is then R = G delta_omega / kappa, with delta_omega / kappa the
pump detuning in linewidths. At room temperature n_th + 1/2 is close to
k_B T / (hbar Omega) over the band that matters, the two integrals
become the same, and

    G ~ (32/5) (k_B T / hbar) tau_R          (`noise_factor_from_shock_time`)

so a measured self-frequency shift fixes the noise without a model of
the glass. This form can only underestimate G (by less than 2 % at
300 K when the drag comes from below 3 THz).

Response models of silica (`silica_response`):

* "hc": Hollenbeck and Cantrell, 13 vibrational modes, J. Opt. Soc. Am.
  B 19, 2886 (2002); the mode table is the one printed in the py-fmas
  reference manual (O. Melchert and A. Demircan, module
  fmas.raman_response, function h_HC), with
  h(t) = sum_n A_n exp(-gamma_n t - Gamma_n^2 t^2 / 4) sin(omega_n t);
* "la": Lin and Agrawal, Opt. Lett. 31, 3086 (2006):
  h = (1 - f_b) h_BW + f_b (2 tau_b - t) exp(-t / tau_b) / tau_b^2 with
  f_b = 0.21, tau_b = 96 fs;
* "bw": Blow and Wood, IEEE J. Quantum Electron. 25, 2665 (1989):
  one damped oscillator with tau_1 = 12.2 fs, tau_2 = 32 fs.

Their fraction f_R is set so that the peak Raman gain equals the value
measured in fibers, g_R = 1.2e-13 m/W at 795.5 nm with n2 = 2.6e-20
m^2/W (Lin and Agrawal, as quoted in the paper below), which gives
0.219 (HC), 0.244 (LA) and 0.202 (BW). Silica in microresonators drags
solitons 1.2 to 2 times more weakly than this fiber calibration
implies, so for a device, scale the response to a measured shock time
(`scaled_to_shock_time`, `MEASURED_SHOCK_TIMES`).

Other materials: `RamanResponse.damped_oscillator` builds a one-line
response (the Blow-Wood form) from a line's center and width, for a
crystal whose Raman line you know; `RamanResponse.from_function`
accepts any spectrum you trust.

Source of the method: T. M. Mahim, M. M. Rahman and A. S. M. Mohsin,
"The Raman self-frequency shift predicts thermal timing noise in
soliton microcombs" (manuscript, 2026), with its Supplement 1.

What the tests hold this module to: unit area and causality (the real
and imaginary parts of each H agree with a direct transform of h(t)); the
fiber calibration and Table S1 of the paper (peak Im H, f_R, tau_R and G
at 131 fs, 300 K and 0 K, for HC, LA and BW); the exact integral
3 pi int x^4 / sinh^2(pi x / 2) dx = 32/5, so a flat Phi = Phi_0 gives
G = (32/5) Phi_0; the long-pulse limit tau_R -> f_R int t h(t) dt; that
the law never exceeds the exact G and agrees with it within 1 % at
300 K from 118 to 250 fs; and Corney and Drummond's printed
F(0) = 4.6e-2 for their one-line model of silica (J. Opt. Soc. Am. B 18,
153 (2001)).
"""
from __future__ import annotations

import dataclasses
from typing import Callable

import numpy as np
from scipy.constants import c as _C
from scipy.constants import hbar as _HBAR
from scipy.constants import k as _KB
from scipy.integrate import quad
from scipy.special import wofz

__all__ = ["RamanResponse", "silica_response", "raman_noise_spectrum",
           "shock_time", "noise_factor", "noise_factor_from_shock_time",
           "timing_noise_ratio_estimate", "scaled_to_shock_time",
           "raman_fraction_from_gain", "raman_gain", "MEASURED_SHOCK_TIMES",
           "FIBER_GAIN_CALIBRATION", "noise_share_below", "law_correction",
           "lin_agrawal_parts"]

# --------------------------------------------------------------------
# cited numbers
# --------------------------------------------------------------------

# Hollenbeck-Cantrell mode table, as printed in the py-fmas reference
# manual (fmas.raman_response, h_HC): omega_n in rad/fs, A_n, gamma_n and
# Gamma_n in 1/ps.
_HC_OMEGA = np.array([0.01060, 0.01884, 0.04356, 0.06828, 0.08721, 0.09362,
                      0.11518, 0.13029, 0.14950, 0.15728, 0.17518, 0.20343,
                      0.22886]) * 1e15
_HC_AMP = np.array([1.00, 11.40, 36.67, 67.67, 74.00, 4.50, 6.80, 4.60, 4.20,
                    4.50, 2.70, 3.10, 3.00])
_HC_GAMMA = np.array([1.64, 3.66, 5.49, 5.10, 4.25, 0.77, 1.30, 4.87, 1.87,
                      2.02, 4.71, 2.86, 5.02]) * 1e12
_HC_GAUSS = np.array([4.91, 10.40, 16.48, 15.30, 12.75, 2.31, 3.91, 14.60,
                      5.60, 6.06, 14.13, 8.57, 15.07]) * 1e12

#: Fiber calibration of the Raman gain used for the silica models:
#: peak gain g_R (m/W) at wavelength (m) with Kerr index n2 (m^2/W).
#: Lin and Agrawal, Opt. Lett. 31, 3086 (2006), as quoted in Mahim et
#: al. (2026), Section 2.
FIBER_GAIN_CALIBRATION = {"gain_m_per_w": 1.2e-13, "wavelength_m": 795.5e-9,
                          "n2_m2_per_w": 2.6e-20,
                          "reference": "Q. Lin and G. P. Agrawal, Opt. Lett. "
                                       "31, 3086 (2006), as quoted in Mahim "
                                       "et al. (2026), Sec. 2"}

#: Shock times (s) inferred from measured soliton self-frequency shifts,
#: in the convention where tau_R includes f_R, as quoted in Mahim et al.
#: (2026), Sections 3 and 6 and Supplement Sections S3 and S10.
MEASURED_SHOCK_TIMES = {
    "silica disk, Yi et al. 2016": {
        "shock_time_s": 1.8e-15,
        "reference": "X. Yi, Q.-F. Yang, K. Y. Yang and K. Vahala, Opt. "
                     "Lett. 41, 3419 (2016)"},
    "silica wedge, Yi et al. 2017": {
        "shock_time_s": 2.49e-15,
        "reference": "X. Yi et al., Nat. Commun. 8, 14869 (2017)"},
    "silica wedge, Yang et al. 2021": {
        "shock_time_s": 2.7e-15,
        "reference": "Q.-F. Yang et al., Nat. Commun. 12, 1442 (2021)"},
    "silicon nitride, Karpov et al. 2016": {
        "shock_time_s": 0.64e-15,
        "reference": "M. Karpov et al., Phys. Rev. Lett. 116, 103902 "
                     "(2016): 2 pi tau_R = 20 fs at f_R = 0.2, i.e. "
                     "f_R tau_R = 0.64 fs (the value Yi et al. 2016 used)"},
    "silicon nitride, Nie et al. 2025": {
        "shock_time_s": 0.73e-15,
        "reference": "B. Nie et al., arXiv:2511.04013 (2025)"},
}


# --------------------------------------------------------------------
# response objects
# --------------------------------------------------------------------

def _check_omega(omega):
    w = np.asarray(omega, dtype=float)
    if not np.all(np.isfinite(w)):
        raise ValueError("frequencies must be finite")
    return w


def _bw_spectrum(omega, tau1, tau2):
    """Blow-Wood spectrum for h = (t1^2+t2^2)/(t1 t2^2) e^{-t/t2} sin(t/t1)."""
    a = 1.0 / tau2 - 1j * omega
    w = 1.0 / tau1
    return (tau1 ** 2 + tau2 ** 2) / (tau1 * tau2 ** 2) * w / (a * a + w * w)


def _la_spectrum(omega, fb=0.21, taub=96e-15, tau1=12.2e-15, tau2=32e-15):
    a = 1.0 / taub - 1j * omega
    boson = (2.0 * taub / a - 1.0 / (a * a)) / taub ** 2
    return (1.0 - fb) * _bw_spectrum(omega, tau1, tau2) + fb * boson


def _hc_raw(omega):
    # integral over t >= 0 of exp(-a t - b t^2), b = Gamma^2 / 4, written
    # with the Faddeeva function w(z) = exp(-z^2) erfc(-i z):
    # sqrt(pi) / (2 sqrt(b)) * w(i a / (2 sqrt(b)))
    om = np.asarray(omega, dtype=float)[..., None]
    sb = _HC_GAUSS / 2.0

    def lap(a):
        return np.sqrt(np.pi) / (2.0 * sb) * wofz(1j * a / (2.0 * sb))

    # sin(w t) = (e^{i w t} - e^{-i w t}) / 2i
    val = (lap(_HC_GAMMA - 1j * (om + _HC_OMEGA))
           - lap(_HC_GAMMA - 1j * (om - _HC_OMEGA))) / 2j
    return np.sum(_HC_AMP * val, axis=-1)


_HC_AREA = float(_hc_raw(0.0).real)


def _hc_spectrum(omega):
    return _hc_raw(omega) / _HC_AREA


def _peak_imag(spectrum, lo=1e11, hi=2 * np.pi * 60e12):
    """Largest |Im H| on (lo, hi), found on a dense grid then refined."""
    grid = np.linspace(lo, hi, 60001)
    vals = np.abs(np.asarray(spectrum(grid)).imag)
    j = int(np.argmax(vals))
    from scipy.optimize import minimize_scalar
    a, b = grid[max(j - 1, 0)], grid[min(j + 1, grid.size - 1)]
    res = minimize_scalar(lambda w: -abs(complex(spectrum(np.array([w]))[0]).imag),
                          bounds=(a, b), method="bounded",
                          options={"xatol": 1e-6 * (b - a)})
    return float(max(-res.fun, vals[j])), float(res.x)


@dataclasses.dataclass(frozen=True)
class RamanResponse:
    """A delayed (Raman) response: its spectrum H(Omega) with H(0) = 1,
    and the fraction f_R of the Kerr effect it carries.

    name : a label.
    fraction : f_R, in [0, 1).
    spectrum_function : callable Omega (rad/s, array) -> H(Omega)
        (complex array), with H(0) = 1 and Im H > 0 for Omega > 0.
    reference : where the model and its numbers come from (required).
    """

    name: str
    fraction: float
    spectrum_function: Callable
    reference: str

    def __post_init__(self):
        f = float(self.fraction)
        if not (np.isfinite(f) and 0.0 <= f < 1.0):
            raise ValueError(f"the Raman fraction must lie in [0, 1) (got "
                             f"{self.fraction!r})")
        if not callable(self.spectrum_function):
            raise ValueError("spectrum_function must be callable")
        if not isinstance(self.reference, str) or not self.reference.strip():
            raise ValueError("a RamanResponse needs a `reference` naming "
                             "where the model comes from")
        h0 = complex(np.asarray(self.spectrum_function(np.array([0.0])))[0])
        if not abs(h0 - 1.0) < 1e-6:
            raise ValueError(f"the response must have unit area, H(0) = 1 "
                             f"(got {h0:.6g}); put its strength in "
                             "`fraction` instead")
        probe = np.asarray(self.spectrum_function(
            np.array([2 * np.pi * 1e12, 2 * np.pi * 5e12, 2 * np.pi * 13e12])))
        if np.any(probe.imag < 0):
            raise ValueError("Im H(Omega) must be >= 0 for Omega > 0 in "
                             "this convention (H = int h(t) e^{+i Omega t} "
                             "dt); a negative value means the opposite sign "
                             "convention or a response with Raman loss")

    def spectrum(self, omega):
        """H(Omega) at angular frequencies Omega (rad/s)."""
        w = _check_omega(omega)
        return np.asarray(self.spectrum_function(np.atleast_1d(w)),
                          dtype=complex).reshape(w.shape)

    def kernel(self, omega):
        """The whole Kerr response at Omega: (1 - f_R) + f_R H(Omega)."""
        f = float(self.fraction)
        return (1.0 - f) + f * self.spectrum(omega)

    def peak(self):
        """(largest Im H, the Omega in rad/s where it sits)."""
        return _peak_imag(self.spectrum_function)

    def with_fraction(self, fraction, note=""):
        """The same response shape with another fraction f_R."""
        ref = self.reference + (f"; {note}" if note else "")
        return RamanResponse(self.name, float(fraction),
                             self.spectrum_function, ref)

    @staticmethod
    def damped_oscillator(center_hz, width_hz, fraction, reference,
                          name="one line"):
        """A single Raman line (the Blow-Wood form): h(t) proportional to
        exp(-t / tau_2) sin(t / tau_1), unit area, with
        1/tau_1 = 2 pi center_hz and 1/tau_2 = pi width_hz, so the line
        sits near center_hz with a full width near width_hz (exactly a
        Lorentzian pair at +-1/tau_1 with half width 1/tau_2)."""
        f0, df = float(center_hz), float(width_hz)
        if not (np.isfinite(f0) and np.isfinite(df) and f0 > 0 and df > 0):
            raise ValueError("center_hz and width_hz must be positive")
        t1 = 1.0 / (2 * np.pi * f0)
        t2 = 1.0 / (np.pi * df)
        return RamanResponse(name, fraction,
                             lambda w: _bw_spectrum(w, t1, t2), reference)

    @staticmethod
    def from_function(spectrum_function, fraction, reference,
                      name="custom"):
        """Any response whose spectrum you trust (H(0) = 1 is checked)."""
        return RamanResponse(name, fraction, spectrum_function, reference)


def raman_fraction_from_gain(spectrum_function, gain_m_per_w, n2_m2_per_w,
                             wavelength_m):
    """f_R that makes the peak Raman gain equal a measured one.

    The power gain of the response is
    g_R(Omega) = f_R (2 omega_0 / c) n2 |Im H(Omega)|
    (Lin and Agrawal 2006, as written in Supplement S1 of Mahim et al.),
    so f_R = g_R,peak lambda / (4 pi n2 peak |Im H|).
    """
    for name, v in (("gain", gain_m_per_w), ("n2", n2_m2_per_w),
                    ("wavelength", wavelength_m)):
        if not (np.isfinite(float(v)) and float(v) > 0):
            raise ValueError(f"{name} must be positive")
    peak, _ = _peak_imag(spectrum_function)
    return float(gain_m_per_w) * float(wavelength_m) / (
        4.0 * np.pi * float(n2_m2_per_w) * peak)


def raman_gain(response, omega, n2_m2_per_w, wavelength_m):
    """Raman power gain g_R(Omega) in m/W:
    f_R (2 omega_0 / c) n2 |Im H(Omega)|."""
    w0 = 2.0 * np.pi * _C / float(wavelength_m)
    return float(response.fraction) * (2.0 * w0 / _C) * float(n2_m2_per_w) \
        * np.abs(response.spectrum(omega).imag)


_SILICA = {
    "hc": (_hc_spectrum, "Hollenbeck-Cantrell",
           "D. Hollenbeck and C. D. Cantrell, J. Opt. Soc. Am. B 19, 2886 "
           "(2002); mode table from the py-fmas reference manual "
           "(fmas.raman_response, h_HC)"),
    "la": (_la_spectrum, "Lin-Agrawal",
           "Q. Lin and G. P. Agrawal, Opt. Lett. 31, 3086 (2006): f_b = "
           "0.21, tau_b = 96 fs, with the Blow-Wood part (12.2 fs, 32 fs)"),
    "bw": (lambda w: _bw_spectrum(w, 12.2e-15, 32e-15), "Blow-Wood",
           "K. J. Blow and D. Wood, IEEE J. Quantum Electron. 25, 2665 "
           "(1989): tau_1 = 12.2 fs, tau_2 = 32 fs"),
}
_FIBER_FRACTION_CACHE = {}


def silica_response(model="hc", fraction=None):
    """One of the three standard Raman models of silica.

    model : "hc" (Hollenbeck-Cantrell, the default), "la" (Lin-Agrawal)
        or "bw" (Blow-Wood, a single line; it has about half the gain of
        the others at 1 to 3 THz relative to its peak, so it gives about
        half their noise, and is best kept for checks).
    fraction : f_R; by default the fiber calibration
        (`FIBER_GAIN_CALIBRATION`), which gives 0.219, 0.244 and 0.202.
        For a resonator, prefer `scaled_to_shock_time` with a measured
        shock time.
    """
    key = str(model).lower()
    if key not in _SILICA:
        raise ValueError(f"unknown silica model {model!r}; use 'hc', 'la' "
                         "or 'bw'")
    fn, label, ref = _SILICA[key]
    if fraction is None:
        if key not in _FIBER_FRACTION_CACHE:
            cal = FIBER_GAIN_CALIBRATION
            _FIBER_FRACTION_CACHE[key] = raman_fraction_from_gain(
                fn, cal["gain_m_per_w"], cal["n2_m2_per_w"],
                cal["wavelength_m"])
        fraction = _FIBER_FRACTION_CACHE[key]
        ref = ref + "; f_R from the fiber gain calibration (" + \
            FIBER_GAIN_CALIBRATION["reference"] + ")"
    return RamanResponse(label, float(fraction), fn, ref)


# --------------------------------------------------------------------
# noise and the link to the self-frequency shift
# --------------------------------------------------------------------

def _half_plus_occupation_times_omega(omega, temperature):
    """Omega (n_th(|Omega|) + 1/2) for Omega >= 0, finite at Omega = 0
    (where it tends to k_B T / hbar)."""
    w = np.abs(np.asarray(omega, dtype=float))
    T = float(temperature)
    if T == 0.0:
        return 0.5 * w
    x = _HBAR * w / (_KB * T)
    out = np.empty_like(w)
    small = x < 1e-6
    # (x/2) coth(x/2) = 1 + x^2/12 - ...  -> Omega (n + 1/2) = kT/hbar * that
    out[small] = _KB * T / _HBAR * (1.0 + x[small] ** 2 / 12.0)
    xs = x[~small]
    out[~small] = _KB * T / _HBAR * (0.5 * xs / np.tanh(0.5 * xs))
    return out


def _check_temperature(temperature):
    T = float(temperature)
    if not (np.isfinite(T) and T >= 0.0):
        raise ValueError("temperature must be finite and >= 0 (kelvin)")
    return T


def raman_noise_spectrum(response, omega, temperature):
    """Phi(Omega, T) = f_R |Im H(Omega)| [n_th(|Omega|) + 1/2]: the Raman
    noise of the glass in units of the vacuum noise of the losses
    (see the module docstring). At Omega = 0 the value is the limit,
    f_R (d Im H / d Omega)(0) k_B T / hbar.

    omega : angular frequencies in rad/s; temperature in kelvin.
    """
    T = _check_temperature(temperature)
    w = _check_omega(omega)
    flat = np.abs(np.atleast_1d(w)).astype(float)
    out = np.empty_like(flat)
    nz = flat > 0
    if np.any(nz):
        im = np.abs(response.spectrum(flat[nz]).imag)
        out[nz] = float(response.fraction) * im / flat[nz] \
            * _half_plus_occupation_times_omega(flat[nz], T)
    if np.any(~nz):
        eps = 2 * np.pi * 1e9
        slope = abs(complex(response.spectrum(np.array([eps]))[0]).imag) / eps
        out[~nz] = float(response.fraction) * slope * \
            _half_plus_occupation_times_omega(np.array([0.0]), T)[0]
    return out.reshape(w.shape)


def _check_width(width):
    t = float(width)
    if not (np.isfinite(t) and t > 0):
        raise ValueError("the soliton width must be positive (seconds; the "
                         "sech width, 0.567 of the full width at half "
                         "maximum)")
    return t


def _band(width):
    """Upper limit of the soliton band: sinh^-2 has fallen by e^-80."""
    return 80.0 / (np.pi * width)


def _quad(fn, upper, points=None):
    val, _ = quad(fn, 0.0, upper, limit=400, points=points,
                  epsabs=0.0, epsrel=1e-10)
    return val


def _points(width, upper):
    pts = [p for p in _HC_OMEGA if p < upper]
    return pts or None


def shock_time(response, soliton_width):
    """The shock time tau_R(tau_s) (seconds) that a first-order Raman
    model needs to give a sech soliton of width tau_s the same
    self-frequency shift as the full response (Supplement Eq. (S5);
    tau_R includes f_R, as in the measured values)."""
    ts = _check_width(soliton_width)
    up = _band(ts)

    def num(w):
        x = 0.5 * np.pi * w * ts
        return w ** 3 * complex(response.spectrum(np.array([w]))[0]).imag \
            / np.sinh(x) ** 2 if x > 0 else 0.0
    # exact denominator: int_0^inf w^4 / sinh^2(pi w ts / 2) dw
    den = (2.0 / (np.pi * ts)) ** 5 * np.pi ** 4 / 30.0
    return float(response.fraction) * _quad(num, up, _points(ts, up)) / den


def noise_factor(response, soliton_width, temperature):
    """The factor G(tau_s, T) of Eq. (3): the Raman noise averaged over the
    soliton's band, so that the Raman-to-vacuum ratio of the timing
    noise is R = G delta_omega / kappa (before the shift's own effect on
    the soliton; `sqzcomb.timing` computes the full answer)."""
    ts = _check_width(soliton_width)
    T = _check_temperature(temperature)
    up = _band(ts)

    def integrand(w):
        x = 0.5 * np.pi * w * ts
        if x <= 0:
            return 0.0
        return w ** 4 * float(raman_noise_spectrum(response, np.array([w]),
                                                   T)[0]) / np.sinh(x) ** 2
    return 3.0 * np.pi * ts ** 5 * 2.0 * _quad(integrand, up,
                                               _points(ts, up))


def noise_factor_from_shock_time(shock_time_s, temperature):
    """G ~ (32/5) (k_B T / hbar) tau_R (Eq. (4)): the noise factor from a
    shock time inferred from a measured self-frequency shift. Valid
    where hbar Omega << k_B T over the soliton band (room temperature);
    it can only underestimate the exact G. Near zero temperature only
    the zero-point part is left and this law does not hold: use
    `noise_factor` with a response."""
    tr = float(shock_time_s)
    if not (np.isfinite(tr) and tr >= 0):
        raise ValueError("the shock time must be finite and >= 0 (seconds)")
    T = _check_temperature(temperature)
    return 32.0 / 5.0 * _KB * T / _HBAR * tr


def timing_noise_ratio_estimate(shock_time_s, detuning_hz, linewidth_hz,
                                temperature=300.0):
    """Quick estimate of the Raman-to-vacuum ratio of soliton timing noise,
    R ~ (32/5) (k_B T / hbar) tau_R (delta_omega / kappa).

    detuning_hz : pump-resonance detuning delta_omega / 2 pi (Hz).
    linewidth_hz : loaded linewidth kappa / 2 pi (Hz).
    The full model (`sqzcomb.timing.soliton_timing_noise`) also includes
    the self-frequency shift's effect on the soliton; for silica
    resonators it gives up to about 30 % less Raman noise than this.
    """
    d, k = float(detuning_hz), float(linewidth_hz)
    if not (np.isfinite(d) and np.isfinite(k) and d > 0 and k > 0):
        raise ValueError("detuning and linewidth must be positive (Hz)")
    return noise_factor_from_shock_time(shock_time_s, temperature) * d / k


def scaled_to_shock_time(response, shock_time_s, soliton_width):
    """The response with its fraction f_R rescaled so that its shock time
    at the given soliton width equals a measured one. This keeps the
    shape (and so the noise in the band that matters, which shares the
    drag's weight) and changes drag and noise together."""
    target = float(shock_time_s)
    if not (np.isfinite(target) and target > 0):
        raise ValueError("the shock time must be positive (seconds)")
    model = shock_time(response, soliton_width)
    if model <= 0:
        raise ValueError("this response gives no drag; it cannot be "
                         "scaled to a shock time")
    f = float(response.fraction) * target / model
    if f >= 1.0:
        raise ValueError(f"matching {target:.3g} s would need f_R = {f:.3g}"
                         " >= 1")
    return response.with_fraction(
        f, f"f_R scaled to shock time {target:.4g} s at width "
           f"{float(soliton_width):.4g} s")


# --------------------------------------------------------------------
# where the noise comes from (new in 0.21)
# --------------------------------------------------------------------

def _noise_integral(response, ts, T, upper):
    def integrand(w):
        x = 0.5 * np.pi * w * ts
        if x <= 0:
            return 0.0
        return w ** 4 * float(raman_noise_spectrum(response, np.array([w]),
                                                   T)[0]) / np.sinh(x) ** 2
    return _quad(integrand, upper, _points(ts, upper))


def noise_share_below(response, soliton_width, temperature, frequency_hz):
    """The share of the noise factor G that comes from vibrations below
    a frequency (new in 0.21).

    frequency_hz : the cut, as an ordinary frequency Omega / 2 pi (Hz);
        a list gives a list of shares.

    G averages the Raman noise over the soliton's band with the weight
    Omega^4 / sinh^2(pi Omega tau_s / 2); this returns the part of that
    average from 0 up to the cut, divided by the whole. It tells you
    which part of the glass response sets the noise, and so which part
    of a model must be right. Supplement S4 of the paper below gives,
    for the HC model at 300 K and 131 fs, 0.022, 0.150, 0.629, 0.908 and
    0.983 below 0.5, 1, 2, 3 and 4 THz (checked in the tests).
    """
    ts = _check_width(soliton_width)
    T = _check_temperature(temperature)
    many = np.ndim(frequency_hz) > 0
    cuts = [float(x) for x in np.atleast_1d(frequency_hz)]
    if not all(np.isfinite(x) and x >= 0 for x in cuts):
        raise ValueError("the cut frequency must be finite and >= 0 (Hz)")
    up = _band(ts)
    whole = _noise_integral(response, ts, T, up)
    if whole <= 0:
        raise ValueError("this response gives no noise")
    out = [min(_noise_integral(response, ts, T, min(2 * np.pi * x, up))
               / whole, 1.0) if x > 0 else 0.0 for x in cuts]
    return out if many else out[0]


def law_correction(response, soliton_width, temperature):
    """The factor q-bar in G = (32/5) (k_B T / hbar) tau_R q-bar
    (Supplement Eq. (S6) of the paper below; new in 0.21).

    It is the exact noise factor (`noise_factor`) over the simple law
    (`noise_factor_from_shock_time` with this response's shock time):
    the average of (hbar Omega / k_B T)(n_th + 1/2) over the band, which
    is never below 1. The paper gives 1.003 to 1.010 at 300 K and 1.04
    to 1.15 at 77 K for the HC and LA models and widths of 118 to 250
    fs (checked in the tests). Use it to see how far the simple law can
    be trusted at a temperature: at 300 K it is within 1 %; cooled
    resonators need the exact value. At 0 K the law gives zero, so the
    factor is not defined there and a ValueError is raised.
    """
    T = _check_temperature(temperature)
    if T == 0.0:
        raise ValueError("at 0 K the law gives zero; use noise_factor")
    law = noise_factor_from_shock_time(shock_time(response, soliton_width), T)
    if law <= 0:
        raise ValueError("this response gives no drag")
    return float(noise_factor(response, soliton_width, T) / law)


def _boson_spectrum(omega, taub=96e-15):
    a = 1.0 / taub - 1j * np.asarray(omega, dtype=float)
    return (2.0 * taub / a - 1.0 / (a * a)) / taub ** 2


def lin_agrawal_parts(fraction=None):
    """The Lin-Agrawal model split into its two parts (new in 0.21):
    (oscillator part, Boson-peak part).

    The LA model is h = (1 - f_b) h_BW + f_b h_b, with h_b = (2 tau_b -
    t) exp(-t / tau_b) / tau_b^2, f_b = 0.21 and tau_b = 96 fs; Lin and
    Agrawal (Opt. Lett. 31, 3086 (2006)) attribute h_b to the Boson
    peak, the excess of low-frequency vibrations found in glasses. Each
    part is returned as a unit-area response with its share of the
    fraction, f_R (1 - f_b) and f_R f_b, where f_R is the given fraction
    or by default the fiber calibration of the whole LA model (0.244).

    The shock time and the noise factor are both linear in Im H, so
    they split exactly: the values of the two parts add up to those of
    `silica_response("la")` (checked in the tests). Supplement S4 of the
    paper below finds that the Boson-peak part gives 51 to 56 % of both
    for widths of 118 to 245 fs.
    """
    whole = silica_response("la", fraction)
    fb = 0.21
    fr = float(whole.fraction)
    ref = whole.reference
    main = RamanResponse(
        "Lin-Agrawal, oscillator part", fr * (1.0 - fb),
        lambda w: _bw_spectrum(w, 12.2e-15, 32e-15),
        ref + "; oscillator part, fraction f_R (1 - f_b)")
    boson = RamanResponse(
        "Lin-Agrawal, Boson-peak part", fr * fb, _boson_spectrum,
        ref + "; Boson-peak part, fraction f_R f_b")
    return main, boson
