"""How much a soliton's arrival time wanders: vacuum noise and the Raman
noise of the glass (new in 0.20).

A soliton microcomb is a pulse going round a ring. Its arrival time at
the output is never perfectly regular. Two noises push it:

* vacuum noise, which enters wherever light can leave the ring (the
  coupler and the internal loss, total rate kappa);
* the Raman noise of the glass: thermal and zero-point vibrations that
  make the refractive index flicker (`sqzcomb.raman`).

Both kick the soliton's carrier frequency; through dispersion each kick
changes its speed, so the arrival time does a random walk. Well below
the linewidth the timing spectrum falls as 1 / f^2.

`soliton_timing_noise` computes this from the exact linear theory: the
soliton is solved on a grid (with the full delayed Raman response,
which also makes it drift), the equations are linearized around it, and
the spectrum of its center (the centroid of |psi - background|^2) is
S(omega) = g G Sigma G^dag g^dag, with G = (-i omega - M)^-1, Sigma the
covariance of each noise and g the linearized centroid. Below the
linewidth the walk is set by the soliton's free sliding (the zero
eigenvalue of M), so the 1/f^2 coefficient is also computed directly
from the left and right zero modes; the two agree (checked).

What you get (`TimingNoise`): the one-sided timing spectrum in s^2/Hz
of the vacuum-only model (no Raman effect at all), of the vacuum part
with the Raman drag, of the Raman part and of the total, at the
offsets you ask for; and the low-offset ratios that need no absolute
calibration: Raman over vacuum (R), the change of the vacuum part by
the drag, and the total over the vacuum-only model. Absolute spectra
need the Kerr shift per photon g0; the ratios do not.

The grid. A high-Q ring is far longer than its soliton, so by default
the calculation uses a stretch of the ring around the soliton (the
"window", 20 sqrt(2 delta_omega / kappa) soliton widths, as in the
paper below) on 1024 points; its lines are then spaced by more than one
free spectral range. The noise per unit length and the soliton are the
same, so the results do not change (checked: the window and the whole
ring agree). `window="ring"` uses the whole ring, one grid line per
comb line. A second calculation on half the points is made by default
and its change reported, together with the stability of the soliton.

Unit conversions. Normalized time is in 2/kappa, so omega_n =
4 pi f / kappa. A centroid move delta_theta on a window of length T_w
is a time delta_theta T_w / (2 pi). The one-sided spectrum per Hz is
twice the two-sided one, and a two-sided density in normalized time is
kappa/2 times that in seconds. The vacuum noise of each grid line is
chi m in field units, with chi = 2 g0 / kappa (`sqzcomb.physical`) and
m = T_R / T_w the lines of the ring per grid line.

Phase noise of a carrier at f_c made from the pulse train (for example
the photodetected repetition rate): L(f) = (2 pi f_c)^2 S_t(f) / 2
(`phase_noise_dbc`), the convention of Jeong et al., Optica 7, 1108
(2020), whose pair -152 dBc/Hz at 15 GHz and 1.6e-37 s^2/Hz confirms it.

Source: T. M. Mahim, M. M. Rahman and A. S. M. Mohsin, "The Raman
self-frequency shift predicts thermal timing noise in soliton
microcombs" (manuscript, 2026), Sections 2 to 7 and Supplement 1. The
tests reproduce its numbers: the exact ratios of Supplement Section S5,
Table S2 (devices A and B), the absolute spectra of Section S9, the
silicon nitride comb of Section 6 and the mode-crossing check of
Section S12; and the drift-matched shock time agrees with Eq. (S5)
within 1 %, as in Section S3.
"""
from __future__ import annotations

import dataclasses
import warnings

import numpy as np
from scipy.constants import c as _C
from scipy.constants import hbar as _HBAR

from .lle import homogeneous_steady_states
from .raman import (RamanResponse, noise_factor_from_shock_time,
                    raman_noise_spectrum, scaled_to_shock_time, shock_time,
                    silica_response)
from .raman_lle import (_blocks_wrapped, raman_kernel, raman_steady_state,
                        spectral_center)
from .soliton import soliton_seed

__all__ = ["SolitonComb", "TimingNoise", "soliton_timing_noise",
           "soliton_pump_range", "phase_noise_dbc", "bao_vacuum_timing_psd",
           "shock_time_from_shift", "SolitonWindow", "soliton_window",
           "raman_shift_estimate", "shock_time_from_shift_estimate",
           "DetuningScan", "detuning_scan", "ScanTest",
           "scan_rejection_chance"]


# --------------------------------------------------------------------
# the device
# --------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class SolitonComb:
    """A soliton microcomb, in laboratory units.

    fsr_hz : free spectral range (the repetition rate), Hz.
    linewidth_hz : loaded linewidth kappa / 2 pi (full width), Hz.
    detuning_hz : pump-resonance detuning delta_omega / 2 pi, Hz (> 0 on
        the red side, where solitons live).
    d2_hz : dispersion D2 / 2 pi in Hz (> 0 anomalous), the curvature of
        the resonance frequencies versus mode number. Give either this
        or soliton_width_s.
    soliton_width_s : sech width tau_s of the soliton (0.567 of the full
        width at half maximum); with the detuning it fixes D2 through
        tau_s^2 = D2 / (2 delta_omega D1^2), D1 = 2 pi fsr.
    g0_hz : Kerr shift per photon g0 / 2 pi (Hz). Needed only for the
        absolute spectra in s^2/Hz; the ratios do not depend on it.
    wavelength_m : pump wavelength; needed only for the soliton energy.
    pump_over_minimum : pump power over the least power that can hold a
        soliton at this detuning (Herr et al. 2014). Default 1.38, the
        choice of the paper; the ratios depend on it only weakly.
    pump_power_w, escape_efficiency : instead of pump_over_minimum, the
        pump power in the bus waveguide and kappa_ext / kappa; these
        need g0_hz and wavelength_m (F^2 = 8 g0 kappa_ext P / (kappa^3
        hbar omega_0), `sqzcomb.physical`).
    reference : where the numbers come from (required).
    """

    fsr_hz: float
    linewidth_hz: float
    detuning_hz: float
    reference: str
    d2_hz: float = None
    soliton_width_s: float = None
    g0_hz: float = None
    wavelength_m: float = None
    pump_over_minimum: float = 1.38
    pump_power_w: float = None
    escape_efficiency: float = None

    def __post_init__(self):
        for name in ("fsr_hz", "linewidth_hz", "detuning_hz"):
            v = float(getattr(self, name))
            if not (np.isfinite(v) and v > 0):
                raise ValueError(f"{name} must be positive (Hz)")
        if (self.d2_hz is None) == (self.soliton_width_s is None):
            raise ValueError("give exactly one of d2_hz and soliton_width_s")
        for name in ("d2_hz", "soliton_width_s", "g0_hz", "wavelength_m"):
            v = getattr(self, name)
            if v is not None and not (np.isfinite(float(v)) and float(v) > 0):
                raise ValueError(f"{name} must be positive when given (for "
                                 "d2_hz: anomalous dispersion, D2 > 0, is "
                                 "needed for bright solitons)")
        if (self.pump_power_w is None) != (self.escape_efficiency is None):
            raise ValueError("give pump_power_w and escape_efficiency "
                             "together")
        if self.pump_power_w is not None:
            if self.g0_hz is None or self.wavelength_m is None:
                raise ValueError("a pump power needs g0_hz and wavelength_m")
            e = float(self.escape_efficiency)
            if not (np.isfinite(e) and 0.0 < e <= 1.0):
                raise ValueError("escape_efficiency must lie in (0, 1]")
            if not (np.isfinite(float(self.pump_power_w))
                    and float(self.pump_power_w) > 0):
                raise ValueError("pump_power_w must be positive")
        p = self.pump_ratio if self.pump_power_w is not None \
            else float(self.pump_over_minimum)
        if not (np.isfinite(p) and p > 1.0):
            raise ValueError(
                f"the pump is {p:.3g} times the least power that holds a "
                "soliton at this detuning; it must be more than 1 (Herr et "
                "al., Nat. Photonics 8, 145 (2014))")
        if not isinstance(self.reference, str) or not self.reference.strip():
            raise ValueError("SolitonComb needs a `reference` naming where "
                             "its numbers come from")
        a = self.alpha
        if not a > np.sqrt(3.0):
            raise ValueError(
                f"detuning / linewidth = {a / 2:.3g} is too small: solitons "
                "need 2 delta_omega / kappa > sqrt(3) (Herr et al., Nat. "
                "Photonics 8, 145 (2014))")

    # derived numbers ------------------------------------------------
    @property
    def alpha(self):
        """Normalized detuning 2 delta_omega / kappa."""
        return 2.0 * float(self.detuning_hz) / float(self.linewidth_hz)

    @property
    def d2_rad(self):
        """D2 in rad/s."""
        if self.d2_hz is not None:
            return 2.0 * np.pi * float(self.d2_hz)
        D1 = 2.0 * np.pi * float(self.fsr_hz)
        dw = 2.0 * np.pi * float(self.detuning_hz)
        return 2.0 * dw * float(self.soliton_width_s) ** 2 * D1 ** 2

    @property
    def width(self):
        """Sech width tau_s (s) from the detuning and D2."""
        if self.soliton_width_s is not None:
            return float(self.soliton_width_s)
        D1 = 2.0 * np.pi * float(self.fsr_hz)
        dw = 2.0 * np.pi * float(self.detuning_hz)
        return float(np.sqrt(self.d2_rad / (2.0 * dw)) / D1)

    @property
    def pump(self):
        """Normalized pump F of `sqzcomb.lle`."""
        if self.pump_power_w is not None:
            kappa = 2.0 * np.pi * float(self.linewidth_hz)
            w0 = 2.0 * np.pi * _C / float(self.wavelength_m)
            g0 = 2.0 * np.pi * float(self.g0_hz)
            kex = float(self.escape_efficiency) * kappa
            return float(np.sqrt(8.0 * g0 * kex * float(self.pump_power_w)
                                 / (kappa ** 3 * _HBAR * w0)))
        return float(np.sqrt(float(self.pump_over_minimum) * 8.0
                             * self.alpha / np.pi ** 2))

    @property
    def pump_ratio(self):
        """Pump power over the least power that holds a soliton."""
        return (self.pump / soliton_pump_range(self.alpha)) ** 2


def soliton_pump_range(alpha):
    """Least normalized pump F that holds a soliton at normalized
    detuning alpha = 2 delta_omega / kappa: solitons exist for
    sqrt(3) < alpha < pi^2 F^2 / 8 (Herr et al., Nat. Photonics 8, 145
    (2014), as used in Supplement S9 of the paper), so F_min =
    sqrt(8 alpha) / pi. In laboratory units F^2 = 8 g0 kappa_ext P /
    (kappa^3 hbar omega_0) (`sqzcomb.physical.normalized_pump`)."""
    a = float(alpha)
    if not (np.isfinite(a) and a > np.sqrt(3.0)):
        raise ValueError("solitons need alpha > sqrt(3)")
    return float(np.sqrt(8.0 * a) / np.pi)


# --------------------------------------------------------------------
# results
# --------------------------------------------------------------------

@dataclasses.dataclass
class TimingNoise:
    """Result of `soliton_timing_noise`. Spectra are one-sided, in s^2/Hz,
    and are None when the comb has no g0."""

    offsets_hz: np.ndarray
    vacuum_only: np.ndarray       # the model without any Raman effect
    vacuum: np.ndarray            # vacuum noise, with the Raman drag
    raman: np.ndarray             # Raman noise of the glass
    total: np.ndarray
    raman_to_vacuum: float        # R at low offset
    vacuum_change: float          # vacuum part / vacuum-only model
    total_over_vacuum_only: float
    low_offset_coefficient: float  # C in S_t(f) = C / f^2, total (s^2 Hz)
    low_offset_coefficient_vacuum_only: float
    temperature: float
    shock_time: float             # of the response at this width (s)
    law_ratio: float              # Eq. (4): (32/5)(kT/hbar) tau_R dw/kappa
    frequency_shift_hz: float     # center of the soliton spectrum
    repetition_rate_shift_hz: float  # change of the round-trip rate
    soliton_width: float          # tau_s of the computed soliton (s)
    energy_j: float               # soliton energy (None without g0, lambda)
    grid_change: float            # largest relative change on half grid
    largest_growth_rate: float    # largest Re(eigenvalue) besides sliding
    points: int
    window_s: float

    def summary(self):
        """A few lines in words."""
        lines = [
            f"Raman / vacuum timing noise at low offset: "
            f"{self.raman_to_vacuum:.3g}",
            f"vacuum part changed by the Raman drag: x"
            f"{self.vacuum_change:.3g}",
            f"total / vacuum-only model: {self.total_over_vacuum_only:.3g} "
            f"(at {self.temperature:g} K)",
            f"simple law (Eq. 4): {self.law_ratio:.3g}",
            f"self-frequency shift: {self.frequency_shift_hz / 1e9:.4g} GHz",
        ]
        if self.low_offset_coefficient is not None:
            lines.append(f"S_t(f) = {self.low_offset_coefficient:.3g} / f^2 "
                         "s^2/Hz below the linewidth")
        lines.append(f"grid check: results change by {self.grid_change:.1e}"
                     " on half the points")
        return "\n".join(lines)


# --------------------------------------------------------------------
# the calculation
# --------------------------------------------------------------------

def _grid(comb, points, window, least=3.0):
    """(n, d2 on the grid, line spacing of the grid in Hz, m, T_w)."""
    TR = 1.0 / float(comb.fsr_hz)
    kappa = 2.0 * np.pi * float(comb.linewidth_hz)
    d2 = -2.0 * comb.d2_rad / kappa          # sqzcomb sign: anomalous < 0
    if isinstance(window, str):
        if window != "ring":
            raise ValueError("window must be a number of soliton widths or "
                             "'ring'")
        Tw = TR
    else:
        w = float(window) if window is not None else \
            20.0 * np.sqrt(comb.alpha)
        if not (np.isfinite(w) and w > 0):
            raise ValueError("window must be positive (in soliton widths)")
        Tw = min(w * comb.width, TR)
    m = TR / Tw
    n = int(points)
    if n < 32 or n % 2:
        raise ValueError("points must be an even number >= 32")
    per_width = n * comb.width / Tw
    if per_width < least:
        raise ValueError(
            f"the grid has only {per_width:.2g} points per soliton width; "
            "use more points or a shorter window")
    return n, d2 * m * m, 1.0 / Tw, m, Tw


def _kerr_soliton(n, F, alpha, d2w):
    from .raman import silica_response
    seed = soliton_seed(n, F, alpha, (d2w,))
    psi, v, _ = raman_steady_state(seed, F, alpha, (d2w,), 1.0,
                                   silica_response("bw", fraction=0.0),
                                   tol=1e-10)
    return psi


def _centroid_row(psi, F, alpha):
    """Linearized centroid (theta) of |psi - background|^2, as a row on
    the doubled mode vector (delta c, conj(delta c))."""
    n = psi.size
    rho = homogeneous_steady_states(F, alpha)[0]
    bg = F / (1.0 + 1j * (alpha - rho))
    u = psi - bg
    th = 2.0 * np.pi * np.arange(n) / n
    j0 = int(np.argmax(np.abs(u)))
    d = np.angle(np.exp(1j * (th - th[j0])))
    E = float(np.sum(np.abs(u) ** 2))
    d = d - float(np.sum(d * np.abs(u) ** 2)) / E
    # delta psi_j = sum_k delta c_k e^{i k theta_j}
    gc = n * np.fft.ifft(d * np.conj(u) / E)
    gy = np.fft.fft(d * u / E)
    return np.concatenate([gc, gy]), bg, u


def _raman_cov(c, phi2):
    n = c.size
    k = np.fft.fftfreq(n, d=1.0 / n).astype(int)
    Bm = np.empty((2 * n, n), dtype=complex)
    Bm[:n] = 1j * c[np.mod(k[:, None] - k[None, :], n)]
    Bm[n:] = -1j * np.conj(c[np.mod(k[:, None] + k[None, :], n)])
    return (Bm * phi2[None, :]) @ Bm.conj().T


def _zero_modes(M, c):
    """Right zero mode (slide, d/dtheta) and the left one normalized to it."""
    n = c.size
    k = np.fft.fftfreq(n, d=1.0 / n)
    v = np.concatenate([1j * k * c, np.conj(1j * k * c)])
    m2 = M.shape[0]
    Bd = np.zeros((m2 + 1, m2 + 1), dtype=complex)
    Bd[:m2, :m2] = M.conj().T
    Bd[:m2, m2] = v
    Bd[m2, :m2] = v.conj()
    rhs = np.zeros(m2 + 1, dtype=complex)
    rhs[m2] = 1.0
    x = np.linalg.solve(Bd, rhs)
    w = x[:m2]
    w = w / np.conj(np.vdot(w, v))
    return v, w, abs(x[m2])


def _shift_array(crossings, n, spacing, kappa):
    """Resonance shifts of single grid lines (units of kappa/2) from
    (offset_hz, shift_hz) pairs; each goes to the grid line nearest its
    offset."""
    if not crossings:
        return None
    out = np.zeros(n)
    k = np.fft.fftfreq(n, d=1.0 / n)
    for pair in crossings:
        off, sh = (float(x) for x in pair)
        if not (np.isfinite(off) and np.isfinite(sh)):
            raise ValueError("mode shifts must be finite (offset_hz, "
                             "shift_hz) pairs")
        j = int(np.argmin(np.abs(k * spacing - off)))
        if abs(k[j] * spacing - off) > 0.5 * spacing or j == 0:
            raise ValueError(f"offset {off:g} Hz is outside the grid or on "
                             "the pumped line")
        out[j] += 2.0 * (2.0 * np.pi * sh) / kappa
    return out


def _one(comb, temperatures, response, n, window, offsets_n, drag=True,
         least=3.0, crossings=None):
    """Everything on one grid, in normalized units; the soliton and its
    matrices are found once, then the Raman part is evaluated at each
    temperature (Dram and spectra are lists over the temperatures)."""
    n, d2w, spacing, m, Tw = _grid(comb, n, window, least)
    F, alpha = comb.pump, comb.alpha
    shifts = _shift_array(crossings, n, spacing,
                          2.0 * np.pi * float(comb.linewidth_hz))
    psi0 = _kerr_soliton(n, F, alpha, d2w)
    c0 = np.fft.fft(psi0) / n
    one = np.ones(n)
    # vacuum-only model: Kerr soliton, vacuum noise
    A0, B0 = _blocks_wrapped(c0, alpha, (d2w,), 0.0, one)
    M0 = np.block([[A0, B0], [np.conj(B0), np.conj(A0)]])
    g0row, _, _ = _centroid_row(psi0, F, alpha)
    v0, w0, _ = _zero_modes(M0, c0)
    gv0 = g0row @ v0
    Dvac0 = abs(gv0) ** 2 * float(np.vdot(w0, w0).real)
    if (response is None or float(response.fraction) == 0.0 or not drag) \
            and shifts is None:
        psi, drift, M, c = psi0, 0.0, M0, c0
    else:
        use = response if (response is not None and drag) else None
        if use is None:
            from .raman import silica_response
            use = silica_response("bw", fraction=0.0)
        psi, drift, _ = raman_steady_state(psi0, F, alpha, (d2w,), spacing,
                                           use, tol=1e-10, shifts=shifts)
        c = np.fft.fft(psi) / n
        K = raman_kernel(n, spacing, use)
        A, B = _blocks_wrapped(c, alpha, (d2w,), drift, K, shifts)
        M = np.block([[A, B], [np.conj(B), np.conj(A)]])
    grow, _, _ = _centroid_row(psi, F, alpha)
    k = np.fft.fftfreq(n, d=1.0 / n)
    v, w, _ = _zero_modes(M, c)
    gv = grow @ v
    Dvac = abs(gv) ** 2 * float(np.vdot(w, w).real)
    eye = np.eye(2 * n)
    rows = []
    for wn in offsets_n:
        y0 = np.linalg.solve((-1j * wn * eye - M0).T, g0row)
        y = np.linalg.solve((-1j * wn * eye - M).T, grow)
        rows.append((float(np.vdot(y0, y0).real), float(np.vdot(y, y).real),
                     y))
    Dram, spectra = [], []
    for T in temperatures:
        if response is None:
            SR = np.zeros((2 * n, 2 * n))
        else:
            phi2 = 2.0 * raman_noise_spectrum(
                response, 2 * np.pi * k * spacing, T)
            SR = _raman_cov(c, phi2)
        Dram.append(abs(gv) ** 2 * float((np.conj(w) @ SR @ w).real))
        spectra.append(np.array(
            [(a, b, float((y @ SR @ y.conj()).real)) for a, b, y in rows]
        ).reshape(-1, 3))
    rho = homogeneous_steady_states(F, alpha)[0]
    bg = F / (1.0 + 1j * (alpha - rho))
    return dict(n=n, d2w=d2w, spacing=spacing, m=m, Tw=Tw, psi=psi, c=c,
                drift=drift, M=M, Dvac0=Dvac0, Dvac=Dvac, Dram=Dram,
                spectra=spectra, bg=bg)


def _growth_rate(M, c):
    """Largest real part among the eigenvalues of M, the sliding zero
    mode removed."""
    ev = np.linalg.eigvals(M)
    j = int(np.argmin(np.abs(ev)))
    ev = np.delete(ev, j)
    return float(np.max(ev.real))


def _width_from_state(u, Tw):
    """Sech width from |u|^2: for sech^2(t / tau), int / peak = 2 tau."""
    I = np.abs(u) ** 2
    return float(np.sum(I) * (Tw / I.size) / (2.0 * np.max(I)))


def soliton_timing_noise(comb, offsets_hz=(), temperature=300.0,
                         response=None, points=1024, window=None,
                         check=True, drag=True, mode_shifts=()):
    """Timing noise of a soliton microcomb: vacuum and Raman parts.

    comb : a `SolitonComb`.
    offsets_hz : offset frequencies (Hz) at which to give the spectra.
    temperature : of the glass, kelvin; a list gives a list of results
        (the soliton is solved once).
    response : a `sqzcomb.raman.RamanResponse` (for a resonator, scaled
        to a measured shock time with `scaled_to_shock_time`), or None
        for no Raman effect (then only the vacuum part is computed).
    points, window : the grid (see the module docstring); window in
        soliton widths, or "ring".
    check : also solve on half the points and report the change, and
        check that the soliton is stable (on that smaller grid).
    drag : include the steady Raman drag (the self-frequency shift) in
        the soliton and its fluctuations (the full model). False keeps
        only the Raman noise around the plain Kerr soliton, as in the
        method checks of the paper (Supplement S5).
    mode_shifts : resonance shifts of single lines, as (offset_hz,
        shift_hz) pairs: for example an avoided mode crossing, which
        moves the resonances near it. Each goes to the grid line nearest
        its offset (with the default window one grid line stands for a
        few comb lines). The vacuum-only reference stays the plain
        model, without the shifts.

    Returns a `TimingNoise` (a list of them for a list of temperatures).
    """
    if not isinstance(comb, SolitonComb):
        raise TypeError("comb must be a SolitonComb")
    if response is not None and not isinstance(response, RamanResponse):
        raise TypeError("response must be a RamanResponse or None")
    many = np.ndim(temperature) > 0
    temps = [float(x) for x in np.atleast_1d(temperature)]
    if not temps or not all(np.isfinite(x) and x >= 0 for x in temps):
        raise ValueError("temperature must be finite and >= 0 (kelvin)")
    f = np.atleast_1d(np.asarray(offsets_hz, dtype=float))
    if f.size and not (np.all(np.isfinite(f)) and np.all(f > 0)):
        raise ValueError("offsets must be positive (Hz)")
    kappa = 2.0 * np.pi * float(comb.linewidth_hz)
    wn = 4.0 * np.pi * f / kappa
    r = _one(comb, temps, response, points, window, wn, drag,
             crossings=list(mode_shifts))

    def ratios(d, i):
        return (d["Dram"][i] / d["Dvac"], d["Dvac"] / d["Dvac0"],
                (d["Dvac"] + d["Dram"][i]) / d["Dvac0"])

    grid_change, growth = [float("nan")] * len(temps), float("nan")
    if check:
        h = _one(comb, temps, response, points // 2, window, [], drag,
                 least=1.5, crossings=list(mode_shifts))
        grid_change = [float(max(abs(a / b - 1.0) if b else abs(a)
                                 for a, b in zip(ratios(h, i), ratios(r, i))))
                       for i in range(len(temps))]
        growth = _growth_rate(h["M"], h["c"])
        if growth > 1e-6:
            raise ValueError(
                f"the soliton is unstable (growth rate {growth:.3g} in "
                "units of kappa/2): its noise is not a small fluctuation. "
                "Change the detuning or the pump")
        if max(grid_change) > 1e-3:
            warnings.warn(
                f"the results change by {max(grid_change):.2g} between "
                f"{points} and {points // 2} points; use more points",
                stacklevel=2)
    # numbers that do not depend on the temperature
    Tw, m = r["Tw"], r["m"]
    scale = conv = None
    if comb.g0_hz is not None:
        chi = 2.0 * (2.0 * np.pi * float(comb.g0_hz)) / kappa
        scale = 2.0 * (2.0 / kappa) * (Tw / (2.0 * np.pi)) ** 2 * chi * m
        # S_theta ~ D / omega_n^2, omega_n = 4 pi f / kappa
        conv = scale * kappa ** 2 / (16.0 * np.pi ** 2)
    shift = spectral_center(r["psi"], r["spacing"], r["bg"])
    # a state steady with the term d1 dpsi/dtheta moves at speed +d1
    # (theta of the grid per 2/kappa) when that term is absent; on the
    # ring that is a change of the round-trip rate
    rep = r["drift"] * (kappa / 2.0) / m / (2.0 * np.pi)
    u = r["psi"] - r["bg"]
    tau_s = _width_from_state(u, Tw)
    energy = None
    if comb.g0_hz is not None and comb.wavelength_m is not None:
        chi = 2.0 * (2.0 * np.pi * float(comb.g0_hz)) / kappa
        photons = float(np.sum(np.abs(np.fft.fft(u) / u.size) ** 2)) / chi / m
        energy = photons * _HBAR * 2.0 * np.pi * _C / float(comb.wavelength_m)
    if response is not None and float(response.fraction) > 0:
        tr = shock_time(response, comb.width)  # of the response, drag or not
    else:
        tr = 0.0
    out = []
    for i, T in enumerate(temps):
        R, V, tot = ratios(r, i)
        psd = None if scale is None else r["spectra"][i] * scale
        out.append(TimingNoise(
            offsets_hz=f,
            vacuum_only=None if psd is None else psd[:, 0],
            vacuum=None if psd is None else psd[:, 1],
            raman=None if psd is None else psd[:, 2],
            total=None if psd is None else psd[:, 1] + psd[:, 2],
            raman_to_vacuum=float(R), vacuum_change=float(V),
            total_over_vacuum_only=float(tot),
            low_offset_coefficient=None if conv is None else
            (r["Dvac"] + r["Dram"][i]) * conv,
            low_offset_coefficient_vacuum_only=None if conv is None else
            r["Dvac0"] * conv,
            temperature=T, shock_time=float(tr),
            law_ratio=float(noise_factor_from_shock_time(tr, T)
                            * comb.alpha / 2.0),
            frequency_shift_hz=float(shift),
            repetition_rate_shift_hz=float(rep), soliton_width=tau_s,
            energy_j=energy, grid_change=grid_change[i],
            largest_growth_rate=growth, points=int(points),
            window_s=float(Tw)))
    return out if many else out[0]


def phase_noise_dbc(timing_psd, carrier_hz):
    """Single-sideband phase noise L(f) in dBc/Hz of a carrier at
    carrier_hz derived from the pulse train, from the one-sided timing
    spectrum (s^2/Hz): 10 log10((2 pi f_c)^2 S_t / 2)."""
    S = np.asarray(timing_psd, dtype=float)
    fc = float(carrier_hz)
    if not (np.isfinite(fc) and fc > 0) or np.any(S <= 0):
        raise ValueError("the carrier and the spectrum must be positive")
    return 10.0 * np.log10((2.0 * np.pi * fc) ** 2 * S / 2.0)


def bao_vacuum_timing_psd(offsets_hz, energy_j, width_s, beta2_s2_per_m,
                          group_velocity_m_per_s, linewidth_hz, wavelength_m):
    """The vacuum-only timing spectrum of Eq. (1) of C. Bao et al.,
    "Quantum diffusion of microcavity solitons", Nat. Phys. 17, 462
    (2021) (arXiv:2003.06685), as printed there:

        S_t(omega) = hbar omega_0 kappa / (E omega^2) [ pi^2 tau^2 / 12
                     + |beta2|^2 v_g^2 / (3 tau^2 (omega^2 + kappa^2))
                     + omega |beta2| v_g / (omega^2 + kappa^2) ]

    with E the soliton energy, tau its sech width, kappa = 2 pi
    linewidth_hz and omega = 2 pi f. The paper does not say whether this
    is one- or two-sided; it agrees within a few percent with the
    two-sided spectrum of `soliton_timing_noise` (half its one-sided
    value) below the linewidth, which the tests check.
    """
    f = np.asarray(offsets_hz, dtype=float)
    for name, v in (("energy", energy_j), ("width", width_s),
                    ("group velocity", group_velocity_m_per_s),
                    ("linewidth", linewidth_hz),
                    ("wavelength", wavelength_m)):
        if not (np.isfinite(float(v)) and float(v) > 0):
            raise ValueError(f"{name} must be positive")
    if not np.all(f > 0):
        raise ValueError("offsets must be positive (Hz)")
    om = 2.0 * np.pi * f
    k = 2.0 * np.pi * float(linewidth_hz)
    tau = float(width_s)
    bv = abs(float(beta2_s2_per_m)) * float(group_velocity_m_per_s)
    w0 = 2.0 * np.pi * _C / float(wavelength_m)
    return _HBAR * w0 * k / (float(energy_j) * om ** 2) * (
        np.pi ** 2 * tau ** 2 / 12.0
        + bv ** 2 / (3.0 * tau ** 2 * (om ** 2 + k ** 2))
        + om * bv / (om ** 2 + k ** 2))


def shock_time_from_shift(comb, shift_hz, response, points=512,
                          window=None):
    """The shock time that a measured self-frequency shift implies.

    shift_hz : measured center of the soliton spectrum relative to the
        pump, Hz (negative: to the red).
    response : the response shape to use (its fraction is fitted).

    The fraction of the response is adjusted until the full model gives
    the measured shift at this comb's detuning; the shock time of the
    fitted response at the soliton's width is returned (seconds), with
    the fitted response. With `noise_factor_from_shock_time` this turns
    a measured shift into the size of the Raman noise.
    """
    from scipy.optimize import brentq
    if not isinstance(response, RamanResponse):
        raise TypeError("response must be a RamanResponse")
    target = float(shift_hz)
    if not (np.isfinite(target) and target < 0):
        raise ValueError("the self-frequency shift must be negative (to "
                         "the red), in Hz")
    n, d2w, spacing, m, Tw = _grid(comb, points, window)
    F, alpha = comb.pump, comb.alpha
    psi0 = _kerr_soliton(n, F, alpha, d2w)
    rho = homogeneous_steady_states(F, alpha)[0]
    bg = F / (1.0 + 1j * (alpha - rho))
    cache = {}

    def shift(fr):
        if fr not in cache:
            psi, _, _ = raman_steady_state(psi0, F, alpha, (d2w,), spacing,
                                           response.with_fraction(fr),
                                           tol=1e-10)
            cache[fr] = spectral_center(psi, spacing, bg)
        return cache[fr]

    hi = 0.05
    while shift(hi) > target:
        hi *= 2.0
        if hi >= 0.95:
            raise ValueError("this shift is larger than the response can "
                             "give with f_R < 1")
    fr = brentq(lambda x: shift(x) - target, 0.0, hi, xtol=1e-7)
    fitted = response.with_fraction(fr, f"fraction fitted to a shift of "
                                        f"{target:.4g} Hz")
    return shock_time(fitted, comb.width), fitted


# --------------------------------------------------------------------
# can this device hold a soliton? (new in 0.21)
# --------------------------------------------------------------------

@dataclasses.dataclass
class SolitonWindow:
    """Result of `soliton_window`. Powers in W, linewidths kappa / 2 pi
    in Hz."""

    least_power_w: float          # at the best coupling (see below)
    linewidth_range_hz: tuple     # allowed loaded linewidths, or None
    largest_linewidth_hz: float   # 2 delta_omega / sqrt(3), any power
    linewidth_hz: float           # the one you asked about, or None
    pump_squared: float           # f^2 at that linewidth
    pump_squared_needed: float    # 8 zeta_0 / pi^2 at that linewidth
    holds: bool                   # can that linewidth hold a soliton?
    fiber_power_w: float          # fiber power needed (absorbed reading)
    least_absorbed_share: float   # over the allowed range (fiber reading)
    absorbed: bool

    def summary(self):
        """A few lines in words."""
        what = "absorbed" if self.absorbed else "fiber"
        lines = [f"least {what} power that holds a soliton: "
                 f"{self.least_power_w * 1e3:.3g} mW"]
        if self.linewidth_range_hz is None:
            lines.append("no loaded linewidth can hold a soliton at this "
                         "power")
        else:
            lo, hi = self.linewidth_range_hz
            lines.append(f"allowed loaded linewidths: {lo / 1e6:.3g} to "
                         f"{hi / 1e6:.3g} MHz")
        if self.linewidth_hz is not None:
            lines.append(f"at {self.linewidth_hz / 1e6:.3g} MHz: f^2 = "
                         f"{self.pump_squared:.3g}, needs more than "
                         f"{self.pump_squared_needed:.3g}; "
                         + ("a soliton can exist" if self.holds
                            else "no soliton can exist"))
        return "\n".join(lines)


def soliton_window(intrinsic_linewidth_hz, detuning_hz, g0_hz, wavelength_m,
                   pump_power_w, linewidth_hz=None, absorbed=False):
    """Which loaded linewidths can hold a soliton at a given pump power
    and detuning, in laboratory units (new in 0.21).

    In the standard model a soliton exists only for
    sqrt(3) < zeta_0 < pi^2 f^2 / 8 (Herr et al., Nat. Photonics 8, 145
    (2014)), with zeta_0 = 2 delta_omega / kappa and
    f^2 = 8 g kappa_ex P / (kappa^3 hbar omega_0), where kappa = kappa_0
    + kappa_ex is the loaded linewidth (intrinsic plus coupling part),
    g the Kerr shift per photon and P the pump power in the coupling
    fiber or waveguide. A paper often states a linewidth, a detuning and
    a power that cannot all be true; this finds out.

    intrinsic_linewidth_hz : kappa_0 / 2 pi (from the intrinsic Q:
        frequency / Q).
    detuning_hz : delta_omega / 2 pi.
    g0_hz : g / 2 pi (`sqzcomb.physical.kerr_shift_from_gamma` or
        `kerr_shift_from_n2`).
    pump_power_w : P.
    linewidth_hz : optionally a loaded linewidth kappa / 2 pi to test.
    absorbed : read pump_power_w as the power absorbed by the resonator,
        P 4 kappa_0 kappa_ex / kappa^2, instead of the power in the
        fiber.

    Exact results of the two inequalities: the least fiber power is
    8 delta_omega hbar omega_0 kappa_0 / (pi^2 g), reached at critical
    coupling (kappa = 2 kappa_0); the same number is the least absorbed
    power at every coupling. The allowed range lies between the two
    roots of kappa_ex / kappa^2 = 2 delta_omega hbar omega_0 / (pi^2 g
    P), capped at 2 delta_omega / sqrt(3). In the absorbed reading
    every linewidth from kappa_0 to that cap is allowed once the power
    is enough, and `fiber_power_w` gives the fiber power the asked
    linewidth then needs.

    Supplement S9 of the paper (see the module docstring) applies this
    to the comb of Jeong et al., Optica 7, 1108 (2020); the tests
    reproduce its numbers (33 mW at least; 2.56 to 6.36 MHz allowed;
    75 mW for 16 MHz; f^2 = 1.24 against 5.94 needed; about 235 mW in
    the fiber in the absorbed reading; at least 82 % absorbed).
    """
    vals = (("intrinsic linewidth", intrinsic_linewidth_hz),
            ("detuning", detuning_hz), ("g0", g0_hz),
            ("wavelength", wavelength_m), ("pump power", pump_power_w))
    for name, v in vals:
        if not (np.isfinite(float(v)) and float(v) > 0):
            raise ValueError(f"{name} must be positive")
    k0 = 2.0 * np.pi * float(intrinsic_linewidth_hz)
    dw = 2.0 * np.pi * float(detuning_hz)
    g = 2.0 * np.pi * float(g0_hz)
    hw = _HBAR * 2.0 * np.pi * _C / float(wavelength_m)
    P = float(pump_power_w)
    least = 8.0 * dw * hw * k0 / (np.pi ** 2 * g)
    cap = 2.0 * dw / np.sqrt(3.0)
    rng = None
    share = None
    if P >= least and cap > k0:
        if absorbed:
            rng = (k0, cap)
        else:
            A = 2.0 * dw * hw / (np.pi ** 2 * g * P)
            root = np.sqrt(max(1.0 - 4.0 * A * k0, 0.0))
            lo, hi = (1.0 - root) / (2.0 * A), (1.0 + root) / (2.0 * A)
            if lo < cap:
                rng = (lo, min(hi, cap))
                share = float(min(4.0 * k0 * (k - k0) / k ** 2
                                  for k in rng))
    f2 = need = holds = fiber = None
    k_hz = None
    if linewidth_hz is not None:
        k_hz = float(linewidth_hz)
        k = 2.0 * np.pi * k_hz
        if not (np.isfinite(k) and k > k0):
            raise ValueError("the loaded linewidth must exceed the intrinsic "
                             "one")
        kex = k - k0
        Pf = P * k ** 2 / (4.0 * k0 * kex) if absorbed else P
        f2 = float(8.0 * g * kex * Pf / (k ** 3 * hw))
        zeta = 2.0 * dw / k
        need = float(8.0 * zeta / np.pi ** 2)
        holds = bool(zeta > np.sqrt(3.0) and f2 > need)
        fiber = float(Pf) if absorbed else None
    return SolitonWindow(
        least_power_w=float(least),
        linewidth_range_hz=None if rng is None else
        (float(rng[0] / (2 * np.pi)), float(rng[1] / (2 * np.pi))),
        largest_linewidth_hz=float(cap / (2 * np.pi)), linewidth_hz=k_hz,
        pump_squared=f2, pump_squared_needed=need, holds=holds,
        fiber_power_w=fiber, least_absorbed_share=share,
        absorbed=bool(absorbed))


# --------------------------------------------------------------------
# the self-frequency shift in closed form (new in 0.21)
# --------------------------------------------------------------------

def raman_shift_estimate(comb, shock_time_s):
    """The Raman self-frequency shift of the soliton, in closed form
    (new in 0.21):

        Omega = 8 tau_R D2 / (15 kappa D1^2 tau_s^4)

    (Karpov et al., Phys. Rev. Lett. 116, 103902 (2016); Yi et al.,
    Opt. Lett. 41, 3419 (2016)), with D1 = 2 pi FSR. Returned in Hz as
    the move of the spectral center, negative (to the red), the sign of
    `TimingNoise.frequency_shift_hz`. A wavelength shift is
    lambda^2 |shift| / c.

    This is the first-order (shock-term) estimate: it neglects the
    shift's own effect on the soliton, dispersive-wave recoil and mode
    crossings. `soliton_timing_noise` and `shock_time_from_shift` use
    the full response instead; the tests compare the two.
    """
    tr = float(shock_time_s)
    if not (np.isfinite(tr) and tr >= 0):
        raise ValueError("the shock time must be finite and >= 0 (seconds)")
    if not isinstance(comb, SolitonComb):
        raise TypeError("comb must be a SolitonComb")
    kappa = 2.0 * np.pi * float(comb.linewidth_hz)
    D1 = 2.0 * np.pi * float(comb.fsr_hz)
    om = 8.0 * tr * comb.d2_rad / (15.0 * kappa * D1 ** 2 * comb.width ** 4)
    return float(-om / (2.0 * np.pi))


def shock_time_from_shift_estimate(comb, shift_hz):
    """The shock time that a measured self-frequency shift implies, from
    the closed form of `raman_shift_estimate` (new in 0.21). shift_hz is
    the move of the spectral center (negative, to the red). A quick
    alternative to the full-model fit `shock_time_from_shift`, which
    also takes the shape of the response into account."""
    s = float(shift_hz)
    if not (np.isfinite(s) and s < 0):
        raise ValueError("the self-frequency shift must be negative (to "
                         "the red), in Hz")
    return float(s / raman_shift_estimate(comb, 1.0))


# --------------------------------------------------------------------
# a detuning scan, and how well it can tell the models apart (new in 0.21)
# --------------------------------------------------------------------

@dataclasses.dataclass
class DetuningScan:
    """Result of `detuning_scan`; one entry per detuning."""

    detunings_hz: np.ndarray
    soliton_widths_s: np.ndarray       # from D2 and the detuning
    total_over_vacuum_only: np.ndarray  # at low offset
    raman_to_vacuum: np.ndarray
    vacuum_only_coefficient: np.ndarray  # C in C / f^2 (s^2 Hz), or None
    total_coefficient: np.ndarray       # same for the full model, or None
    shock_time_s: float


def detuning_scan(comb, detunings_hz, shock_time_s, shape=None,
                  temperature=300.0, points=1024, window=None, check=True):
    """The full model at several detunings of one device (new in 0.21).

    A scan of the detuning is the cleanest test of the Raman noise: the
    vacuum part and the Raman part grow differently with it, and the
    ratio of the two does not depend on the calibration of the timing
    measurement. For each detuning the device keeps its D2, linewidth
    and FSR, so the soliton width follows from tau_s^2 = D2 / (2
    delta_omega D1^2); the pump keeps the same ratio to the least power
    that holds the soliton (or, if the comb was given a pump power in
    watts, the same power). The Raman response is `shape` (by default
    the HC model of silica) scaled to `shock_time_s` at each soliton
    width, as in Section S14 of the paper (see the module docstring).

    Returns a `DetuningScan`; the absolute coefficients need g0_hz on
    the comb. Pair the ratios with `scan_rejection_chance` to plan the
    measurement. Each detuning costs one `soliton_timing_noise` run.
    """
    if not isinstance(comb, SolitonComb):
        raise TypeError("comb must be a SolitonComb")
    det = np.atleast_1d(np.asarray(detunings_hz, dtype=float))
    if det.size == 0 or not np.all(np.isfinite(det) & (det > 0)):
        raise ValueError("detunings must be positive (Hz)")
    shape = silica_response("hc") if shape is None else shape
    if not isinstance(shape, RamanResponse):
        raise TypeError("shape must be a RamanResponse")
    d2_hz = comb.d2_rad / (2.0 * np.pi)
    widths, tot, R, cv, ct = [], [], [], [], []
    for d in det:
        c = dataclasses.replace(comb, detuning_hz=float(d), d2_hz=d2_hz,
                                soliton_width_s=None)
        r = scaled_to_shock_time(shape, shock_time_s, c.width)
        t = soliton_timing_noise(c, response=r, temperature=temperature,
                                 points=points, window=window, check=check)
        widths.append(c.width)
        tot.append(t.total_over_vacuum_only)
        R.append(t.raman_to_vacuum)
        cv.append(t.low_offset_coefficient_vacuum_only)
        ct.append(t.low_offset_coefficient)
    have = comb.g0_hz is not None
    return DetuningScan(
        detunings_hz=det, soliton_widths_s=np.array(widths),
        total_over_vacuum_only=np.array(tot), raman_to_vacuum=np.array(R),
        vacuum_only_coefficient=np.array(cv) if have else None,
        total_coefficient=np.array(ct) if have else None,
        shock_time_s=float(shock_time_s))


@dataclasses.dataclass
class ScanTest:
    """Result of `scan_rejection_chance`."""

    chance: float              # exact chance to reject the wrong model
    noncentrality: float       # chi-squared of the noise-free readings
    degrees_of_freedom: int
    threshold: float           # chi-squared value for rejection
    simulated: float           # Monte Carlo estimate, or None
    simulations: int


def scan_rejection_chance(ratios, relative_error, level=0.01,
                          simulations=0, seed=None):
    """How likely a scan is to reject the wrong model (new in 0.21).

    ratios : the full model over the vacuum-only model at each reading
        (for example `DetuningScan.total_over_vacuum_only`).
    relative_error : the relative error of each reading (one number for
        all, or one per reading); a reading is the logarithm of the
        low-offset timing spectrum, with a Gaussian error of this size.
    level : the p-value below which a model is rejected.
    simulations : if > 0, also estimate the chance by drawing this many
        data sets (a check of the exact value).

    Each model is fitted with one free overall scale, so any
    calibration factor of the timing measurement drops out, and judged
    by the chi-squared of the fit. Fitting one model to data from the
    other then gives a noncentral chi-squared with n - 1 degrees of
    freedom and noncentrality lambda = sum w (d - mean_w d)^2, with
    d = ln(ratio) and w = 1 / error^2, the same whichever model is true.
    The returned chance is exact for these assumptions (independent
    Gaussian errors in the logarithm). Section S14 of the paper finds by
    simulation, for device B, lambda = 51 to 53 and 100 % with five
    readings and 10 % error, 64 to 67 % with 20 % error, and 84 to 96 %
    with seven readings and 20 % error; the tests check these.
    """
    from scipy.stats import chi2, ncx2
    r = np.atleast_1d(np.asarray(ratios, dtype=float))
    if r.size < 2 or not np.all(np.isfinite(r) & (r > 0)):
        raise ValueError("give at least two positive ratios")
    e = np.broadcast_to(np.asarray(relative_error, dtype=float), r.shape)
    if not np.all(np.isfinite(e) & (e > 0)):
        raise ValueError("the relative error must be positive")
    a = float(level)
    if not 0.0 < a < 1.0:
        raise ValueError("level must lie in (0, 1)")
    w = 1.0 / e ** 2
    d = np.log(r)
    lam = float(np.sum(w * (d - np.sum(w * d) / np.sum(w)) ** 2))
    df = r.size - 1
    thr = float(chi2.isf(a, df))
    chance = float(ncx2.sf(thr, df, lam)) if lam > 0 else a
    sim = None
    n = int(simulations)
    if n > 0:
        rng = np.random.default_rng(seed)
        y = d + e * rng.standard_normal((n, r.size))
        off = (y * w).sum(axis=1) / w.sum()
        c2 = (w * (y - off[:, None]) ** 2).sum(axis=1)
        sim = float(np.mean(c2 > thr))
    return ScanTest(chance=chance, noncentrality=lam, degrees_of_freedom=df,
                    threshold=thr, simulated=sim, simulations=max(n, 0))
