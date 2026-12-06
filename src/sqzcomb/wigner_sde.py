"""Quantum noise of a whole comb beyond linearization: the truncated
Wigner method for the Lugiato-Lefever equation (new in 0.22).

The rest of the package follows small Gaussian fluctuations around a
classical state (linearization), or solves the exact master equation
for one or two modes. This module samples the Wigner function of every
mode of the ring at once, without linearizing, by the truncated Wigner
method (for the Kerr comb: Y. K. Chembo, Phys. Rev. A 93, 033820
(2016); in general: C. W. Gardiner and P. Zoller, Quantum Noise,
Springer). Each trajectory obeys the LLE of `lle_evolve` with

* every mode started from its vacuum Wigner noise (half a photon on
  average) around the given field,
* the vacuum noise of its loss added at every step (the input noise of
  a mode with amplitude decay 1), and
* the Kerr phase taken as |psi|^2 - n eps instead of |psi|^2, the
  correction that turns the classical Kerr term into the symmetric
  ordering of the multimode Kerr Hamiltonian (n modes, eps per photon;
  it is a uniform shift of the detuning by n eps).

eps = 2 g0 / kappa is the normalized Kerr shift of one photon, the
factor between |psi|^2 and the photon number (`physical.py`: N =
|psi|^2 / eps). Averages over trajectories are symmetrically ordered
moments: <a^dag a> = E|alpha|^2 - 1/2 for each mode.

The method drops the third-order derivatives of the Wigner equation, so
it is exact for the linear part and accurate when every mode that
matters holds many photons compared with one; it is not a replacement
for `master` when single photons matter (a negative Wigner function
cannot be sampled). The tests check it in both directions: as eps
shrinks, its covariances approach `intracavity_covariance` of the
linearized comb; for one driven mode with a few photons, its moments
are compared with the exact master equation, and the error is shown to
fall with eps. The statistical error of every average is that of
n_traj independent samples (`stderr` in `tw_mode_moments`).

Integrator: the split step of `lle_evolve` (exact Kerr phase, exact
linear-plus-pump step), with the noise of the linear step drawn exactly
for a mode damped at rate 1 over the step.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from .lle import _linear_symbol, pump_spectrum

__all__ = ["truncated_wigner", "WignerSamples", "tw_mode_moments"]


@dataclasses.dataclass
class WignerSamples:
    """Result of `truncated_wigner`.

    psi : (n_traj, n) complex fields at t_end, normalized units.
    eps : the normalized Kerr shift of one photon.
    t_end : the time reached.
    """

    psi: np.ndarray
    eps: float
    t_end: float

    def mode_amplitudes(self):
        """(n_traj, n) Wigner samples alpha_k of the mode amplitudes, in
        photon units, in FFT order of the mode numbers (k = 0, 1, ...,
        -1)."""
        n = self.psi.shape[1]
        return np.fft.fft(self.psi, axis=1) / (n * math.sqrt(self.eps))


def truncated_wigner(psi0, F, alpha, eps, dispersion=(0.0,),
                     t_end=20.0, dt=0.01, n_traj=1000, seed=0,
                     d1=0.0) -> WignerSamples:
    """Sample the Wigner function of the comb at t_end (module
    docstring).

    psi0 : complex field over the ring (normalized units), the classical
        state to start from; vacuum noise is added to it.
    F, alpha, dispersion, d1 : as in `lle_evolve` (a constant or
        profile pump; a callable F(t) is not taken here).
    eps : 2 g0 / kappa, the normalized Kerr shift of one photon (> 0).
    t_end, dt : time to evolve (in units of 2 / kappa) and the step.
    n_traj : number of trajectories, evolved together.
    seed : seed of the random numbers.

    Returns a `WignerSamples`.
    """
    psi0 = np.asarray(psi0, dtype=complex).ravel()
    n = psi0.size
    eps = float(eps)
    if not (np.isfinite(eps) and eps > 0.0):
        raise ValueError("eps must be finite and > 0")
    if callable(F):
        raise ValueError("truncated_wigner takes a constant pump or a "
                         "pump profile, not F(t)")
    t_end = float(t_end)
    dt = float(dt)
    if not (np.isfinite(dt) and dt > 0.0):
        raise ValueError("dt must be finite and positive")
    if not (np.isfinite(t_end) and t_end >= 0.0):
        raise ValueError("t_end must be finite and >= 0")
    if isinstance(n_traj, bool) or not isinstance(n_traj,
                                                  (int, np.integer)) \
            or n_traj < 2:
        raise ValueError("n_traj must be a whole number >= 2")
    steps = int(round(t_end / dt))
    if abs(steps * dt - t_end) > 1e-9 * max(t_end, 1e-300):
        steps = int(math.ceil(t_end / dt))
        dt = t_end / steps if steps else dt
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(n, d=1.0 / n)
    L = _linear_symbol(alpha, dispersion, k, d1)
    eL = np.exp(L * dt)
    with np.errstate(divide="ignore", invalid="ignore"):
        pump_prop = np.where(np.abs(L) > 1e-14, (eL - 1.0) / L, dt)
    Fk = pump_spectrum(F, n)
    # noise in FFT units (pk = n psi_k): psi_k = sqrt(eps) alpha_k
    scale = n * math.sqrt(eps)

    def cnoise(var):
        # complex Gaussian with E|z|^2 = var
        s = math.sqrt(var / 2.0)
        return s * (rng.standard_normal((n_traj, n))
                    + 1j * rng.standard_normal((n_traj, n)))

    pk = np.fft.fft(psi0)[None, :] + scale * cnoise(0.5)
    psi = np.fft.ifft(pk, axis=1)
    # exact variance of the loss noise over one step for amplitude
    # decay 1: (1 - e^(-2 dt)) / 2 per unit of E|dN|^2 / dt = 1
    nvar = 0.5 * (1.0 - math.exp(-2.0 * dt))
    shift = n * eps
    for _ in range(steps):
        psi = psi * np.exp(1j * (np.abs(psi) ** 2 - shift) * (0.5 * dt))
        pk = np.fft.fft(psi, axis=1)
        pk = eL * pk + pump_prop * Fk + scale * cnoise(nvar)
        psi = np.fft.ifft(pk, axis=1)
        psi = psi * np.exp(1j * (np.abs(psi) ** 2 - shift) * (0.5 * dt))
    return WignerSamples(psi=psi, eps=eps, t_end=steps * dt)


def tw_mode_moments(samples: WignerSamples, k: int, k2: int | None = None):
    """Moments of modes k (and k2) from truncated-Wigner samples, with
    their standard errors.

    Returns a dict: mean (<a_k>), n (<a_k^dag a_k>, from E|alpha_k|^2 -
    1/2), and, with k2, aa (<a_k a_k2>) and ada (<a_k^dag a_k2>, k2 != k)
    of the fluctuations about the means; each with `_stderr`.
    """
    A = samples.mode_amplitudes()
    n = A.shape[1]
    kk = np.fft.fftfreq(n, d=1.0 / n).astype(int)

    def col(m):
        idx = np.flatnonzero(kk == int(m))
        if idx.size != 1:
            raise ValueError(f"mode {m} is not on the grid")
        return A[:, idx[0]]

    a = col(k)
    m = A.shape[0]
    out = {"mean": complex(a.mean()),
           "mean_stderr": float(a.std(ddof=1) / math.sqrt(m))}
    v = np.abs(a) ** 2
    out["n"] = float(v.mean() - 0.5)
    out["n_stderr"] = float(v.std(ddof=1) / math.sqrt(m))
    if k2 is not None:
        b = col(k2)
        da, db = a - a.mean(), b - b.mean()
        aa = da * db
        out["aa"] = complex(aa.mean())
        out["aa_stderr"] = float(np.abs(aa - aa.mean()).std(ddof=1)
                                 / math.sqrt(m))
        if int(k2) != int(k):
            ada = np.conj(da) * db
            out["ada"] = complex(ada.mean())
            out["ada_stderr"] = float(np.abs(ada - ada.mean()).std(ddof=1)
                                      / math.sqrt(m))
    return out
