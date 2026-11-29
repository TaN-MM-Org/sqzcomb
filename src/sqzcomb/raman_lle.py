"""The Lugiato-Lefever equation with the delayed Raman response, its
noise, and what that noise does to squeezing (new in 0.20).

With a Raman response (`sqzcomb.raman`) the Kerr term of the equation
of `sqzcomb.lle` becomes

    i [ (1 - f_R) |psi|^2 + f_R (h * |psi|^2) ] psi,

where h * |psi|^2 is the response to the intensity at earlier times. On
the ring grid a line k above the pump sits at Omega_k = 2 pi k s (s the
spacing of the grid's lines in Hz: the free spectral range on the whole
ring), and the delayed part multiplies the k-th Fourier component of
|psi|^2 by H(Omega_k). Its sign is fixed by causality: in the ring's
frame light ahead of a point (larger theta) passed the glass earlier, so
the drag pushes a soliton's spectrum to negative k (lower optical
frequency), which the tests check.

A soliton under this drag does not sit still: its spectrum shifts, so
its speed around the ring changes. `raman_steady_state` solves for the
soliton together with that speed (the term d1 dpsi/dtheta of
`sqzcomb.lle`, now an unknown), with the soliton's position held fixed,
by Newton's method. The equations are bordered by the position
condition, so they stay well posed although a free soliton can slide.

The noise. The vibrations of the glass add a random phase rate xi(theta,
t) to the equation, i psi xi, real, white in slow time, with spectrum
2 Phi(Omega_k) (`sqzcomb.raman.raman_noise_spectrum`) on line k. In the
doubled basis of `sqzcomb.linearize` (photon-amplitude units, vacuum
covariance = identity) its covariance is

    Sigma = B diag(2 Phi_q) B^dag,   B[k, q] = i c_{k - q},
                                     B[n + k, q] = -i conj(c_{k + q}),

with c_k the Fourier components of psi (psi units: the Kerr coefficient
cancels, because the noise multiplies the field). `raman_noise_covariance`
builds it, and `raman_output_variance` adds it to the quantum noise of
an output quadrature.

What the tests hold this module to: with f_R = 0 the Jacobian is the
package's own (`fluctuation_matrix`, and the Newton Jacobian on the
wrapped grid) exactly; the Newton steady state keeps its shape under
`raman_lle_evolve`, which integrates the same equation in time,
and the drift speed it finds is the speed at which the evolved soliton
moves; the speed matches the group velocity of the shifted spectrum,
D2 times the shift (within 2 %); the Jacobian matches central
differences of the equation; a Raman noise with Phi only at Omega = 0
gives exactly the classical resonance-noise result of
`sqzcomb.technical`; and the noise carried to the output, integrated
over frequency, equals the solution of the Lyapunov equation.
"""
from __future__ import annotations

import numpy as np

from .lle import _linear_symbol, pump_spectrum
from .linearize import (_check_mode_numbers, _grid_components,
                        fluctuation_matrix)
from .raman import RamanResponse, raman_noise_spectrum
from .spectra import (_check_eta_port, _check_finite, _check_modes,
                      _check_spectra_stability, _quadrature_u,
                      _resolvent, _variance_at)

__all__ = ["raman_kernel", "raman_lle_evolve", "raman_steady_state",
           "raman_fluctuation_matrix", "raman_noise_covariance",
           "raman_output_variance", "spectral_center"]


def _check_response(response):
    if not isinstance(response, RamanResponse):
        raise TypeError("response must be a sqzcomb.raman.RamanResponse "
                        "(for example silica_response('hc'))")
    return response


def _check_spacing(spacing_hz):
    s = float(spacing_hz)
    if not (np.isfinite(s) and s > 0):
        raise ValueError("the line spacing must be positive (Hz): the "
                         "free spectral range for a grid over the whole "
                         "ring")
    return s


def raman_kernel(n, spacing_hz, response):
    """(1 - f_R) + f_R H(Omega_k) on the n-point grid, FFT order, with
    Omega_k = 2 pi k spacing_hz (real on the unpaired last line of an
    even grid)."""
    _check_response(response)
    n = int(n)
    k = np.fft.fftfreq(n, d=1.0 / n)
    K = response.kernel(2.0 * np.pi * k * _check_spacing(spacing_hz))
    if n % 2 == 0:
        # the last line of an even grid (k = -n/2) has no partner at +n/2,
        # so a real intensity would get an imaginary response there; keep
        # its real part, which keeps the delayed intensity real
        K[n // 2] = K[n // 2].real
    return K


def _kerr_intensity(psi, K):
    """(1 - f_R)|psi|^2 + f_R h * |psi|^2 on the grid (real)."""
    return np.fft.ifft(np.fft.fft(np.abs(psi) ** 2) * K).real


def raman_lle_evolve(psi0, F, alpha, dispersion, spacing_hz, response,
                     t_end=50.0, dt=0.01, d1=0.0, shifts=None):
    """Evolve the LLE with the delayed response from psi0 to t_end.

    Same split-step as `sqzcomb.lle.lle_evolve`. The nonlinear step is
    still exact: it only turns the phase, so |psi|^2, and with it the
    delayed intensity, does not change during the step.

    shifts : optional array (grid length, FFT order) of resonance shifts
        of single lines in units of kappa/2 (positive: the resonance
        moves up), for example an avoided mode crossing.
    """
    t_end, dt = float(t_end), float(dt)
    if not (np.isfinite(dt) and dt > 0.0):
        raise ValueError("dt must be finite and positive")
    if not (np.isfinite(t_end) and t_end >= 0.0):
        raise ValueError("t_end must be finite and >= 0")
    steps = max(int(np.ceil(t_end / dt - 1e-9)), 0)
    if steps:
        dt = t_end / steps
    psi = np.asarray(psi0, dtype=complex).copy()
    n = psi.size
    K = raman_kernel(n, spacing_hz, response)
    k = np.fft.fftfreq(n, d=1.0 / n)
    L = _symbol(alpha, dispersion, k, d1, _check_shifts(shifts, n))
    eL = np.exp(L * dt)
    with np.errstate(divide="ignore", invalid="ignore"):
        prop = np.where(np.abs(L) > 1e-14, (eL - 1.0) / L, dt)
    Fk = pump_spectrum(F, n)
    for _ in range(steps):
        psi *= np.exp(1j * _kerr_intensity(psi, K) * (0.5 * dt))
        pk = eL * np.fft.fft(psi) + prop * Fk
        psi = np.fft.ifft(pk)
        psi *= np.exp(1j * _kerr_intensity(psi, K) * (0.5 * dt))
    return psi


def _symbol(alpha, dispersion, k, d1, shifts):
    """The linear part, with optional shifts of single resonances
    (normalized units of kappa/2, positive: the resonance moves up)."""
    L = _linear_symbol(alpha, dispersion, k, d1)
    if shifts is not None:
        L = L - 1j * np.asarray(shifts, dtype=float)
    return L


def _check_shifts(shifts, n):
    if shifts is None:
        return None
    a = np.asarray(shifts, dtype=float)
    if a.shape != (n,) or not np.all(np.isfinite(a)):
        raise ValueError("shifts must be a finite array with one value per "
                         "grid line (FFT order)")
    return a


def _residual(c, F, alpha, dispersion, d1, K, shifts=None):
    n = c.size
    k = np.fft.fftfreq(n, d=1.0 / n)
    psi = np.fft.ifft(c * n)
    R = _symbol(alpha, dispersion, k, d1, shifts) * c \
        + np.fft.fft(1j * _kerr_intensity(psi, K) * psi) / n
    R = R + pump_spectrum(F, n) / n
    return R


def _blocks_wrapped(c, alpha, dispersion, d1, K, shifts=None):
    """Doubled-basis blocks (A, B) of the linearized equation on the whole
    grid, transfers wrapped modulo n (the exact Jacobian of the discrete
    equation)."""
    n = c.size
    psi = np.fft.ifft(c * n)
    N = _kerr_intensity(psi, K)
    # circulant of the response on the grid
    Cg = np.fft.ifft(K[:, None] * np.fft.fft(np.eye(n), axis=0), axis=0)
    Pg = 1j * np.diag(N) + 1j * (psi[:, None] * Cg * np.conj(psi)[None, :])
    Qg = 1j * (psi[:, None] * Cg * psi[None, :])
    # to the mode basis: c = fft(psi)/n, psi = n ifft(c)
    A = np.fft.ifft(np.fft.fft(Pg, axis=0), axis=1)
    B = np.fft.fft(np.fft.fft(Qg, axis=0), axis=1) / n
    k = np.fft.fftfreq(n, d=1.0 / n)
    A[np.diag_indices(n)] += _symbol(alpha, dispersion, k, d1, shifts)
    return A, B


def raman_steady_state(psi0, F, alpha, dispersion, spacing_hz, response,
                       tol=1e-10, maxiter=60, steps=8, d1=0.0, shifts=None):
    """Soliton (or any localized state) of the LLE with the delayed
    Raman response, and the speed at which it drifts.

    psi0 : a starting field on the theta grid, for example a converged
        Kerr soliton from `newton_state` or `soliton_seed`.
    spacing_hz : spacing of the grid's lines (the FSR on the whole ring).
    response : a `RamanResponse`; its fraction is reached in `steps`
        equal steps from 0, each solved from the previous one.
    d1 : starting guess of the drift speed (0 is fine).
    shifts : optional resonance shifts of single lines, as in
        `raman_lle_evolve`.

    Returns (psi, drift, info). drift is the d1 of the frame in which
    the state is steady (normalized units of `sqzcomb.lle`: theta per
    2/kappa). info holds the residual (max over the grid) and the
    Newton iterations of the last step. Raises RuntimeError if Newton
    does not converge; nothing unconverged is returned.
    """
    _check_response(response)
    _check_spacing(spacing_hz)
    c = np.fft.fft(np.asarray(psi0, dtype=complex)) / np.size(psi0)
    n = c.size
    shifts = _check_shifts(shifts, n)
    k = np.fft.fftfreq(n, d=1.0 / n)
    v = float(d1)
    fr = float(response.fraction)
    nsteps = max(int(steps), 1) if fr > 0 else 1
    its = 0
    res = np.inf
    for f in np.linspace(0.0, fr, nsteps + 1)[1:] if fr > 0 else [0.0]:
        K = raman_kernel(n, spacing_hz, response.with_fraction(f))
        for its in range(int(maxiter)):
            R = _residual(c, F, alpha, dispersion, v, K, shifts)
            res = float(np.max(np.abs(np.fft.ifft(R * n))))
            if res < tol:
                break
            A, B = _blocks_wrapped(c, alpha, dispersion, v, K, shifts)
            t = 1j * k * c          # d/dtheta of the state: the slide
            J = np.zeros((2 * n + 1, 2 * n + 1))
            J[:n, :n] = (A + B).real
            J[:n, n:2 * n] = -(A - B).imag
            J[n:2 * n, :n] = (A + B).imag
            J[n:2 * n, n:2 * n] = (A - B).real
            J[:n, 2 * n] = t.real
            J[n:2 * n, 2 * n] = t.imag
            J[2 * n, :n] = t.real     # no slide: the position is held
            J[2 * n, n:2 * n] = t.imag
            rhs = -np.concatenate([R.real, R.imag, [0.0]])
            x = np.linalg.solve(J, rhs)
            c = c + x[:n] + 1j * x[n:2 * n]
            v += float(x[2 * n])
        else:
            raise RuntimeError(
                f"Newton did not converge at f_R = {f:.4g} (residual "
                f"{res:.3e} after {maxiter} iterations); no state is "
                "returned. Start from a converged Kerr soliton, or use "
                "more steps")
    return np.fft.ifft(c * n), v, {"residual": res, "iterations": its}


def raman_fluctuation_matrix(psi_s, alpha, dispersion, spacing_hz, response,
                             modes=None, d1=0.0, wrap=False):
    """Doubled-basis drift matrix around psi_s with the delayed response.

    Same layout and conventions as `sqzcomb.fluctuation_matrix` (which it
    equals for f_R = 0): returns (M, modes). d1 is the drift speed from
    `raman_steady_state` (the frame in which the state is steady).
    wrap=True takes mode transfers modulo the grid (the exact Jacobian
    of the discrete equation, as Newton uses); the default drops
    transfers that leave the grid, as `fluctuation_matrix` does.

    The Raman part is not anti-Hermitian: the glass exchanges energy
    with the light (Raman gain). The quantum noise that goes with that
    exchange is `raman_noise_covariance`; use `raman_output_variance`,
    which includes both, rather than the vacuum-only functions of
    `sqzcomb.spectra` (those check that M only damps, and refuse it).
    """
    _check_response(response)
    psi_s = np.asarray(psi_s, dtype=complex)
    n = psi_s.size
    kgrid = np.fft.fftfreq(n, d=1.0 / n).astype(int)
    if modes is None:
        modes = kgrid.copy()
    modes = _check_mode_numbers(modes)
    # the Kerr part is the package's own matrix, so f_R = 0 gives it
    # exactly; the delayed part is added as the change K - 1
    if wrap:
        from .soliton import _jacobian
        full = _jacobian(psi_s, alpha, dispersion, d1)
        idx = np.mod(modes, n)
        sel = np.concatenate([idx, n + idx])
        M0 = full[np.ix_(sel, sel)]
    else:
        M0, _ = fluctuation_matrix(psi_s, alpha, dispersion, modes, d1)
    dK = raman_kernel(n, spacing_hz, response) - 1.0
    if not np.any(dK):
        return M0, modes
    c = np.fft.fft(psi_s) / n
    cconj = np.fft.fft(np.conj(psi_s)) / n
    dN = np.fft.fft(np.fft.ifft(np.fft.fft(np.abs(psi_s) ** 2) * dK).real) / n

    def comp(f, idx):
        if wrap:
            return f[np.mod(idx, n)]
        return _grid_components(f, kgrid, idx)

    km, kq = modes[:, None], kgrid[None, :]
    P = comp(c, km - kq) * dK[None, :]            # c_{k - q} (K_q - 1)
    Q1 = comp(cconj, kgrid[:, None] - modes[None, :])  # (psi*)_{q - k'}
    Q2 = comp(c, kgrid[:, None] + modes[None, :])      # c_{q + k'}
    dA = 1j * comp(dN, km - modes[None, :]) + 1j * P @ Q1
    dB = 1j * P @ Q2
    M = M0 + np.block([[dA, dB], [np.conj(dB), np.conj(dA)]])
    return M, modes


def raman_noise_covariance(psi_s, spacing_hz, response, temperature,
                           modes=None, wrap=False):
    """Covariance of the Raman noise in the doubled basis of the retained
    modes, in photon-amplitude units (the vacuum noise of the losses is
    the identity there): Sigma = B diag(2 Phi_q) B^dag, see the module
    docstring. temperature in kelvin; modes as in `fluctuation_matrix`.
    """
    _check_response(response)
    psi_s = np.asarray(psi_s, dtype=complex)
    n = psi_s.size
    kgrid = np.fft.fftfreq(n, d=1.0 / n).astype(int)
    if modes is None:
        modes = kgrid.copy()
    modes = _check_mode_numbers(modes)
    c = np.fft.fft(psi_s) / n
    phi2 = 2.0 * raman_noise_spectrum(
        response, 2.0 * np.pi * kgrid * _check_spacing(spacing_hz),
        temperature)

    def comp(f, idx):
        if wrap:
            return f[np.mod(idx, n)]
        return _grid_components(f, kgrid, idx)

    m = modes.size
    Bm = np.empty((2 * m, n), dtype=complex)
    Bm[:m] = 1j * comp(c, modes[:, None] - kgrid[None, :])
    Bm[m:] = -1j * np.conj(comp(c, modes[:, None] + kgrid[None, :]))
    S = (Bm * phi2[None, :]) @ Bm.conj().T
    return 0.5 * (S + S.conj().T)


def raman_output_variance(M, eta, omega, covariance, mode_index, n_modes,
                          phi=0.0, mode_index_b=None, allow_marginal=False):
    """Output quadrature variance with the Raman noise (vacuum level 0.5).

    M : drift matrix, for example from `raman_fluctuation_matrix`.
    covariance : the Raman noise from `raman_noise_covariance` (same
        modes, same order).
    The rest as in `output_quadrature_variance`: the losses bring vacuum
    (the fraction eta of the decay leaves through the port), and the
    Raman noise is carried to the port like any other intracavity
    source, adding 2 eta u^dag G Sigma G^dag u.
    """
    _check_finite(omega=omega, phi=phi)
    eta = _check_eta_port(eta)
    M = np.asarray(M, dtype=complex)
    _check_modes(M, n_modes, (mode_index, mode_index_b))
    if mode_index_b is not None and int(mode_index_b) == int(mode_index):
        raise ValueError("mode_index_b must differ from mode_index")
    S = np.asarray(covariance, dtype=complex)
    if S.shape != M.shape:
        raise ValueError("the Raman covariance must have the shape of M")
    _check_spectra_stability(M, allow_marginal)
    G = _resolvent(M, omega)
    vac = _variance_at(G, eta, n_modes, mode_index, phi, mode_index_b,
                       0.0, 0.0)
    u = _quadrature_u(n_modes, mode_index, phi, mode_index_b)
    y = u.conj() @ G
    added = 2.0 * eta * float((y @ S @ y.conj()).real)
    return vac + added


def spectral_center(psi, spacing_hz, background=None):
    """Center of the soliton's spectrum, in Hz from the pump (negative:
    shifted to the red), from the power in each line of psi - background
    (background: the flat field around the soliton, removed so that the
    pump line does not pull the center to zero)."""
    psi = np.asarray(psi, dtype=complex)
    u = psi - (0.0 if background is None else complex(background))
    n = u.size
    P = np.abs(np.fft.fft(u)) ** 2
    k = np.fft.fftfreq(n, d=1.0 / n)
    return float(np.sum(k * P) / np.sum(P)) * _check_spacing(spacing_hz)
