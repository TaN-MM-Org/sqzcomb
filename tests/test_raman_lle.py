"""Checks of the LLE with the delayed Raman response, its noise, and the
Raman noise added to squeezing spectra (sqzcomb.raman_lle, new in 0.20)."""

import numpy as np
import pytest
from scipy.linalg import solve_continuous_lyapunov

import sqzcomb as sq
from sqzcomb.raman_lle import _blocks_wrapped, _residual
from sqzcomb.soliton import _jacobian
from sqzcomb.timing import _grid, _kerr_soliton


def _device_a(points=512):
    # device A of Table 1 of the paper: 21.9 GHz, 131 fs, 2.1 MHz, 9.5
    comb = sq.SolitonComb(21.9e9, 2.1e6, 9.5 * 2.1e6, reference="Table 1",
                          soliton_width_s=131e-15)
    n, d2w, spacing, m, Tw = _grid(comb, points, None)
    psi0 = _kerr_soliton(n, comb.pump, comb.alpha, d2w)
    return comb, n, d2w, spacing, m, psi0


def test_zero_fraction_gives_the_kerr_matrices():
    comb, n, d2w, sp, m, psi0 = _device_a(128 * 3)
    r0 = sq.silica_response("hc", fraction=0.0)
    M, modes = sq.raman_fluctuation_matrix(psi0, comb.alpha, (d2w,), sp, r0,
                                           modes=range(-20, 21))
    M0, _ = sq.fluctuation_matrix(psi0, comb.alpha, (d2w,),
                                  modes=range(-20, 21))
    assert np.array_equal(M, M0)
    Mw, _ = sq.raman_fluctuation_matrix(psi0, comb.alpha, (d2w,), sp, r0,
                                        wrap=True)
    k = np.fft.fftfreq(n, 1 / n).astype(int)
    J = _jacobian(psi0, comb.alpha, (d2w,))
    sel = np.concatenate([np.mod(k, n), n + np.mod(k, n)])
    assert np.array_equal(Mw, J[np.ix_(sel, sel)])


def test_two_ways_to_the_raman_matrix_agree():
    comb, n, d2w, sp, m, psi0 = _device_a(256 * 3)
    r = sq.scaled_to_shock_time(sq.silica_response("hc"), 2.49e-15, 131e-15)
    psi, v, _ = sq.raman_steady_state(psi0, comb.pump, comb.alpha, (d2w,),
                                      sp, r)
    c = np.fft.fft(psi) / n
    A, B = _blocks_wrapped(c, comb.alpha, (d2w,), v,
                           sq.raman_kernel(n, sp, r))
    M1 = np.block([[A, B], [np.conj(B), np.conj(A)]])
    M2, modes = sq.raman_fluctuation_matrix(psi, comb.alpha, (d2w,), sp, r,
                                            d1=v, wrap=True)
    idx = np.mod(modes, n)
    sel = np.concatenate([idx, n + idx])
    assert np.max(np.abs(M1[np.ix_(sel, sel)] - M2)) < 1e-11 * np.max(
        np.abs(M1))                                          # 1.2e-16


def test_jacobian_against_finite_differences():
    comb, n, d2w, sp, m, psi0 = _device_a(128 * 3)
    r = sq.scaled_to_shock_time(sq.silica_response("hc"), 2.49e-15, 131e-15)
    psi, v, _ = sq.raman_steady_state(psi0, comb.pump, comb.alpha, (d2w,),
                                      sp, r)
    c = np.fft.fft(psi) / n
    K = sq.raman_kernel(n, sp, r)
    A, B = _blocks_wrapped(c, comb.alpha, (d2w,), v, K)
    rng = np.random.default_rng(3)
    dc = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 1e-5
    fd = (_residual(c + dc, comb.pump, comb.alpha, (d2w,), v, K)
          - _residual(c - dc, comb.pump, comb.alpha, (d2w,), v, K)) / 2
    lin = A @ dc + B @ np.conj(dc)
    # central differences: the error falls as the step squared
    assert np.max(np.abs(fd - lin)) < 1e-9 * np.max(np.abs(lin))  # 4.6e-11


def test_steady_state_drifts_as_the_evolution_does():
    comb, n, d2w, sp, m, psi0 = _device_a(512)
    r = sq.scaled_to_shock_time(sq.silica_response("hc"), 2.49e-15, 131e-15)
    psi, v, info = sq.raman_steady_state(psi0, comb.pump, comb.alpha, (d2w,),
                                         sp, r)
    assert info["residual"] < 1e-10
    t = 2.0
    later = sq.raman_lle_evolve(psi, comb.pump, comb.alpha, (d2w,), sp, r,
                                t_end=t, dt=1e-4)
    I0, I1 = np.fft.fft(np.abs(psi) ** 2), np.fft.fft(np.abs(later) ** 2)
    moved = -np.angle(I1[1] / I0[1])
    assert moved / t == pytest.approx(v, rel=1e-4)       # 5e-6
    k = np.fft.fftfreq(n, 1 / n)
    back = np.fft.ifft(np.fft.fft(later) * np.exp(1j * k * moved))
    assert np.max(np.abs(back - psi)) < 5e-5            # 1.1e-5 (dt^2)


def test_red_shift_and_slower_round_trip():
    comb = sq.SolitonComb(21.9e9, 2.1e6, 9.5 * 2.1e6, reference="Table 1",
                          soliton_width_s=131e-15)
    r = sq.scaled_to_shock_time(sq.silica_response("hc"), 2.49e-15, 131e-15)
    t = sq.soliton_timing_noise(comb, response=r, points=512, check=False)
    assert t.frequency_shift_hz < 0                     # to the red
    # the group velocity of the shifted spectrum: D2 mu / 2 pi
    mu = t.frequency_shift_hz / comb.fsr_hz
    expect = comb.d2_rad / (2 * np.pi) * mu
    assert t.repetition_rate_shift_hz == pytest.approx(expect, rel=0.02)  # 1.3e-2


def test_shock_time_from_the_drift():
    # Supplement S3: the shock-term model that gives the same drift as
    # the full HC response at 131 fs needs 3.60 fs; Eq. (S5) gives 3.61
    from scipy.optimize import brentq
    comb, n, d2w, sp, m, psi0 = _device_a(512)
    hc = sq.silica_response("hc")
    _, v_full, _ = sq.raman_steady_state(psi0, comb.pump, comb.alpha, (d2w,),
                                         sp, hc)

    def drift(tr):
        shock = sq.RamanResponse.from_function(
            lambda w: 1.0 + 1j * w * tr / hc.fraction, hc.fraction, "shock")
        return sq.raman_steady_state(psi0, comb.pump, comb.alpha, (d2w,), sp,
                                     shock)[1]
    tr = brentq(lambda x: drift(x) - v_full, 2e-15, 5e-15, xtol=1e-19)
    formula = sq.shock_time(hc, 131e-15)
    assert formula * 1e15 == pytest.approx(3.61, abs=0.01)   # 3.606
    # 3.579 fs here (3.60 in the paper, whose pump and detuning for this
    # check are not stated; 3.572 at three times the least pump)
    assert abs(tr / formula - 1) < 0.01                      # 7.4e-3


def _flat_state():
    # the below-threshold flat state of README example 3
    F, alpha = 0.9, 0.3
    rho = sq.homogeneous_steady_states(F, alpha)[0]
    psi = np.full(64, F / (1 + 1j * (alpha - rho)))
    return psi, F, alpha


def test_uniform_raman_noise_is_resonance_noise():
    # a Raman noise present only at Omega = 0 is a common phase rate:
    # exactly the classical detuning noise of sqzcomb.technical with
    # S_eps = 2 chi Phi(0) (chi any; the field is in psi units)
    psi, F, alpha = _flat_state()
    r = sq.silica_response("hc")
    phi0 = float(sq.raman_noise_spectrum(r, 0.0, 300.0))
    cov = sq.raman_noise_covariance(psi, 100e9, r, 300.0, modes=[0])
    M, _ = sq.fluctuation_matrix(psi, alpha, (-0.02,), modes=[0])
    chi = 1e-3
    c0 = np.fft.fft(psi)[0] / psi.size
    b = sq.resonance_noise_drive([c0 / np.sqrt(chi)])
    for w, ph in ((0.0, 0.3), (0.7, 1.9)):
        added = sq.raman_output_variance(M, 0.8, w, cov, 0, 1, phi=ph) \
            - sq.output_quadrature_variance(M, 0.8, w, 0, 1, phi=ph)
        classical = sq.classical_noise_variance(M, 0.8, w, [b],
                                                [2 * chi * phi0], 0, phi=ph)
        assert added == pytest.approx(classical, rel=1e-12)


def test_noise_carried_to_the_port_matches_lyapunov():
    # integral over frequency of the intracavity spectrum u G S G^dag u
    # equals u V u with M V + V M^dag + S = 0
    psi, F, alpha = _flat_state()
    r = sq.silica_response("hc")
    modes = [-2, -1, 0, 1, 2]
    M, _ = sq.raman_fluctuation_matrix(psi, alpha, (-0.02,), 100e9, r,
                                       modes=modes)
    S = sq.raman_noise_covariance(psi, 100e9, r, 300.0, modes=modes)
    V = solve_continuous_lyapunov(M, -S)
    u = np.zeros(10, complex)
    u[1], u[6] = np.exp(0.4j) / np.sqrt(2), np.exp(-0.4j) / np.sqrt(2)
    from scipy.integrate import quad
    I = np.eye(10)

    def spec(w):
        y = u.conj() @ np.linalg.inv(-1j * w * I - M)
        return float((y @ S @ y.conj()).real)
    total = quad(spec, -np.inf, np.inf, epsabs=0, epsrel=1e-10, limit=400)[0]
    assert total / (2 * np.pi) == pytest.approx(float((u.conj() @ V @ u).real),
                                                rel=1e-8)


def test_raman_noise_takes_squeezing_away():
    # the pump line alone sees only Phi(0), which vanishes at 0 K; the
    # sidebands at +-1 FSR also see the zero-point part
    psi, F, alpha = _flat_state()
    r = sq.silica_response("hc")
    modes = [-1, 0, 1]
    M, _ = sq.raman_fluctuation_matrix(psi, alpha, (-0.02,), 100e9, r,
                                       modes=modes)
    phis = np.linspace(0, np.pi, 181)
    v = [sq.raman_output_variance(M, 0.8, 0.0, np.zeros((6, 6)), 0, 3,
                                  phi=p, mode_index_b=2) for p in phis]
    ph = phis[int(np.argmin(v))]
    assert min(v) < 0.5                                   # squeezed

    def var(T):
        S = sq.raman_noise_covariance(psi, 100e9, r, T, modes)
        return sq.raman_output_variance(M, 0.8, 0.0, S, 0, 3, phi=ph,
                                        mode_index_b=2)
    assert min(v) < var(0.0) < var(77.0) < var(300.0)
    # the pump line alone, at 0 K: nothing added
    S0 = sq.raman_noise_covariance(psi, 100e9, r, 0.0, [0])
    assert np.all(S0 == 0)


def test_noise_covariance_is_hermitian_and_positive():
    comb, n, d2w, sp, m, psi0 = _device_a(128 * 3)
    r = sq.silica_response("hc")
    S = sq.raman_noise_covariance(psi0, sp, r, 300.0, modes=range(-30, 31))
    assert np.allclose(S, S.conj().T, atol=0)
    assert np.min(np.linalg.eigvalsh(S)) > -1e-12 * np.max(np.abs(S))


def test_refusals():
    psi, F, alpha = _flat_state()
    r = sq.silica_response("hc")
    with pytest.raises(TypeError):
        sq.raman_noise_covariance(psi, 100e9, "hc", 300.0)
    with pytest.raises(ValueError):
        sq.raman_kernel(64, -1.0, r)
    M, _ = sq.fluctuation_matrix(psi, alpha, (-0.02,), modes=[0])
    with pytest.raises(ValueError):
        sq.raman_output_variance(M, 0.8, 0.0, np.eye(4), 0, 1)
    with pytest.raises(ValueError):
        sq.raman_output_variance(M, 1.5, 0.0, np.eye(2), 0, 1)
