"""An independent check of the timing noise: a Monte-Carlo simulation of
the nonlinear LLE with both noises (no linearization), against the exact
linear theory of sqzcomb.timing (Supplement S5 of the paper did the same
with 400 runs: 0.367 against 0.352 and 0.407 against 0.413). It takes
about a minute."""

import numpy as np
import pytest

import sqzcomb as sq
from sqzcomb.lle import _linear_symbol
from sqzcomb.timing import _grid, _kerr_soliton, _one

TR, LEN, B2 = 40.96e-12, 9.4e-3, 22e-27
D2_HZ = B2 * LEN / TR * (2 * np.pi / TR) ** 2 / (2 * np.pi)


def _walk(kind, comb, n, window, phi2, runs, rng, eps=1e-4, dt=8e-4,
          t_end=24.0):
    """Slope of the variance of the soliton position (theta of the grid)
    over the runs, per unit noise strength eps."""
    _, d2w, _, _, _ = _grid(comb, n, window)
    F, alpha = comb.pump, comb.alpha
    psi = np.tile(_kerr_soliton(n, F, alpha, d2w), (runs, 1))
    k = np.fft.fftfreq(n, 1 / n)
    L = _linear_symbol(alpha, (d2w,), k)
    eL = np.exp(L * dt)
    prop = (eL - 1) / L
    Fk = np.zeros(n, complex)
    Fk[0] = F * n
    rho = sq.homogeneous_steady_states(F, alpha)[0]
    bg = F / (1 + 1j * (alpha - rho))
    th = 2 * np.pi * np.arange(n) / n

    def where(p):
        I = np.abs(p - bg) ** 2
        return np.angle(np.sum(I * np.exp(1j * th), axis=1))
    every = int(round(0.5 / dt))
    track = [where(psi)]
    for s in range(int(round(t_end / dt))):
        psi = psi * np.exp(0.5j * dt * np.abs(psi) ** 2)
        pk = eL * np.fft.fft(psi, axis=1) + prop * Fk
        if kind == "vacuum":     # each line: E|delta c|^2 = eps dt
            pk = pk + n * np.sqrt(eps * dt / 2) * (
                rng.standard_normal((runs, n))
                + 1j * rng.standard_normal((runs, n)))
        psi = np.fft.ifft(pk, axis=1)
        psi = psi * np.exp(0.5j * dt * np.abs(psi) ** 2)
        if kind == "raman":      # a real phase with line variance 2 Phi eps
            z = (rng.standard_normal((runs, n))
                 + 1j * rng.standard_normal((runs, n))) / np.sqrt(2)
            field = np.fft.ifft(np.sqrt(phi2 * eps * dt) * z, axis=1) * n
            psi = psi * np.exp(1j * np.sqrt(2) * field.real)
        if (s + 1) % every == 0:
            track.append(where(psi))
    track = np.unwrap(np.array(track), axis=0)
    # mean squared displacement over lags of 2 to 4 time units, averaged
    # over all starting times after the first 2 units and over the runs
    start = int(round(2.0 / (every * dt)))
    lags = np.arange(4, 9)                       # in steps of 0.5
    msd = [np.mean((track[start + L:] - track[start:-L]) ** 2) for L in lags]
    return np.polyfit(lags * every * dt, msd, 1)[0] / eps


def test_monte_carlo_matches_the_linear_theory():
    alpha = 6.0
    comb = sq.SolitonComb(1 / TR, 1.9e6, alpha * 1.9e6 / 2, d2_hz=D2_HZ,
                          reference="Supplement S5 of Mahim et al. 2026")
    bw = sq.silica_response("bw", fraction=0.18)
    n, window = 128, 8 * np.sqrt(alpha)     # 8 units of the paper's tau
    lin = _one(comb, [300.0], bw, n, window, [], drag=False)
    d_vac, d_ram = lin["Dvac"], lin["Dram"][0]
    _, _, spacing, _, _ = _grid(comb, n, window)
    k = np.fft.fftfreq(n, 1 / n)
    phi2 = 2 * sq.raman_noise_spectrum(bw, 2 * np.pi * k * spacing, 300.0)
    rng = np.random.default_rng(2026)
    vac = _walk("vacuum", comb, n, window, phi2, 100, rng)
    ram = _walk("raman", comb, n, window, phi2, 100, rng)
    # 100 runs of 24 time units; the statistical error is about 8 %.
    # Measured with this seed: -3.0 % and +6.4 % (seeds 1 and 2: -12.2 %
    # and +4.1 %, -7.6 % and -3.6 %). A factor of 2 in either noise, the
    # kind of error this test is for, would fail it.
    assert vac == pytest.approx(d_vac, rel=0.25)
    assert ram == pytest.approx(d_ram, rel=0.25)
    assert ram / vac == pytest.approx(d_ram / d_vac, rel=0.3)
