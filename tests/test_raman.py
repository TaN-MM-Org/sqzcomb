"""Checks of the Raman response, its noise and the link to the
self-frequency shift (sqzcomb.raman, new in 0.20).

Numbers of the paper are from T. M. Mahim, M. M. Rahman and A. S. M.
Mohsin, "The Raman self-frequency shift predicts thermal timing noise in
soliton microcombs" (manuscript, 2026), Table S1 of Supplement 1."""

import numpy as np
import pytest
from scipy.constants import hbar, k as kB
from scipy.integrate import quad

import sqzcomb as sq
from sqzcomb import raman


# the three responses in the time domain, written from their printed
# formulas, to check the closed-form spectra against a direct transform
def _h_bw(t, t1=12.2e-15, t2=32e-15):
    return (t1 ** 2 + t2 ** 2) / (t1 * t2 ** 2) * np.exp(-t / t2) * np.sin(t / t1)


def _h_la(t, fb=0.21, tb=96e-15):
    return (1 - fb) * _h_bw(t) + fb * (2 * tb - t) / tb ** 2 * np.exp(-t / tb)


def _h_hc_raw(t):
    t = np.asarray(t)[..., None]
    return np.sum(raman._HC_AMP * np.exp(-raman._HC_GAMMA * t
                                         - raman._HC_GAUSS ** 2 * t * t / 4)
                  * np.sin(raman._HC_OMEGA * t), axis=-1)


def _direct(h, w, area=1.0):
    t = np.linspace(0.0, 3e-12, 300001)
    y = h(t) * np.exp(1j * w * t)
    return np.sum((y[1:] + y[:-1]) * 0.5) * (t[1] - t[0]) / area


@pytest.mark.parametrize("model,h", [("bw", _h_bw), ("la", _h_la),
                                     ("hc", _h_hc_raw)])
def test_spectra_match_a_direct_transform(model, h):
    r = sq.silica_response(model)
    area = _direct(h, 0.0).real
    for f in (0.0, 1e12, 5e12, 13e12, 25e12):
        w = 2 * np.pi * f
        H = complex(r.spectrum(w))
        D = _direct(h, w, area)
        assert abs(H - D) < 2e-6                        # measured 1.0e-7
    assert abs(complex(r.spectrum(0.0)) - 1.0) < 1e-12  # unit area


def test_table_s1_of_the_paper():
    # peak Im H, f_R (fiber calibration), tau_R and G at 131 fs
    table = {"hc": (1.336, 0.219, 3.61, 0.91, 0.133),
             "la": (1.197, 0.244, 3.64, 0.92, 0.136),
             "bw": (1.449, 0.202, 1.69, 0.43, 0.064)}
    for model, (peak, fr, tr, g300, g0) in table.items():
        r = sq.silica_response(model)
        assert r.peak()[0] == pytest.approx(peak, abs=6e-4)
        assert r.fraction == pytest.approx(fr, abs=6e-4)
        assert sq.shock_time(r, 131e-15) * 1e15 == pytest.approx(tr, abs=6e-3)
        assert sq.noise_factor(r, 131e-15, 300.0) == pytest.approx(g300,
                                                                    abs=6e-3)
        assert sq.noise_factor(r, 131e-15, 0.0) == pytest.approx(g0,
                                                                  abs=6e-4)
    # Section 3: "G = 0.13 for a 131 fs soliton at 0 K (HC)"


def test_peak_gain_equals_the_calibration():
    cal = sq.FIBER_GAIN_CALIBRATION
    for model in ("hc", "la", "bw"):
        r = sq.silica_response(model)
        _, wpk = r.peak()
        g = sq.raman_gain(r, wpk, cal["n2_m2_per_w"], cal["wavelength_m"])
        assert g == pytest.approx(cal["gain_m_per_w"], rel=1e-9)


def test_the_32_over_5_integral():
    # 3 pi int x^4 / sinh^2(pi x / 2) dx over the real line = 32/5, so a
    # flat noise Phi_0 gives G = (32/5) Phi_0
    val = 2 * quad(lambda x: x ** 4 / np.sinh(np.pi * x / 2) ** 2, 0, 60,
                   epsabs=0, epsrel=1e-12)[0]
    assert 3 * np.pi * val == pytest.approx(32 / 5, rel=1e-12)
    # and int x^4 / sinh^2 x = pi^4 / 30 (used for the drag's denominator)
    v2 = quad(lambda x: x ** 4 / np.sinh(x) ** 2, 0, 60, epsabs=0,
              epsrel=1e-12)[0]
    assert v2 == pytest.approx(np.pi ** 4 / 30, rel=1e-12)


def test_the_law_never_exceeds_the_exact_factor():
    # Eq. (4) within about 1 % at 300 K for HC and LA from 118 to 250 fs
    for model in ("hc", "la"):
        r = sq.silica_response(model)
        for ts in (118e-15, 131e-15, 188e-15, 250e-15):
            G = sq.noise_factor(r, ts, 300.0)
            law = sq.noise_factor_from_shock_time(sq.shock_time(r, ts), 300.0)
            assert law <= G
            assert law / G > 0.985                         # worst 0.9895
    # hotter: closer still
    r = sq.silica_response("hc")
    g3000 = sq.noise_factor(r, 131e-15, 3000.0)
    l3000 = sq.noise_factor_from_shock_time(sq.shock_time(r, 131e-15), 3000.0)
    assert 0.999 < l3000 / g3000 <= 1.0


def test_the_law_constant_at_300_k():
    # (32/5) k_B T / hbar = 0.251 per fs at 300 K, so 2.5 fs gives 0.63
    assert 32 / 5 * kB * 300 / hbar * 1e-15 == pytest.approx(0.251, abs=5e-4)
    assert sq.noise_factor_from_shock_time(2.5e-15, 300) == pytest.approx(
        0.63, abs=5e-3)


def test_long_pulse_limit_is_the_mean_delay():
    # tau_R(tau_s -> infinity) = f_R int t h(t) dt, i.e. f_R Im H / Omega
    for model in ("bw", "la", "hc"):
        r = sq.silica_response(model)
        w = 2 * np.pi * 1e8
        mean = r.fraction * complex(r.spectrum(w)).imag / w
        assert sq.shock_time(r, 20e-12) == pytest.approx(mean, rel=2e-3)  # 4.1e-4


def test_corney_drummond_printed_value():
    # their one-line model: decay 20e12 /s, line at 75.4e12 rad/s,
    # f_R = 0.180, shock time 1.18 fs; they print F(0) = 4.6e-2, which is
    # (k_B T / hbar) tau_R at 300 K (Supplement S13)
    r = sq.RamanResponse.damped_oscillator(75.4e12 / (2 * np.pi),
                                           20e12 / np.pi, 0.180,
                                           "Corney and Drummond 2001")
    tr = sq.shock_time(r, 50e-12)
    assert tr * 1e15 == pytest.approx(1.18, abs=5e-3)    # 1.1831
    assert kB * 300 / hbar * tr == pytest.approx(0.046, abs=1e-3)


def test_scaling_to_a_measured_shock_time():
    r = sq.silica_response("hc")
    s = sq.scaled_to_shock_time(r, 2.49e-15, 131e-15)
    assert sq.shock_time(s, 131e-15) == pytest.approx(2.49e-15, rel=1e-10)
    assert s.fraction == pytest.approx(0.219 * 2.49 / 3.61, rel=3e-3)
    # the noise scales with the fraction
    assert sq.noise_factor(s, 131e-15, 300) == pytest.approx(
        sq.noise_factor(r, 131e-15, 300) * s.fraction / r.fraction, rel=1e-9)


def test_noise_spectrum_limits():
    r = sq.silica_response("hc")
    w = 2 * np.pi * np.array([0.5e12, 3e12, 13e12])
    # zero temperature: the zero-point half only
    assert np.allclose(sq.raman_noise_spectrum(r, w, 0.0),
                       r.fraction * np.abs(r.spectrum(w).imag) / 2, rtol=1e-12)
    # Omega = 0 is the limit of small Omega
    p0 = sq.raman_noise_spectrum(r, 0.0, 300.0)
    p1 = sq.raman_noise_spectrum(r, 2 * np.pi * 1e6, 300.0)
    assert p0 == pytest.approx(p1, rel=1e-6)
    # symmetric in Omega
    assert np.allclose(sq.raman_noise_spectrum(r, -w, 300.0),
                       sq.raman_noise_spectrum(r, w, 300.0))
    # cooling from 300 to 77 K lowers Phi by 3 to 4 where the weight is
    # large (1 to 3 THz) -- Fig. 1(c)
    band = 2 * np.pi * np.array([1e12, 2e12, 3e12])
    ratio = sq.raman_noise_spectrum(r, band, 300.0) / \
        sq.raman_noise_spectrum(r, band, 77.0)
    assert np.all((ratio > 2.9) & (ratio < 4.0))


def test_quick_estimate_of_device_a():
    # Table S2, law column: device A, 2.49 fs, delta_omega / kappa = 9.5
    # (rounded in Table 1): 5.93 in the paper
    R = sq.timing_noise_ratio_estimate(2.49e-15, 9.5 * 2.1e6, 2.1e6)
    assert R == pytest.approx(5.93, rel=5e-3)                  # 5.946


def test_measured_shock_times_are_cited():
    for name, row in sq.MEASURED_SHOCK_TIMES.items():
        assert 0.5e-15 < row["shock_time_s"] < 3e-15
        assert row["reference"]


def test_refusals():
    with pytest.raises(ValueError):
        sq.silica_response("xx")
    with pytest.raises(ValueError):
        sq.RamanResponse("x", 0.2, lambda w: 2.0 + 0 * w, "ref")  # area 2
    with pytest.raises(ValueError):
        sq.RamanResponse("x", 0.2, lambda w: np.conj(raman._bw_spectrum(
            w, 12.2e-15, 32e-15)), "ref")                        # wrong sign
    with pytest.raises(ValueError):
        sq.RamanResponse("x", 1.2, lambda w: raman._bw_spectrum(
            w, 12.2e-15, 32e-15), "ref")
    with pytest.raises(ValueError):
        sq.RamanResponse("x", 0.2, lambda w: raman._bw_spectrum(
            w, 12.2e-15, 32e-15), " ")
    r = sq.silica_response("hc")
    with pytest.raises(ValueError):
        sq.shock_time(r, -1e-13)
    with pytest.raises(ValueError):
        sq.raman_noise_spectrum(r, 1e12, -5)
    with pytest.raises(ValueError):
        sq.scaled_to_shock_time(r, 400e-15, 131e-15)   # would need f_R > 1
    with pytest.raises(ValueError):
        sq.timing_noise_ratio_estimate(2e-15, -1, 1e6)
