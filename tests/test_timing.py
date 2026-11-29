"""Checks of the soliton timing noise (sqzcomb.timing, new in 0.20)
against the numbers of T. M. Mahim, M. M. Rahman and A. S. M. Mohsin,
"The Raman self-frequency shift predicts thermal timing noise in
soliton microcombs" (manuscript, 2026) and its Supplement 1, and against
independent calculations."""

import numpy as np
import pytest
from scipy.constants import c as C, hbar

import sqzcomb as sq

# the parameter set of Supplement S5 (an earlier set of the paper,
# used for its method checks): L = 9.4 mm, T_R = 40.96 ps,
# beta2 = -22 ps^2/km, kappa / 2 pi = 1.9 MHz
TR, LEN, B2 = 40.96e-12, 9.4e-3, 22e-27
D2_HZ = B2 * LEN / TR * (2 * np.pi / TR) ** 2 / (2 * np.pi)


def _s5(alpha, pump=1.38):
    return sq.SolitonComb(1 / TR, 1.9e6, alpha * 1.9e6 / 2, d2_hz=D2_HZ,
                          pump_over_minimum=pump,
                          reference="Supplement S5 of Mahim et al. 2026")


@pytest.mark.parametrize("alpha,points,expect", [(6.0, 256, 1.174),
                                                 (16.0, 384, 3.103)])
def test_exact_ratios_of_supplement_s5(alpha, points, expect):
    # Raman noise only (no steady drag), Blow-Wood with f_R = 0.18, 300 K
    bw = sq.silica_response("bw", fraction=0.18)
    t = sq.soliton_timing_noise(_s5(alpha), response=bw, drag=False,
                                points=points)
    assert t.raman_to_vacuum == pytest.approx(expect, abs=6e-4)  # 1.1740, 3.1028
    assert t.grid_change < 1e-3


def test_ratios_at_large_detuning():
    # Delta = 30.5: the paper prints 6.041 (BW) and 11.605 (HC) but not
    # its pump; fitting the pump to the BW number, the HC number follows
    # (one fitted input, one independent check)
    bw = sq.silica_response("bw", fraction=0.18)
    hc = sq.silica_response("hc", fraction=0.18)
    comb = _s5(30.5, pump=1.7576)
    t_bw = sq.soliton_timing_noise(comb, response=bw, drag=False, points=512,
                                   check=False)
    t_hc = sq.soliton_timing_noise(comb, response=hc, drag=False, points=512,
                                   check=False)
    assert t_bw.raman_to_vacuum == pytest.approx(6.041, abs=1e-3)   # 6.0410
    assert t_hc.raman_to_vacuum == pytest.approx(11.605, abs=5e-3)  # 11.6034


def _table1(name):
    rows = {"A": (21.9e9, 131e-15, 2.1e6, 9.5),
            "B": (9.4e9, 245e-15, 0.8e6, 11.2)}
    fsr, ts, kh, dk = rows[name]
    return sq.SolitonComb(fsr, kh, dk * kh, soliton_width_s=ts,
                          reference="Table 1 of Mahim et al. 2026")


@pytest.mark.parametrize("name,expect", [
    ("A", (0.836, 5.19, 5.17)),
    ("B", (0.920, 6.71, 7.09))])
def test_table_s2_devices_a_and_b(name, expect):
    # full model, HC scaled to a shock time of 2.49 fs, 300 K. Table 1
    # rounds delta_omega / kappa to one decimal, which is why B differs
    # by 0.4 %
    comb = _table1(name)
    r = sq.scaled_to_shock_time(sq.silica_response("hc"), 2.49e-15,
                                comb.width)
    t = sq.soliton_timing_noise(comb, response=r, points=512)
    V, R, tot = expect
    assert t.vacuum_change == pytest.approx(V, rel=2e-3)        # 0.8352, 0.9202
    assert t.raman_to_vacuum == pytest.approx(R, rel=5e-3)      # 5.2007, 6.6847
    assert t.total_over_vacuum_only == pytest.approx(tot, rel=5e-3)  # 5.1786, 7.0711
    assert t.largest_growth_rate < 0                           # stable
    assert t.grid_change < 1e-4                                # 6e-6


def test_absolute_spectra_of_supplement_s9():
    # Jeong et al. (Optica 7, 1108 (2020)) as read in Supplement S9:
    # vacuum-only 1.10e-36, 9.86e-38, 1.07e-38, 7.85e-40 s^2/Hz at 30 kHz,
    # 100 kHz, 300 kHz, 1 MHz; full model (2.49 fs) 3.36x the vacuum-only
    comb = sq.SolitonComb(21.96e9, 1.91e6, 7.0e6, d2_hz=16.5e3,
                          g0_hz=1.6e-3 / (2 * np.pi), wavelength_m=1550e-9,
                          reference="Jeong et al. 2020, Supplement S9")
    f = [30e3, 100e3, 300e3, 1e6]
    r = sq.scaled_to_shock_time(sq.silica_response("hc"), 2.49e-15,
                                comb.width)
    t = sq.soliton_timing_noise(comb, offsets_hz=f, response=r, points=512)
    paper = np.array([1.10e-36, 9.86e-38, 1.07e-38, 7.85e-40])
    assert np.allclose(t.vacuum_only, paper, rtol=4e-3)   # worst 2.3e-3
    full = np.array([3.32e-37, 3.61e-38, 2.63e-39])
    assert np.allclose(t.total[1:], full, rtol=5e-3)      # worst 1.9e-3
    assert t.total[0] / t.vacuum_only[0] == pytest.approx(3.36, abs=5e-3)
    # the low-offset coefficient is the spectrum times f^2 well below
    # the linewidth
    assert t.low_offset_coefficient == pytest.approx(
        t.total[0] * f[0] ** 2, rel=1e-3)                  # 2.4e-4


def test_energy_and_bao_formula():
    # the simulation set of Bao et al. as read in Supplement S5: our
    # soliton has 146.1 pJ (the paper: 146.1 pJ)
    lam = 1550e-9
    w0 = 2 * np.pi * C / lam
    vg = LEN / TR
    g0 = 2.7e-3 * hbar * w0 * vg ** 2 / LEN
    comb = sq.SolitonComb(1 / TR, 2.1e6, 29e6, d2_hz=D2_HZ,
                          g0_hz=g0 / (2 * np.pi), wavelength_m=lam,
                          pump_power_w=0.156, escape_efficiency=0.7 / 2.1,
                          reference="Bao et al. simulation set, Suppl. S5")
    f = np.array([1e3, 1e4, 1e5])
    t = sq.soliton_timing_noise(comb, offsets_hz=f, points=1024, check=False)
    assert t.energy_j * 1e12 == pytest.approx(146.1, abs=0.05)   # 146.13
    # Eq. (1) of Bao et al. agrees with half our one-sided spectrum (the
    # two-sided one) within a few percent below the linewidth: 0.971 with
    # the width of the computed soliton, 0.999 with the asymptotic one
    B = sq.bao_vacuum_timing_psd(f, t.energy_j, comb.width, B2, vg, 2.1e6,
                                 lam)
    assert np.all(np.abs(t.vacuum_only / 2 / B - 1) < 0.01)      # 6e-3


def test_window_does_not_matter():
    # a stretch of 20 sqrt(alpha) widths and one twice as long give the
    # same ratios (the noise is local)
    comb = _table1("A")
    r = sq.scaled_to_shock_time(sq.silica_response("hc"), 2.49e-15,
                                comb.width)
    a = sq.soliton_timing_noise(comb, response=r, points=512, check=False)
    b = sq.soliton_timing_noise(comb, response=r, points=1024,
                                window=40 * np.sqrt(comb.alpha), check=False)
    assert b.raman_to_vacuum == pytest.approx(a.raman_to_vacuum, rel=1e-6)
    assert b.vacuum_change == pytest.approx(a.vacuum_change, rel=1e-6)


def test_whole_ring_equals_the_window():
    # Delta = 6 of the S5 set fits on the whole ring with 512 points
    bw = sq.silica_response("bw", fraction=0.18)
    comb = _s5(6.0)
    a = sq.soliton_timing_noise(comb, response=bw, drag=False, points=256,
                                check=False)
    b = sq.soliton_timing_noise(comb, response=bw, drag=False, points=512,
                                window="ring", check=False)
    assert b.window_s == pytest.approx(TR)
    assert b.raman_to_vacuum == pytest.approx(a.raman_to_vacuum, rel=1e-5)


def test_cooling_and_zero_point():
    # device A, 2.49 fs: 5.17 at 300 K, 2.08 at 77 K, 1.47 at 0 K (Suppl.
    # S7 temperature list)
    comb = _table1("A")
    r = sq.scaled_to_shock_time(sq.silica_response("hc"), 2.49e-15,
                                comb.width)
    res = sq.soliton_timing_noise(comb, temperature=[300.0, 77.0, 0.0],
                                  response=r, points=512)
    tots = [x.total_over_vacuum_only for x in res]
    # one temperature at a time gives the same
    one = sq.soliton_timing_noise(comb, temperature=77.0, response=r,
                                  points=512, check=False)
    assert one.total_over_vacuum_only == pytest.approx(tots[1], rel=1e-12)
    assert tots == pytest.approx([5.17, 2.08, 1.47], rel=6e-3)  # 5.179, 2.080, 1.467


def test_no_raman_gives_the_vacuum_only_model():
    comb = _table1("A")
    t = sq.soliton_timing_noise(comb, response=None, points=512, check=False)
    assert t.raman_to_vacuum == 0.0
    assert t.vacuum_change == pytest.approx(1.0, abs=1e-12)
    assert t.frequency_shift_hz == pytest.approx(0.0, abs=1e-3 * 21.9e9)


def test_law_ratio_and_estimate_agree():
    comb = _table1("A")
    r = sq.scaled_to_shock_time(sq.silica_response("hc"), 2.49e-15,
                                comb.width)
    t = sq.soliton_timing_noise(comb, response=r, points=512, check=False)
    est = sq.timing_noise_ratio_estimate(2.49e-15, comb.detuning_hz,
                                         comb.linewidth_hz)
    assert t.law_ratio == pytest.approx(est, rel=1e-9)
    # the full model gives less Raman noise than the law (up to ~30 %)
    assert 0.7 < t.raman_to_vacuum / t.law_ratio < 1.0     # 0.875


def test_shock_time_from_a_shift():
    # the shift of the full model with a known response is turned back
    # into that response's shock time
    comb = _table1("A")
    r = sq.scaled_to_shock_time(sq.silica_response("hc"), 2.49e-15,
                                comb.width)
    t = sq.soliton_timing_noise(comb, response=r, points=512, check=False)
    tr, fitted = sq.shock_time_from_shift(comb, t.frequency_shift_hz,
                                          sq.silica_response("hc"))
    assert tr == pytest.approx(2.49e-15, rel=1e-5)
    assert fitted.fraction == pytest.approx(r.fraction, rel=1e-5)


def test_pump_range_and_phase_noise():
    # Herr et al.: soliton for sqrt(3) < alpha < pi^2 F^2 / 8
    assert sq.soliton_pump_range(10.0) ** 2 * np.pi ** 2 / 8 == \
        pytest.approx(10.0)
    # -152 dBc/Hz at 15 GHz is 1.6e-37 s^2/Hz (Jeong et al., as in S9)
    assert sq.phase_noise_dbc(1.6e-37, 15e9) == pytest.approx(-152, abs=0.6)


def test_refusals():
    with pytest.raises(ValueError):
        sq.SolitonComb(1e10, 1e6, 0.5e6, d2_hz=1e3, reference="x")  # alpha 1
    with pytest.raises(ValueError):
        sq.SolitonComb(1e10, 1e6, 5e6, reference="x")       # no dispersion
    with pytest.raises(ValueError):
        sq.SolitonComb(1e10, 1e6, 5e6, d2_hz=1e3, reference="")
    with pytest.raises(ValueError):
        sq.SolitonComb(1e10, 1e6, 5e6, d2_hz=1e3, reference="x",
                       pump_over_minimum=0.9)
    with pytest.raises(ValueError):
        sq.SolitonComb(1e10, 1e6, 5e6, d2_hz=1e3, reference="x",
                       pump_power_w=0.1, escape_efficiency=0.5)  # no g0
    comb = _table1("A")
    with pytest.raises(ValueError):
        sq.soliton_timing_noise(comb, offsets_hz=[-1.0])
    with pytest.raises(ValueError):
        sq.soliton_timing_noise(comb, points=64)          # too coarse
    with pytest.raises(TypeError):
        sq.soliton_timing_noise(comb, response="hc")


def test_silicon_nitride_comb_of_section_6():
    # Liu et al. (Nat. Photonics 14, 486 (2020)) as read in Supplement
    # S10: 19.6 GHz, kappa/2pi 18 MHz, D2/2pi 63.3 kHz, delta_omega/2pi
    # 121 MHz; totals 2.09, 2.16, 2.24 for 0.64, 0.685, 0.73 fs
    comb = sq.SolitonComb(19.6e9, 18e6, 121e6, d2_hz=63.3e3,
                          reference="Liu et al. 2020, Supplement S10")
    tots = []
    for tr in (0.64e-15, 0.685e-15, 0.73e-15):
        r = sq.scaled_to_shock_time(sq.silica_response("hc"), tr, comb.width)
        tots.append(sq.soliton_timing_noise(comb, response=r, points=512,
                                            check=False).total_over_vacuum_only)
    assert tots == pytest.approx([2.09, 2.16, 2.24], rel=5e-3)  # 2.095, 2.169, 2.242


def test_phase_noise_of_supplement_s9_kwon():
    # Kwon et al. (Nat. Commun. 13, 381 (2022)) as read in S9: gamma =
    # 2.7 /W/km, L = pi x 3 mm, D2/2pi = 13.3 kHz, about 22 GHz; L(f) at
    # 100 kHz, vacuum-only and full model (2.49 fs)
    lam = 1550e-9
    w0 = 2 * np.pi * C / lam
    L, fsr = np.pi * 3e-3, 22e9
    g0 = 2.7e-3 * hbar * w0 * (L * fsr) ** 2 / L
    for dw, kh, expect in [(2.84e6, 1e6, (-150.1, -145.5)),
                           (16e6, 1e6, (-145.8, -137.9))]:
        comb = sq.SolitonComb(fsr, kh, dw, d2_hz=13.3e3,
                              g0_hz=g0 / (2 * np.pi), wavelength_m=lam,
                              reference="Kwon et al. 2022, Supplement S9")
        r = sq.scaled_to_shock_time(sq.silica_response("hc"), 2.49e-15,
                                    comb.width)
        t = sq.soliton_timing_noise(comb, offsets_hz=[100e3], response=r,
                                    points=512, check=False)
        got = (float(sq.phase_noise_dbc(t.vacuum_only, fsr)[0]),
               float(sq.phase_noise_dbc(t.total, fsr)[0]))
        assert got == pytest.approx(expect, abs=0.06)   # worst 0.032 dB


def test_mode_crossing_of_supplement_s12():
    # device A, 2.49 fs, 512 points (one grid line ~4 comb lines). The
    # paper lists (vacuum part, R, total) relative to no crossing: at
    # "+1 THz" with -3 kappa: 0.938, 0.989, 0.930, and with -10 kappa:
    # 0.336, 0.870, 0.300. This package puts those numbers 1 THz to the
    # red of the pump (lower optical frequency, the side the soliton
    # shifts to); on the blue side the changes are smaller (0.986, 0.993,
    # 0.980 for -3 kappa). The sign of this package's axis is fixed by
    # the red self-frequency shift.
    comb = _table1("A")
    r = sq.scaled_to_shock_time(sq.silica_response("hc"), 2.49e-15,
                                comb.width)
    base = sq.soliton_timing_noise(comb, response=r, points=512, check=False)
    for shift, expect in [(-3, (0.938, 0.989, 0.930)),
                          (-10, (0.336, 0.870, 0.300))]:
        t = sq.soliton_timing_noise(comb, response=r, points=512, check=False,
                                    mode_shifts=[(-1e12, shift * 2.1e6)])
        got = (t.vacuum_change / base.vacuum_change,
               t.raman_to_vacuum / base.raman_to_vacuum,
               t.total_over_vacuum_only / base.total_over_vacuum_only)
        assert got == pytest.approx(expect, abs=2.5e-3)  # worst 1.5e-3
