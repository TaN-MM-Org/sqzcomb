"""Checks of the 0.21 additions against the revised paper and against
independent calculations.

Paper numbers are from T. M. Mahim, M. M. Rahman and A. S. M. Mohsin,
"The Raman self-frequency shift predicts thermal timing noise in soliton
microcombs" (revised manuscript, 2026), Supplement 1: Sections S4
(response models), S7 (device results), S9 (published devices), S10
(silicon nitride), S12 (mode crossings) and S14 (device B, linewidth and
detuning scans). Where the paper rounds, the tolerance says so.

The paper's device B scans were computed with sqzcomb 0.20.0 and with
the authors' own independent code; these tests were added afterwards,
in 0.21, so the cross-check printed in Section S5 is unaffected.
"""

import numpy as np
import pytest
from scipy.constants import c as C
from scipy.integrate import quad

import sqzcomb as sq
from sqzcomb import raman

HC = sq.silica_response("hc")


def _device(name, **kw):
    rows = {"A": (21.9e9, 131e-15, 2.1e6, 9.5 * 2.1e6),
            "B": (9.4e9, 245e-15, 0.8e6, 9.0e6)}   # B as in Section S14
    fsr, ts, kh, dh = rows[name]
    return sq.SolitonComb(fsr, kh, dh, soliton_width_s=ts,
                          reference="Table 1 / Suppl. S14 of Mahim et al.",
                          **kw)


# --------------------------------------------------------------------
# where the noise comes from (Section S4)
# --------------------------------------------------------------------

def test_noise_share_below_matches_section_s4():
    # HC, 300 K, 131 fs: 0.022, 0.150, 0.629, 0.908, 0.983 below 0.5, 1,
    # 2, 3, 4 THz. We get 0.0217, 0.1486, 0.6278, 0.9072, 0.9829: the
    # same within 0.0015 (the drag share is 0.0219, 0.1497, 0.6306,
    # 0.9090, 0.9835; the paper's numbers lie between the two).
    got = sq.noise_share_below(HC, 131e-15, 300.0,
                               [0.5e12, 1e12, 2e12, 3e12, 4e12])
    assert got == pytest.approx([0.022, 0.150, 0.629, 0.908, 0.983],
                                abs=2e-3)
    assert np.all(np.diff(got) > 0)
    assert sq.noise_share_below(HC, 131e-15, 300.0, 0.0) == 0.0
    assert sq.noise_share_below(HC, 131e-15, 300.0, 1e15) == 1.0


def test_noise_share_is_a_ratio_of_noise_factor_integrals():
    # independent route: the share below a cut equals the noise factor
    # of a response whose Im H is cut off there, over the whole G
    ts, T, cut = 131e-15, 300.0, 2e12

    def spec(w):
        h = HC.spectrum(w)
        return np.where(np.abs(w) < 2 * np.pi * cut, h, h.real + 0j)
    cut_resp = sq.RamanResponse.from_function(spec, HC.fraction, "cut HC")
    ratio = sq.noise_factor(cut_resp, ts, T) / sq.noise_factor(HC, ts, T)
    assert sq.noise_share_below(HC, ts, T, cut) == pytest.approx(ratio,
                                                                rel=1e-6)


def test_law_correction_range_of_eq_s6():
    # q-bar = 1.003 to 1.010 at 300 K and 1.04 to 1.15 at 77 K for HC and
    # LA, 118 to 250 fs. Here 1.0026 to 1.0106 and 1.039 to 1.153.
    vals = {T: [sq.law_correction(sq.silica_response(m), w, T)
                for m in ("hc", "la") for w in (118e-15, 250e-15)]
            for T in (300.0, 77.0)}
    assert min(vals[300.0]) == pytest.approx(1.003, abs=1e-3)
    assert max(vals[300.0]) == pytest.approx(1.010, abs=1e-3)
    assert min(vals[77.0]) == pytest.approx(1.04, abs=5e-3)
    assert max(vals[77.0]) == pytest.approx(1.15, abs=5e-3)
    assert all(v >= 1.0 for v in vals[300.0] + vals[77.0])
    # it is exactly G over the law
    G = sq.noise_factor(HC, 131e-15, 300.0)
    law = sq.noise_factor_from_shock_time(sq.shock_time(HC, 131e-15), 300.0)
    assert sq.law_correction(HC, 131e-15, 300.0) == pytest.approx(G / law,
                                                                  rel=1e-12)
    with pytest.raises(ValueError):
        sq.law_correction(HC, 131e-15, 0.0)


def test_boson_part_spectrum_against_direct_transform():
    tb = 96e-15
    for f in (0.5e12, 2.9e12, 10e12):
        w = 2 * np.pi * f

        def h(t):
            return (2 * tb - t) / tb ** 2 * np.exp(-t / tb)
        re = quad(lambda t: h(t) * np.cos(w * t), 0, 60 * tb, limit=400)[0]
        im = quad(lambda t: h(t) * np.sin(w * t), 0, 60 * tb, limit=400)[0]
        got = complex(raman._boson_spectrum(np.array([w]))[0])
        assert got == pytest.approx(complex(re, im), abs=1e-9)


def test_lin_agrawal_parts_add_up_and_boson_share():
    la = sq.silica_response("la")
    main, boson = sq.lin_agrawal_parts()
    assert main.fraction + boson.fraction == pytest.approx(la.fraction)
    assert boson.fraction == pytest.approx(0.21 * la.fraction)
    shares = []
    for w in (118e-15, 131e-15, 180e-15, 245e-15):
        t = [sq.shock_time(r, w) for r in (la, main, boson)]
        G = [sq.noise_factor(r, w, 300.0) for r in (la, main, boson)]
        assert t[1] + t[2] == pytest.approx(t[0], rel=1e-9)
        assert G[1] + G[2] == pytest.approx(G[0], rel=1e-9)
        shares += [t[2] / t[0], G[2] / G[0]]
    # Section S4: the Boson-peak term gives 51 to 56 % of both
    assert 0.505 <= min(shares) and max(shares) <= 0.565
    # the Boson-peak gain peaks near 2.9 THz (Section S4)
    f = np.linspace(0.5e12, 8e12, 7501)
    im = boson.spectrum(2 * np.pi * f).imag
    assert f[np.argmax(im)] == pytest.approx(2.9e12, abs=0.1e12)


def test_bao_simulation_response_section_s7():
    # a Lorentzian line at 14 THz, 5 THz wide, f_R = 0.15: tau_R = 0.62
    # fs at 118 fs and G = 0.16 at 300 K; f_R = 0.22 gives 0.91 fs
    r = sq.RamanResponse.damped_oscillator(14e12, 5e12, 0.15, "Bao et al.")
    assert sq.shock_time(r, 118e-15) * 1e15 == pytest.approx(0.62, abs=5e-3)
    assert sq.noise_factor(r, 118e-15, 300.0) == pytest.approx(0.16,
                                                               abs=5e-3)
    r22 = r.with_fraction(0.22)
    assert sq.shock_time(r22, 118e-15) * 1e15 == pytest.approx(0.91,
                                                               abs=5e-3)


def test_bao_simulation_full_model_section_s7():
    # their simulation set (kappa 2.1 MHz, detuning 29 MHz, beta2, L, T_R)
    # with pump 1.38 times the least: R = 2.16, vacuum part 3 % below,
    # total 3.1 (300 K), 1.3 (0 K); 3.8 for f_R = 0.22
    TR, LEN, B2 = 40.96e-12, 9.4e-3, 22e-27
    d2 = B2 * LEN / TR * (2 * np.pi / TR) ** 2 / (2 * np.pi)
    comb = sq.SolitonComb(1 / TR, 2.1e6, 29e6, d2_hz=d2,
                          reference="Bao et al. simulation set")
    r = sq.RamanResponse.damped_oscillator(14e12, 5e12, 0.15, "Bao et al.")
    hot, cold = sq.soliton_timing_noise(comb, response=r,
                                        temperature=[300.0, 0.0],
                                        points=1024, check=False)
    assert hot.raman_to_vacuum == pytest.approx(2.16, abs=5e-3)   # 2.158
    assert hot.vacuum_change == pytest.approx(0.97, abs=5e-3)     # 0.969
    assert hot.total_over_vacuum_only == pytest.approx(3.1, abs=0.05)
    assert cold.total_over_vacuum_only == pytest.approx(1.3, abs=0.05)
    t22 = sq.soliton_timing_noise(comb, response=r.with_fraction(0.22),
                                  points=1024, check=False)
    assert t22.total_over_vacuum_only == pytest.approx(3.8, abs=0.05)


# --------------------------------------------------------------------
# laboratory numbers (Section S9)
# --------------------------------------------------------------------

def test_kerr_shift_from_gamma_jeong():
    # gamma = 2.75 /W/km, L = pi x 3 mm, FSR 21.96 GHz: g = 1.60e-3 rad/s
    g0 = sq.kerr_shift_from_gamma(2.75e-3, 1550e-9, 21.96e9, np.pi * 3e-3)
    assert 2 * np.pi * g0 == pytest.approx(1.60e-3, abs=5e-6)


def test_kerr_shift_from_gamma_agrees_with_n2_form():
    # gamma = n2 omega0 / (c A_eff), V_eff = A_eff L and n0 = the group
    # index c / (FSR L) make the two formulas the same
    lam, fsr, L, n2, A = 1550e-9, 21.96e9, np.pi * 3e-3, 2.6e-20, 60e-12
    w0 = 2 * np.pi * C / lam
    gamma = n2 * w0 / (C * A)
    ng = C / (fsr * L)
    a = sq.kerr_shift_from_gamma(gamma, lam, fsr, L)
    b = sq.kerr_shift_from_n2(n2, ng, A * L, lam)
    assert a == pytest.approx(b, rel=1e-12)


JEONG = dict(intrinsic_linewidth_hz=193.4e12 / 1.06e8,
             g0_hz=1.6e-3 / (2 * np.pi), wavelength_m=1550e-9,
             pump_power_w=0.040)


def test_soliton_window_jeong_fiber_reading():
    w = sq.soliton_window(detuning_hz=7.0e6, linewidth_hz=1.2e7 / (2 * np.pi),
                          **JEONG)
    assert w.least_power_w * 1e3 == pytest.approx(33, abs=0.5)      # 32.7
    lo, hi = w.linewidth_range_hz
    assert lo / 1e6 == pytest.approx(2.56, abs=5e-3)
    assert hi / 1e6 == pytest.approx(6.36, abs=5e-3)
    assert w.pump_squared == pytest.approx(1.24, abs=5e-3)
    assert w.pump_squared_needed == pytest.approx(5.94, abs=5e-3)
    assert w.holds is False
    assert w.least_absorbed_share == pytest.approx(0.82, abs=5e-3)  # 0.818
    assert w.largest_linewidth_hz / 1e6 == pytest.approx(8.1, abs=0.05)
    # 16 MHz needs at least 75 mW at any coupling: no range at 40 mW
    w16 = sq.soliton_window(detuning_hz=16e6, **JEONG)
    assert w16.least_power_w * 1e3 == pytest.approx(75, abs=0.5)
    assert w16.linewidth_range_hz is None
    # critical coupling with the physical pump: f^2 = 3.80
    wc = sq.soliton_window(detuning_hz=7.0e6,
                           linewidth_hz=2 * JEONG["intrinsic_linewidth_hz"],
                           **JEONG)
    assert wc.pump_squared == pytest.approx(3.80, abs=5e-3)


def test_soliton_window_jeong_absorbed_reading():
    w = sq.soliton_window(detuning_hz=7.0e6, linewidth_hz=1.2e7 / (2 * np.pi),
                          absorbed=True, **JEONG)
    assert w.holds is True
    assert w.fiber_power_w * 1e3 == pytest.approx(235, abs=1.0)    # 234.3
    lo, hi = w.linewidth_range_hz
    assert lo == pytest.approx(JEONG["intrinsic_linewidth_hz"])
    assert hi / 1e6 == pytest.approx(8.1, abs=0.05)
    w16 = sq.soliton_window(detuning_hz=16e6, absorbed=True, **JEONG)
    assert w16.linewidth_range_hz is None


def test_soliton_window_against_brute_force_and_pump_range():
    # scan the loaded linewidth and apply the two inequalities directly
    k0 = JEONG["intrinsic_linewidth_hz"]
    ok = []
    grid = np.linspace(k0 * 1.0001, 9e6, 4000)
    for k in grid:
        w = sq.soliton_window(detuning_hz=7.0e6, linewidth_hz=k, **JEONG)
        ok.append(w.holds)
        # the needed f^2 is soliton_pump_range(alpha)^2
        alpha = 2 * 7.0e6 / k
        if alpha > np.sqrt(3):
            assert w.pump_squared_needed == pytest.approx(
                sq.soliton_pump_range(alpha) ** 2, rel=1e-12)
    ok = np.array(ok)
    lo, hi = sq.soliton_window(detuning_hz=7.0e6, **JEONG).linewidth_range_hz
    step = grid[1] - grid[0]
    assert grid[ok].min() == pytest.approx(lo, abs=step)
    assert grid[ok].max() == pytest.approx(hi, abs=step)
    # the least power really is the least: 1 % less leaves no range
    least = sq.soliton_window(detuning_hz=7.0e6, **JEONG).least_power_w
    kw = dict(JEONG, pump_power_w=0.99 * least)
    assert sq.soliton_window(detuning_hz=7.0e6, **kw).linewidth_range_hz \
        is None
    kw = dict(JEONG, pump_power_w=1.01 * least)
    lo, hi = sq.soliton_window(detuning_hz=7.0e6, **kw).linewidth_range_hz
    assert lo < 2 * JEONG["intrinsic_linewidth_hz"] < hi


def test_soliton_window_checks_inputs():
    with pytest.raises(ValueError):
        sq.soliton_window(detuning_hz=-1.0, **JEONG)
    with pytest.raises(ValueError, match="exceed"):
        sq.soliton_window(detuning_hz=7e6, linewidth_hz=1e6, **JEONG)


# --------------------------------------------------------------------
# the self-frequency shift in closed form (Section S10)
# --------------------------------------------------------------------

def _liu_shift_sample():
    # Ref. [19]: kappa 27 MHz, 94.6 fs pulses (tau_s = 53.7 fs), D2 63.3
    # kHz, 19.6 GHz; the detuning follows from the width
    ts = 94.6e-15 / 1.763
    D1, D2 = 2 * np.pi * 19.6e9, 2 * np.pi * 63.3e3
    dw = D2 / (2 * D1 ** 2 * ts ** 2)
    return sq.SolitonComb(19.6e9, 27e6, dw / (2 * np.pi), d2_hz=63.3e3,
                          reference="Liu et al., Suppl. S10")


def test_shift_estimate_silicon_nitride():
    comb = _liu_shift_sample()
    lam = 1550e-9
    shift = -4.9e-9 * C / lam ** 2
    t = sq.shock_time_from_shift_estimate(comb, shift)
    assert t * 1e15 == pytest.approx(0.38, abs=0.01)                # 0.386
    # at the 131.6 fs width of the comb (HC shape): about 0.45 fs
    scale = sq.shock_time(HC, 131.6e-15) / sq.shock_time(HC, comb.width)
    assert t * scale * 1e15 == pytest.approx(0.45, abs=0.005)       # 0.452
    # 0.64 and 0.73 fs predict 6.94 and 7.92 nm; the paper rounds the
    # 0.45 fs step first and prints 7.0 and 8.0
    for tr, nm in ((0.64e-15, 7.0), (0.73e-15, 8.0)):
        s = sq.raman_shift_estimate(comb, tr / scale)
        assert -s * lam ** 2 / C * 1e9 == pytest.approx(nm, abs=0.1)
    # round trip
    assert sq.raman_shift_estimate(comb, t) == pytest.approx(shift, rel=1e-12)


@pytest.mark.parametrize("name", ["A", "B"])
def test_shift_estimate_against_full_model(name):
    # the closed form neglects the shift's effect on the soliton; for
    # these devices it agrees with the full model within 5 %
    comb = _device(name)
    for tr in (0.5e-15, 1.8e-15, 2.49e-15):
        r = sq.scaled_to_shock_time(HC, tr, comb.width)
        t = sq.soliton_timing_noise(comb, response=r, points=512,
                                    check=False)
        est = sq.raman_shift_estimate(comb, tr)
        assert est < 0
        assert t.frequency_shift_hz / est == pytest.approx(1.0, abs=0.05)


# --------------------------------------------------------------------
# Section S7: temperature and loss rate, device A, 2.49 fs
# --------------------------------------------------------------------

def test_temperature_series_device_a():
    comb = _device("A")
    r = sq.scaled_to_shock_time(HC, 2.49e-15, comb.width)
    temps = [0, 4, 20, 50, 77, 100, 150, 200, 250, 300, 350, 400]
    paper = [1.47, 1.47, 1.50, 1.76, 2.08, 2.38, 3.06, 3.76, 4.46, 5.17,
             5.89, 6.60]
    res = sq.soliton_timing_noise(comb, response=r, temperature=temps,
                                  points=512, check=False)
    got = [x.total_over_vacuum_only for x in res]
    # the paper rounds to 0.01; with Table 1's rounded detuning (9.5
    # linewidths) the values agree within 0.2 % (1.756 against 1.76)
    assert got == pytest.approx(paper, rel=2e-3, abs=5e-3)


def test_loss_rate_series_device_a():
    # fixed detuning and D2; R and V/V0 at seven linewidths
    base = _device("A")
    d2 = base.d2_rad / (2 * np.pi)
    rows = [(1.05e6, 7.92, 0.615), (1.5e6, 6.53, 0.741), (2.1e6, 5.19, 0.836),
            (3.0e6, 3.91, 0.905), (4.2e6, 2.92, 0.945), (6.0e6, 2.11, 0.969),
            (8.4e6, 1.54, 0.982)]
    for k, R, V in rows:
        comb = sq.SolitonComb(21.9e9, k, base.detuning_hz, d2_hz=d2,
                              reference="Suppl. S7, loss rate")
        r = sq.scaled_to_shock_time(HC, 2.49e-15, comb.width)
        t = sq.soliton_timing_noise(comb, response=r, points=512,
                                    check=False)
        assert t.raman_to_vacuum == pytest.approx(R, rel=3e-3)
        assert t.vacuum_change == pytest.approx(V, abs=2e-3)


# --------------------------------------------------------------------
# Section S14: device B, linewidth and detuning scans
# --------------------------------------------------------------------

def test_linewidth_scan_device_b():
    # detuning 9.0 MHz, kappa/2pi = 0.8, 1.6, 2.4, 3.2 MHz: totals
    # relative to the vacuum-only level at 0.8 MHz
    base = _device("B", g0_hz=1e-3, wavelength_m=1550e-9)
    d2 = base.d2_rad / (2 * np.pi)
    paper = {1.8e-15: [5.75, 1.72, 0.85, 0.53],
             2.49e-15: [7.09, 2.15, 1.05, 0.64],
             2.7e-15: [7.43, 2.27, 1.11, 0.67]}
    for tr, expect in paper.items():
        ref, got = None, []
        for k in (0.8e6, 1.6e6, 2.4e6, 3.2e6):
            comb = sq.SolitonComb(9.4e9, k, 9.0e6, d2_hz=d2, g0_hz=1e-3,
                                  wavelength_m=1550e-9, reference="S14")
            t = sq.soliton_timing_noise(
                comb, response=sq.scaled_to_shock_time(HC, tr, comb.width),
                points=512, check=False)
            ref = ref or t.low_offset_coefficient_vacuum_only
            got.append(t.low_offset_coefficient / ref)
            if k == 2.4e6:
                k24 = t.total_over_vacuum_only
        assert got == pytest.approx(expect, abs=5e-3)
        # Section S5: B at 2.4 MHz, 0.20.0 and the paper's own code
        s5 = {1.8e-15: 2.7644, 2.49e-15: 3.4101, 2.7e-15: 3.6015}[tr]
        assert k24 == pytest.approx(s5, rel=1e-3)


def test_detuning_scan_device_b():
    comb = _device("B", g0_hz=1e-3, wavelength_m=1550e-9)
    det = [2.25e6, 3.18e6, 4.50e6, 6.36e6, 9.00e6, 12.72e6, 17.99e6]
    s = sq.detuning_scan(comb, det, 2.49e-15, points=512, check=False)
    assert s.soliton_widths_s * 1e15 == pytest.approx(
        [490, 412, 346, 291, 245, 206, 173], abs=0.6)
    assert s.total_over_vacuum_only == pytest.approx(
        [2.86, 3.59, 4.57, 5.80, 7.09, 7.79, 7.09], abs=6e-3)
    # the ends, as cross-checked in Section S5 (0.20.0: 2.8641, 7.0890;
    # the paper's own code: 2.8649, 7.0886)
    assert s.total_over_vacuum_only[0] == pytest.approx(2.8645, rel=5e-4)
    assert s.total_over_vacuum_only[-1] == pytest.approx(7.0888, rel=5e-4)
    # from the smallest to the largest detuning the vacuum-only noise
    # rises 3.2 times and the full model 7.5 to 9.7 times
    rise = s.vacuum_only_coefficient[-1] / s.vacuum_only_coefficient[0]
    assert rise == pytest.approx(3.2, abs=0.05)
    full = s.total_coefficient[-1] / s.total_coefficient[0]
    assert 7.5 <= full <= 9.7


def test_detuning_scan_without_g0_gives_ratios_only():
    comb = _device("B")
    s = sq.detuning_scan(comb, [9.0e6], 1.8e-15, points=512, check=False)
    assert s.vacuum_only_coefficient is None
    assert s.total_over_vacuum_only[0] == pytest.approx(5.7448, rel=5e-4)


PAPER_SCAN = {1.8: [2.35, 2.88, 3.61, 4.58, 5.74, 6.81, 7.06],
              2.49: [2.86, 3.59, 4.57, 5.80, 7.09, 7.79, 7.09],
              2.7: [3.02, 3.81, 4.86, 6.15, 7.43, 7.97, 7.00]}


def test_scan_rejection_chance_section_s14():
    # the paper drew 1000 data sets per case: noncentrality 51 to 53 and
    # 100 % with five readings and 10 % error; 64 to 67 % with 20 %;
    # 84 to 96 % with all seven and 20 %. The exact values here are 50.7
    # to 52.7, >= 99.99 %; 63.2 to 65.7 %; 83.7 to 95.4 %, inside the
    # sampling error of 1000 sets (about 1.5 %)
    lam, five, seven = [], [], []
    for r in PAPER_SCAN.values():
        a = sq.scan_rejection_chance(r[:5], 0.10)
        lam.append(a.noncentrality)
        assert a.chance > 0.9999 and a.degrees_of_freedom == 4
        five.append(sq.scan_rejection_chance(r[:5], 0.20).chance)
        seven.append(sq.scan_rejection_chance(r, 0.20).chance)
    assert min(lam) == pytest.approx(51, abs=0.5)
    assert max(lam) == pytest.approx(53, abs=0.5)
    assert 0.64 - 0.03 <= min(five) and max(five) <= 0.67 + 0.03
    assert 0.84 - 0.03 <= min(seven) and max(seven) <= 0.96 + 0.03


def test_scan_rejection_chance_against_simulation_and_hand_calc():
    r = PAPER_SCAN[2.49][:5]
    t = sq.scan_rejection_chance(r, 0.2, simulations=200000, seed=7)
    se = np.sqrt(t.chance * (1 - t.chance) / 200000)
    assert abs(t.simulated - t.chance) < 4 * se
    # unequal errors
    e = [0.1, 0.15, 0.2, 0.25, 0.3]
    u = sq.scan_rejection_chance(r, e, simulations=200000, seed=8)
    se = np.sqrt(u.chance * (1 - u.chance) / 200000)
    assert abs(u.simulated - u.chance) < 4 * se
    # two readings: lambda = (ln r1 - ln r2)^2 / (2 sigma^2), one degree
    # of freedom; the chance is P(|z + sqrt(lambda)| > z_crit)
    from scipy.stats import norm
    s = sq.scan_rejection_chance([2.0, 3.0], 0.1, level=0.05)
    lam = np.log(1.5) ** 2 / (2 * 0.01)
    assert s.noncentrality == pytest.approx(lam, rel=1e-12)
    zc = norm.isf(0.025)
    hand = norm.sf(zc - np.sqrt(lam)) + norm.cdf(-zc - np.sqrt(lam))
    assert s.chance == pytest.approx(hand, rel=1e-9)
    # identical models can only be rejected by chance
    assert sq.scan_rejection_chance([3, 3, 3], 0.1).chance == pytest.approx(
        0.01)


def test_scan_rejection_chance_checks_inputs():
    with pytest.raises(ValueError):
        sq.scan_rejection_chance([2.0], 0.1)
    with pytest.raises(ValueError):
        sq.scan_rejection_chance([2.0, -1.0], 0.1)
    with pytest.raises(ValueError):
        sq.scan_rejection_chance([2.0, 3.0], 0.0)
    with pytest.raises(ValueError):
        sq.scan_rejection_chance([2.0, 3.0], 0.1, level=1.5)


# --------------------------------------------------------------------
# Section S12: more mode crossings ("below the pump" = lower optical
# frequency = negative offsets here, as the revised paper now states)
# --------------------------------------------------------------------

@pytest.mark.parametrize("offset,shift,expect", [
    (-1e12, -1, (0.987, 0.997, 0.984)),
    (-1e12, 1, (1.009, 1.002, 1.011)),
    (-1e12, 3, (1.018, 1.005, 1.022)),
    (1.5e12, -3, (0.993, 0.999, 0.992)),
    (1.5e12, 3, (1.005, 1.001, 1.005)),
    (-2.5e12, -3, (1.002, 1.000, 1.002)),
    (-2.5e12, 3, (0.998, 1.000, 0.998)),
    (-0.5e12, 10, (0.960, 1.008, 0.966)),
    (-1e12, 10, (1.018, 1.009, 1.025))])
def test_more_mode_crossings_section_s12(offset, shift, expect):
    comb = _device("A")
    r = sq.scaled_to_shock_time(HC, 2.49e-15, comb.width)
    base = sq.soliton_timing_noise(comb, response=r, points=512, check=False)
    t = sq.soliton_timing_noise(comb, response=r, points=512, check=False,
                                mode_shifts=[(offset, shift * 2.1e6)])
    got = (t.vacuum_change / base.vacuum_change,
           t.raman_to_vacuum / base.raman_to_vacuum,
           t.total_over_vacuum_only / base.total_over_vacuum_only)
    assert got == pytest.approx(expect, abs=1e-3)   # worst 5.5e-4


def test_strong_crossing_half_terahertz_below_destroys_soliton():
    # Section S12: -10 kappa at 0.5 THz below the pump destroys the
    # soliton in the paper's model; here the solver refuses too
    comb = _device("A")
    r = sq.scaled_to_shock_time(HC, 2.49e-15, comb.width)
    with pytest.raises(RuntimeError, match="did not converge"):
        sq.soliton_timing_noise(comb, response=r, points=512, check=False,
                                mode_shifts=[(-0.5e12, -10 * 2.1e6)])
