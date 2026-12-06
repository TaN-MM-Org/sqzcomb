"""Tests for 0.22: the truncated Wigner method for the whole comb
(`truncated_wigner`, `tw_mode_moments`)."""
import numpy as np
import pytest

import sqzcomb
from sqzcomb import (fluctuation_matrix, fock_operators, intracavity_covariance,
                     lle_evolve, steady_state, truncated_wigner,
                     tw_mode_moments)
from sqzcomb.lle import homogeneous_steady_states


def test_one_driven_mode_against_the_exact_master_equation():
    """One Kerr mode with about 4 photons and a Kerr shift of 0.2 per
    photon: the truncated-Wigner moments agree with the exact master
    equation within their statistical errors, and much better than the
    classical photon number does."""
    alpha, eps, F = 0.5, 0.2, 1.0
    f = F / np.sqrt(eps)
    cut = 60
    a, = fock_operators([cut])
    ad = a.conj().T
    H = alpha * (ad @ a) - (eps / 2) * (ad @ ad @ a @ a) \
        + 1j * (f * ad - np.conj(f) * a)
    rho = steady_state(H, [np.sqrt(2) * a], dims=[cut])
    mean = np.trace(rho @ a.toarray())
    n = np.trace(rho @ (ad @ a).toarray()).real
    aa = np.trace(rho @ (a @ a).toarray()) - mean ** 2
    psi0 = lle_evolve(np.array([0j]), F, alpha, t_end=30)
    s = truncated_wigner(psi0, F, alpha, eps, t_end=12, dt=0.01,
                         n_traj=20000, seed=1)
    m = tw_mode_moments(s, 0, 0)
    assert abs(m["n"] - n) < 4 * m["n_stderr"]
    assert abs(m["mean"] - mean) < 4 * m["mean_stderr"]
    assert abs(m["aa"] - aa) < 4 * m["aa_stderr"]
    n_classical = abs(psi0[0]) ** 2 / eps
    assert abs(n_classical - n) > 0.05
    assert abs(m["n"] - n) < abs(n_classical - n) / 3


def test_whole_comb_approaches_the_linearized_covariance():
    """A flat state below threshold on 16 modes with a tiny Kerr shift
    per photon: photon numbers and pair correlations of the sidebands
    against `intracavity_covariance`."""
    F, alpha, d2, n = 0.9, 0.3, -0.02, 16
    rho = homogeneous_steady_states(F, alpha)[0]
    psi0 = np.full(n, F / (1 + 1j * (alpha - rho)))
    M, modes = fluctuation_matrix(psi0, alpha, (d2,))
    V = intracavity_covariance(M, np.ones(n))
    idx = {int(k): i for i, k in enumerate(modes)}
    s = truncated_wigner(psi0, F, alpha, 1e-4, dispersion=(d2,),
                         t_end=12, dt=0.01, n_traj=4000, seed=2)
    for k in (1, 3, 7):
        r = tw_mode_moments(s, k, -k)
        n_lin = V[n + idx[k], n + idx[k]].real
        aa_lin = V[idx[k], n + idx[-k]]
        assert abs(r["n"] - n_lin) < 4.5 * r["n_stderr"], k
        assert abs(r["aa"] - aa_lin) < 4.5 * r["aa_stderr"], k


def test_vacuum_stays_vacuum():
    s = truncated_wigner(np.zeros(8, complex), 0.0, 0.0, 0.01, t_end=3,
                         n_traj=20000, seed=3)
    for k in (0, 2, -3):
        r = tw_mode_moments(s, k, -k)
        assert abs(r["n"]) < 4 * r["n_stderr"]
        assert abs(r["mean"]) < 4 * r["mean_stderr"]
        assert abs(r["aa"]) < 4 * r["aa_stderr"]
    # seeded: the same samples again
    s2 = truncated_wigner(np.zeros(8, complex), 0.0, 0.0, 0.01, t_end=3,
                          n_traj=20000, seed=3)
    assert np.array_equal(s.psi, s2.psi) and s.t_end == 3.0


def test_refusals_and_exports():
    psi = np.zeros(4, complex)
    with pytest.raises(ValueError, match="eps"):
        truncated_wigner(psi, 1.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="n_traj"):
        truncated_wigner(psi, 1.0, 0.0, 0.1, n_traj=1)
    with pytest.raises(ValueError, match="F\\(t\\)"):
        truncated_wigner(psi, lambda t: 1.0, 0.0, 0.1)
    with pytest.raises(ValueError, match="dt"):
        truncated_wigner(psi, 1.0, 0.0, 0.1, dt=0.0)
    s = truncated_wigner(psi, 0.0, 0.0, 0.1, t_end=0.1, n_traj=10)
    with pytest.raises(ValueError, match="not on the grid"):
        tw_mode_moments(s, 5)
    for name in ("truncated_wigner", "WignerSamples", "tw_mode_moments"):
        assert name in sqzcomb.__all__
    assert sqzcomb.__version__ == "0.22.0"
