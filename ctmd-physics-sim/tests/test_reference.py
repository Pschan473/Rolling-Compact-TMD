"""Verification suite for the reference core. Run: python -m pytest -q"""
import numpy as np
import pytest
from ctmd_sim import lab_absorber, lab_system, LAB_GROUPS, simulate, Excitation, analysis
from ctmd_sim.params import Absorber, Primary, Contact, System, G
from ctmd_sim.model import accelerations, contact_newton, _consts, MODE_STICK, MODE_SLIP

# Thesis Table B.2: (D, mu, pos) -> e[mm], I_G[1e-4], f0, eta, mu%, mu_eff%
B2 = """100 3 Above 1.09 4.945 1.169 0.689 3.03 2.09
100 3 Center 0.00 4.938 1.213 0.681 3.03 2.07
100 3 Below -1.09 4.945 1.257 0.671 3.03 2.04
100 4 Above 2.08 5.193 1.167 0.744 4.03 3.00
100 4 Center 0.00 5.173 1.256 0.730 4.03 2.94
100 4 Below -2.08 5.193 1.346 0.713 4.03 2.87
100 5 Above 3.08 5.287 1.152 0.788 5.05 3.98
100 5 Center 0.00 5.250 1.289 0.770 5.05 3.89
100 5 Below -3.08 5.287 1.431 0.746 5.05 3.77
120 3 Above 3.87 6.937 1.160 0.714 3.13 2.24
120 3 Center 0.00 6.830 1.280 0.692 3.13 2.17
120 3 Below -3.87 6.937 1.399 0.661 3.13 2.07
120 4 Above 4.98 7.177 1.160 0.763 4.05 3.09
120 4 Center 0.00 7.052 1.321 0.738 4.05 2.99
120 4 Below -4.98 7.177 1.488 0.701 4.05 2.84
120 5 Above 5.71 7.382 1.163 0.801 5.09 4.08
120 5 Center 0.00 7.245 1.354 0.775 5.09 3.95
120 5 Below -5.71 7.382 1.558 0.737 5.09 3.75
140 3 Above 6.81 10.208 1.167 0.708 3.14 2.22
140 3 Center 0.00 9.886 1.330 0.677 3.14 2.12
140 3 Below -6.81 10.208 1.493 0.625 3.14 1.96
140 4 Above 8.52 10.307 1.165 0.763 4.04 3.08
140 4 Center 0.00 9.946 1.380 0.728 4.04 2.94
140 4 Below -8.52 10.307 1.606 0.668 4.04 2.70
140 5 Above 9.59 10.395 1.166 0.803 5.03 4.04
140 5 Center 0.00 10.013 1.417 0.768 5.03 3.87
140 5 Below -9.59 10.395 1.694 0.706 5.03 3.56"""


@pytest.mark.parametrize('row', B2.splitlines())
def test_thesis_table_B2(row):
    D, mu, pos, e, IG, f0, eta, mupc, mueff = row.split()
    a = lab_absorber(int(D), int(mu), pos)
    M = 12.356
    assert round(a.e * 1e3, 2) == pytest.approx(float(e), abs=0.006)
    assert round(a.I_G * 1e4, 3) == pytest.approx(float(IG), abs=6e-4)
    assert a.f0 == pytest.approx(float(f0), abs=6e-4)
    assert a.eta == pytest.approx(float(eta), abs=6e-4)
    assert 100 * a.m_a / M == pytest.approx(float(mupc), abs=6e-3)
    assert 100 * a.m_eq / M == pytest.approx(float(mueff), abs=6e-3)


def locked(sys):
    """Primary effectively locked (very stiff, very heavy): absorber alone."""
    return sys.with_(locked=True)


def period_from_turning(res, idx=1):
    tc = analysis.response_frequency(res.t, res.y[idx])
    return tc


def test_energy_conservation_no_slip_large_amplitude():
    s = lab_system(120, 5, 'Above', zeta_phi=0.0).with_(C=0.0)
    r = simulate(s, Excitation('free'), 20.0, [0.03, np.deg2rad(60), 0, 0, 0, 0])
    assert r.stopped is None
    from ctmd_sim.model import energy
    E_rest = energy(np.zeros(6), _consts(s))
    rel = np.max(np.abs(r.E - r.E[0])) / (r.E[0] - E_rest)
    assert rel < 1e-8
    assert r.balance_error < 1e-8


def test_energy_balance_with_damping_and_base_excitation():
    s = lab_system(100, 4, 'Above')
    exc = Excitation('harmonic', X=0.0015, f=1.10, ramp_cycles=3)
    r = simulate(s, exc, 30.0, np.zeros(6))
    assert r.balance_error < 1e-7
    assert r.D[-1] > 0 and r.W[-1] > 0


def test_contact_forces_match_newton_on_absorber():
    s = lab_system(140, 5, 'Below', mu_s=0.4, mu_k=0.3, no_slip=False)
    P = _consts(s)
    rng = np.random.default_rng(1)
    for _ in range(20):
        y = rng.normal(size=6) * [0.02, 0.5, 0.5, 0.1, 1, 1]
        for mode in (MODE_STICK, MODE_SLIP):
            z = accelerations(y, 0.3, P, mode, 1.0)
            Ft, N = contact_newton(y, z, 0.3, P)
            assert Ft == pytest.approx(z[3], rel=1e-10, abs=1e-12)
            assert N == pytest.approx(z[4], rel=1e-10, abs=1e-12)


def test_high_friction_slip_model_equals_no_slip_model():
    base = lab_system(100, 4, 'Above')
    exc = Excitation('harmonic', X=0.0015, f=1.12, ramp_cycles=2)
    r1 = simulate(base, exc, 15.0, np.zeros(6))
    r2 = simulate(base.with_(no_slip=False, mu_s=50.0, mu_k=50.0), exc, 15.0, np.zeros(6))
    assert not r2.events
    assert np.max(np.abs(r1.y - r2.y)) < 1e-9


def test_frictionless_centered_cylinder_is_point_pendulum_and_spin_is_free():
    ab = Absorber(R=0.168, r_o=0.053, r_i=0.0, m_c=0.5, m_r=0.0, m_e=0.0, a=0, b=0, L_r=0, h=0.0)
    s = locked(System(ab, Primary(M=12.356, K=667.7, C=0.0), Contact(c_phi=0.0, mu_s=0.0, mu_k=0.0, no_slip=False)))
    w_spin = 3.0
    r = simulate(s, Excitation('free'), 6.0, [0, np.deg2rad(2), 0, 0, 0, w_spin], dt_out=0.001)
    assert np.max(np.abs(r.y[5] - w_spin)) < 1e-9          # spin decoupled when e=0, mu=0
    f = analysis.response_frequency(r.t, r.y[1])
    f_pend = np.sqrt(G / ab.rho) / (2 * np.pi)             # small-amplitude simple pendulum of length rho
    assert f == pytest.approx(f_pend * (1 - (np.deg2rad(2)**2) / 16), rel=2e-4)
    assert r.balance_error < 1e-8


def test_solid_cylinder_rolling_frequency_classical():
    ab = Absorber(R=0.168, r_o=0.053, r_i=0.0, m_c=0.5, m_r=0.0, m_e=0.0, a=0, b=0, L_r=0, h=0.0)
    assert ab.f0 == pytest.approx(np.sqrt(2 * G / (3 * ab.rho)) / (2 * np.pi), rel=1e-12)


@pytest.mark.parametrize('pos', ['Above', 'Center', 'Below'])
def test_fNL_quadrature_vs_time_domain(pos):
    s = locked(lab_system(120, 5, pos, zeta_phi=0.0))
    for A in (10, 45, 75):
        fq = analysis.f_nl_quadrature(s.ab, np.deg2rad(A))
        r = simulate(s, Excitation('free'), 12.0, [0, np.deg2rad(A), 0, 0, 0, 0], dt_out=0.0005)
        ft = analysis.response_frequency(r.t, r.y[1])
        assert ft == pytest.approx(fq, rel=2e-5)


def test_thesis_section_334_example():
    """100 mm 3 % Above: T_NL = 0.856 s at 10 deg; f_NL = 1.122 Hz at 60 deg (thesis 3.3.4)."""
    a = lab_absorber(100, 3, 'Above')
    assert 1 / analysis.f_nl_quadrature(a, np.deg2rad(10)) == pytest.approx(0.856, abs=6e-4)
    assert analysis.f_nl_quadrature(a, np.deg2rad(60)) == pytest.approx(1.122, abs=6e-4)


def test_linear_modes_match_small_amplitude_nonlinear_response():
    s = lab_system(100, 4, 'Above', zeta_phi=0.0).with_(C=0.0)
    r = simulate(s, Excitation('free'), 400.0, [1e-4, 0, 0, 0, 0, 0], dt_out=0.01)
    x = r.y[0] * np.hanning(r.t.size)
    X = np.abs(np.fft.rfft(x, 8 * x.size)); f = np.fft.rfftfreq(8 * x.size, 0.01)
    from scipy.signal import find_peaks
    pk, _ = find_peaks(X, height=0.05 * X.max())
    fl = analysis.linear_modes(s)
    for fm in fl:
        assert np.min(np.abs(f[pk] - fm)) < 0.003


def test_vanishing_absorber_gives_sdof():
    s = lab_system(100, 4, 'Above').with_(m_c=1e-9, m_r=0.0, m_e=0.0, c_phi=0.0)
    r = simulate(s, Excitation('free'), 5.0, [0.01, 0.1, 0, 0, 0, 0], dt_out=0.01)
    M, K, C = s.pr.M, s.pr.K, s.pr.C
    wn = np.sqrt(K / M); z = C / (2 * np.sqrt(K * M)); wd = wn * np.sqrt(1 - z**2)
    xa = 0.01 * np.exp(-z * wn * r.t) * (np.cos(wd * r.t) + z * wn / wd * np.sin(wd * r.t))
    assert np.max(np.abs(r.y[0] - xa)) < 1e-8


def test_slip_dissipation_positive_and_balance():
    s = lab_system(100, 4, 'Above', mu_s=0.05, mu_k=0.04, no_slip=False)
    exc = Excitation('harmonic', X=0.0015, f=1.16, ramp_cycles=2)
    r = simulate(s, exc, 20.0, np.zeros(6))
    assert any(ev[1] == 'stick->slip' for ev in r.events)
    assert r.balance_error < 1e-7
    assert np.all(np.diff(r.D) >= -1e-12)
    vs = s.ab.rho * r.y[4] + s.ab.r_o * r.y[5]
    assert np.max(np.abs(vs[r.mode == 0])) < 1e-8          # stick phases really roll
    # in slip phases friction opposes slip and equals mu_k N
    sl = (r.mode == 1) & (np.abs(vs) > 1e-6)
    assert np.allclose(r.Ft[sl], -0.04 * np.sign(vs[sl]) * r.N[sl], rtol=1e-9)


def thesis_2dof_rhs(sys, exc):
    """Thesis Appendix A.6 explicit form, coded independently of ctmd_sim.model."""
    a = sys.ab; M, K, C = sys.pr.M, sys.pr.K, sys.pr.C
    m, rho, kap, e, IG, cphi = a.m_a, a.rho, a.kappa, a.e, a.I_G, sys.ct.c_phi

    def f(t, y):
        x, p, xd, pd = y
        A = rho * np.cos(p) + kap * e * np.cos(kap * p)
        B = rho * np.sin(p) - kap * e * np.sin(kap * p)
        Ad = -rho * np.sin(p) - kap**2 * e * np.sin(kap * p)
        J = m * (rho**2 + kap**2 * e**2 + 2 * rho * kap * e * np.cos((1 + kap) * p)) + IG * kap**2
        Jd = -2 * m * rho * kap * e * (1 + kap) * np.sin((1 + kap) * p)
        ag = exc.acc(t)
        Mm = np.array([[M + m, m * A], [m * A, J]])
        rhs = np.array([-C * xd - K * x - m * Ad * pd**2 - (M + m) * ag,
                        -cphi * pd - 0.5 * Jd * pd**2 - m * G * B - m * A * ag])
        acc = np.linalg.solve(Mm, rhs)
        return [xd, pd, acc[0], acc[1]]
    return f


@pytest.mark.parametrize('cfg', [(100, 4, 'Above'), (140, 5, 'Below'), (120, 3, 'Center')])
def test_reference_core_equals_thesis_appendix_A6(cfg):
    from scipy.integrate import solve_ivp
    s = lab_system(*cfg)
    exc = Excitation('harmonic', X=0.002, f=1.15, ramp_cycles=2)
    r = simulate(s, exc, 20.0, np.zeros(6), dt_out=0.01)
    sol = solve_ivp(thesis_2dof_rhs(s, exc), (0, 20), [0, 0, 0, 0], method='DOP853', rtol=1e-11, atol=1e-13,
                    t_eval=r.t)
    assert np.max(np.abs(sol.y[0] - r.y[0])) < 1e-9
    assert np.max(np.abs(sol.y[1] - r.y[1])) < 1e-8
    assert np.allclose(r.y[2], -s.ab.kappa * r.y[1], atol=1e-12)


def test_rolling_resistance_newton_and_energy():
    s = lab_system(120, 5, 'Above', mu_s=0.3, mu_k=0.25, no_slip=False, delta_rr=2e-4)
    P = _consts(s)
    rng = np.random.default_rng(7)
    for _ in range(10):
        y = rng.normal(size=6) * [0.02, 0.4, 0.4, 0.1, 1, 1]
        for mode in (MODE_STICK, MODE_SLIP):
            z = accelerations(y, -0.2, P, mode, -1.0)
            Ft, N = contact_newton(y, z, -0.2, P)
            assert Ft == pytest.approx(z[3], rel=1e-10, abs=1e-12) and N == pytest.approx(z[4], rel=1e-10, abs=1e-12)
    r = simulate(s, Excitation('free'), 15.0, [0.04, 0, 0, 0, 0, 0])
    assert r.balance_error < 1e-7


def test_rail_coulomb_friction_linear_decay():
    """Bare SDOF with Coulomb rail friction only: amplitude drops by 4 F_c/K per cycle."""
    s = lab_system(100, 4, 'Center').with_(m_c=1e-9, m_r=0.0, m_e=0.0, c_phi=0.0, C=0.0, F_c=0.05, v_eps=1e-6)
    r = simulate(s, Excitation('free'), 6.0, [0.05, 0, 0, 0, 0, 0], dt_out=0.0005)
    x = r.y[0]
    from scipy.signal import find_peaks
    pk, _ = find_peaks(x)
    drop = -np.diff(x[pk])
    assert np.allclose(drop, 4 * 0.05 / s.pr.K, rtol=2e-3)
    assert r.balance_error < 1e-6
