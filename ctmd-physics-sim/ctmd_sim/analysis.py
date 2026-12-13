"""Analytical / semi-analytical quantities used for verification and interpretation."""
import numpy as np
from scipy.integrate import quad
from .params import G


def f_nl_quadrature(ab, phi_max):
    """Undamped absorber on a fixed structure: frequency at rolling amplitude phi_max
    (thesis Eq. tq with phi = phi_max sin s). Independent of the time integrator."""
    rho, kap, e, m, IG = ab.rho, ab.kappa, ab.e, ab.m_a, ab.I_G
    J = lambda p: m * (rho**2 + (kap * e)**2 + 2 * rho * kap * e * np.cos((1 + kap) * p)) + IG * kap**2
    V = lambda p: m * G * (-rho * np.cos(p) + e * np.cos(kap * p))

    def integrand(s):
        p = phi_max * np.sin(s)
        dV = V(phi_max) - V(p)
        if s > np.pi / 2 - 1e-9:   # limit: dV ~ B(phi_max) phi_max cos^2 s
            dV_over_c2 = m * G * (rho * np.sin(phi_max) - kap * e * np.sin(kap * phi_max)) * phi_max
            return phi_max * np.sqrt(J(phi_max) / (2 * dV_over_c2))
        return phi_max * np.cos(s) * np.sqrt(J(p) / (2 * dV))
    tq, _ = quad(integrand, 0, np.pi / 2, epsabs=1e-13, epsrel=1e-11, limit=200)
    return 1.0 / (4 * tq)


def linear_matrices(sys):
    a, M = sys.ab, sys.pr.M
    m = a.m_a
    Ml = np.array([[M + m, m * a.A0], [m * a.A0, a.J0]])
    Cl = np.diag([sys.pr.C, sys.ct.c_phi])
    Kl = np.diag([sys.pr.K, a.k_phi])
    return Ml, Cl, Kl


def linear_modes(sys):
    Ml, _, Kl = linear_matrices(sys)
    w2 = np.sort(np.linalg.eigvals(np.linalg.solve(Ml, Kl)).real)
    return np.sqrt(w2) / (2 * np.pi)


def linear_frf(sys, f):
    """Absolute platform acceleration / base acceleration of the linearised no-slip model."""
    Ml, Cl, Kl = linear_matrices(sys)
    m = sys.ab.m_a
    F = -np.array([sys.pr.M + m, m * sys.ab.A0])
    H = np.empty(len(f), complex)
    for i, fi in enumerate(f):
        w = 2 * np.pi * fi
        q = np.linalg.solve(-w**2 * Ml + 1j * w * Cl + Kl, F)
        H[i] = 1 + (-w**2) * q[0]   # (xdd + a)/a with a = 1
    return H


def response_frequency(t, x, t0=0.0):
    """Mean frequency from upward zero crossings of x(t) after t0 (linear interpolation)."""
    sel = t >= t0
    t, x = t[sel], x[sel] - np.mean(x[sel])
    i = np.where((x[:-1] < 0) & (x[1:] >= 0))[0]
    tc = t[i] - x[i] * (t[i + 1] - t[i]) / (x[i + 1] - x[i])
    return 1.0 / np.mean(np.diff(tc)) if tc.size > 1 else np.nan
