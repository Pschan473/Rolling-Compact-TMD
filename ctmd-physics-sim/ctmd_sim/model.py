"""3-DOF rolling/sliding CTMD model: q = [x, phi, theta].

x     platform displacement relative to the base [m]
phi   rolling angle of the cylinder axis about the track centre, from downward vertical [rad]
theta absolute spin of the absorber, positive in the same sense as phi [rad]
Rolling without slip: v_s = rho*phidot + r*thetadot = 0  <=>  theta = -kappa*phi (thesis Eq. theta).

Equations (derivation/derive_3dof.py proves they equal Lagrange's equations and,
under no-slip, the thesis Eqs. eomx/eomphi):
  x    : M(xdd+a) + m aGx + C xd + K x + F_rail = 0
  phi  : m rho (aGx cos phi + aGy sin phi) + m g rho sin phi - rho Ft = 0
  theta: -m e (aGx cos th + aGy sin th) + I_G thdd - m g e sin th - r Ft - Mc = 0
  N    : N = -Fx sin phi + Fy cos phi,  F = m (aGx, aGy + g)   (track -> absorber)
  stick: rho phidd + r thdd = 0        (Ft = constraint force)
  slip : Ft = -mu_k sgn(v_s) N
Ft is the tangential contact force on the absorber along e_t = (cos phi, sin phi).
Mc is the contact couple on the absorber (moment about the axis C of the contact
pressure distribution beyond the point force at P). The track does not rotate, so Mc
does work only on theta (a pure couple leaves the resultant m(a_G - g) unchanged):
  Mc = -c_th*thetadot - delta_rr*N*tanh(thetadot/omega_eps),
  c_th = c_phi/kappa^2  -> equals the thesis term c_phi*phidot exactly when rolling
  (theta = -kappa*phi gives Q_phi = -kappa*Mc = -c_phi*phidot).
"""
import numpy as np
from .params import G

MODE_STICK, MODE_SLIP = 0, 1


def _consts(sys):
    a = sys.ab
    return dict(M=sys.pr.M, K=sys.pr.K, C=sys.pr.C, Fc=sys.pr.F_c, lock=sys.pr.locked, m=a.m_a, IG=a.I_G, rho=a.rho,
                r=a.r_o, e=a.e, kap=a.kappa, c_th=sys.ct.c_phi / a.kappa**2,
                mu_k=sys.ct.mu_k, mu_s=sys.ct.mu_s, d_rr=sys.ct.delta_rr,
                w_eps=sys.ct.omega_eps, v_eps=sys.ct.v_eps)


def accelerations(y, acc_base, P, mode, slip_dir=0.0):
    """Solve for [xdd, phidd, thdd, Ft, N] given state y=[x,phi,th,xd,phid,thd].

    P is the dict from _consts. mode: MODE_STICK or MODE_SLIP. slip_dir is the sign of
    the slip velocity during the current slip phase (friction = -mu_k*slip_dir*N).
    """
    x, ph, th, xd, pd, td = y
    M, m, IG, rho, r, e = P['M'], P['m'], P['IG'], P['rho'], P['r'], P['e']
    a = acc_base
    cph, sph, cth, sth = np.cos(ph), np.sin(ph), np.cos(th), np.sin(th)
    hx = -rho * sph * pd**2 + e * sth * td**2
    hy = rho * cph * pd**2 - e * cth * td**2
    Mc_v = -P['c_th'] * td
    s_rr = np.tanh(td / P['w_eps']) if P['d_rr'] > 0 else 0.0
    F_rail = P['Fc'] * np.tanh(xd / P['v_eps']) if P['Fc'] > 0 else 0.0
    A = np.zeros((5, 5)); b = np.zeros(5)
    # unknowns z = [xdd, phidd, thdd, Ft, N]
    A[0, :3] = [M + m, m * rho * cph, -m * e * cth]
    b[0] = -M * a - m * (a + hx) - P['C'] * xd - P['K'] * x - F_rail
    if P['lock']:
        A[0, :] = [1.0, 0, 0, 0, 0]; b[0] = 0.0
    A[1, :] = [m * rho * cph, m * rho**2, -m * rho * e * np.cos(ph - th), -rho, 0.0]
    b[1] = -m * rho * (cph * (a + hx) + sph * hy) - m * G * rho * sph
    A[2, :] = [-m * e * cth, -m * e * rho * np.cos(ph - th), m * e**2 + IG, -r, P['d_rr'] * s_rr]
    b[2] = m * e * (cth * (a + hx) + sth * hy) + m * G * e * sth + Mc_v
    A[3, :] = [m * sph, 0.0, m * e * np.sin(th - ph), 0.0, 1.0]
    b[3] = m * G * cph - m * sph * (a + hx) + m * cph * hy
    if mode == MODE_STICK:
        A[4, 1], A[4, 2] = rho, r
        b[4] = 0.0
    else:
        # within a slip phase the friction direction is fixed (smooth vector field);
        # the event v_s = 0 ends the phase (hybrid-system formulation)
        A[4, 3], A[4, 4] = 1.0, P['mu_k'] * slip_dir
        b[4] = 0.0
    z = np.linalg.solve(A, b)
    return z


def contact_newton(y, z, acc_base, P):
    """Contact force from Newton's law on the absorber (independent of the solve) -> (Ft, N)."""
    x, ph, th, xd, pd, td = y
    xdd, pdd, tdd = z[:3]
    rho, e, m = P['rho'], P['e'], P['m']
    aGx = xdd + acc_base + rho * (np.cos(ph) * pdd - np.sin(ph) * pd**2) - e * (np.cos(th) * tdd - np.sin(th) * td**2)
    aGy = rho * (np.sin(ph) * pdd + np.cos(ph) * pd**2) - e * (np.sin(th) * tdd + np.cos(th) * td**2)
    Fx, Fy = m * aGx, m * (aGy + G)
    return Fx * np.cos(ph) + Fy * np.sin(ph), -Fx * np.sin(ph) + Fy * np.cos(ph)


def energy(y, P):
    """Mechanical energy in the base frame: T(relative velocities) + V. [J]"""
    x, ph, th, xd, pd, td = y
    M, m, IG, rho, e = P['M'], P['m'], P['IG'], P['rho'], P['e']
    vx = xd + rho * np.cos(ph) * pd - e * np.cos(th) * td
    vy = rho * np.sin(ph) * pd - e * np.sin(th) * td
    T = 0.5 * M * xd**2 + 0.5 * m * (vx**2 + vy**2) + 0.5 * IG * td**2
    V = 0.5 * P['K'] * x**2 + m * G * (-rho * np.cos(ph) + e * np.cos(th))
    return T + V


def powers(y, z, acc_base, P):
    """(dissipated power >= 0, power input by the base inertial load) [W]."""
    x, ph, th, xd, pd, td = y
    Ft, N = z[3], z[4]
    vs = P['rho'] * pd + P['r'] * td
    Mc = -P['c_th'] * td - (P['d_rr'] * N * np.tanh(td / P['w_eps']) if P['d_rr'] > 0 else 0.0)
    F_rail = P['Fc'] * np.tanh(xd / P['v_eps']) if P['Fc'] > 0 else 0.0
    P_diss = P['C'] * xd**2 + F_rail * xd - Mc * td - Ft * vs
    m, rho, e = P['m'], P['rho'], P['e']
    if P['lock']:
        return P_diss, 0.0
    P_base = -acc_base * ((P['M'] + m) * xd + m * (rho * np.cos(ph) * pd - e * np.cos(th) * td))
    return P_diss, P_base
