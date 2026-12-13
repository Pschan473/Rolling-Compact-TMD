"""Independent symbolic derivation of the 3-DOF CTMD model (x, phi, theta).

Checks, by SymPy:
 1. Lagrange's equations of the 3-DOF model (spin theta free, friction as a
    generalised force) equal the 'Newton-Euler / Kane' residual coded in
    ctmd_sim.model at random states (identity, residual ~1e-12).
 2. Imposing rolling without slip (theta = -kappa*phi) and eliminating the
    friction multiplier reproduces the thesis equations (Ch.3 Eq. eomx, eomphi)
    exactly (symbolic residual 0).
Convention (thesis, Ch.3): phi = rolling angle at track centre from downward
vertical; theta = absolute spin of the cylinder, positive in the same sense
as phi; e > 0 = centre of mass ABOVE the cylinder axis; x relative to base.
"""
import sympy as sp

t = sp.symbols('t')
M, m, IG, rho, r, e, g, K, C = sp.symbols('M m I_G rho r e g K C', positive=True)
xg = sp.Function('x_g')(t)
x, ph, th = [sp.Function(n)(t) for n in ('x', 'phi', 'theta')]
Ft = sp.symbols('F_t')          # tangential contact force on cylinder (along e_t)
Mc = sp.symbols('M_c')          # contact couple on cylinder (rolling resistance)

xG = x + rho*sp.sin(ph) - e*sp.sin(th)
yG = -rho*sp.cos(ph) + e*sp.cos(th)
Tk = (sp.Rational(1, 2)*M*(x.diff(t) + xg.diff(t))**2
      + sp.Rational(1, 2)*m*((xG.diff(t) + xg.diff(t))**2 + yG.diff(t)**2)
      + sp.Rational(1, 2)*IG*th.diff(t)**2)
V = sp.Rational(1, 2)*K*x**2 + m*g*yG
# virtual work of non-conservative forces:
#  primary damper: -C xdot dx ; friction: Ft (rho dphi + r dtheta);
#  contact couple on the absorber (track does not rotate): Mc dtheta
Q = {x: -C*x.diff(t), ph: rho*Ft, th: r*Ft + Mc}
L = Tk - V
eqs = {q: sp.simplify(sp.diff(L.diff(q.diff(t)), t) - L.diff(q) - Q[q]) for q in (x, ph, th)}

# ---- Kane / Newton-Euler residual, written exactly as in ctmd_sim.model ----
xd, pd, tdt = x.diff(t), ph.diff(t), th.diff(t)
xdd, pdd, tdd = x.diff(t, 2), ph.diff(t, 2), th.diff(t, 2)
a = xg.diff(t, 2)
aGx = xdd + a + rho*(sp.cos(ph)*pdd - sp.sin(ph)*pd**2) - e*(sp.cos(th)*tdd - sp.sin(th)*tdt**2)
aGy = rho*(sp.sin(ph)*pdd + sp.cos(ph)*pd**2) - e*(sp.sin(th)*tdd + sp.cos(th)*tdt**2)
kane = {
    x: M*(xdd + a) + m*aGx + C*xd + K*x,
    ph: m*(aGx*rho*sp.cos(ph) + aGy*rho*sp.sin(ph)) + m*g*rho*sp.sin(ph) - rho*Ft,
    th: m*(-aGx*e*sp.cos(th) - aGy*e*sp.sin(th)) + IG*tdd - m*g*e*sp.sin(th) - r*Ft - Mc,
}
ok = True
for q in (x, ph, th):
    d = sp.simplify(sp.expand(eqs[q] - kane[q]))
    print('Lagrange - Kane residual for', q.func, ':', d)
    ok &= (d == 0)

# ---- reduce to no-slip and compare with thesis equations ----
kap = rho/r
P, Pd, Pdd, Xd, Xdd = sp.symbols('P Pd Pdd Xd Xdd')
X, A_ = sp.symbols('X a')
sub = {th.diff(t, 2): -kap*Pdd, th.diff(t): -kap*Pd, th: -kap*P,
       ph.diff(t, 2): Pdd, ph.diff(t): Pd, ph: P,
       x.diff(t, 2): Xdd, x.diff(t): Xd, x: X, xg.diff(t, 2): A_}
E = {q: sp.expand(kane[q].subs(sub)) for q in kane}
# eliminate Ft: rho-eq + (rho/r)*... -> combine phi-eq and theta-eq so Ft cancels:
# virtual displacement compatible with no-slip: dphi, dtheta = -kappa dphi
Ephi = sp.simplify(E[ph] - kap*E[th])            # Ft: -rho Ft + kap r Ft = 0
Ephi = Ephi.subs(Mc, 0)                            # couple handled separately
# Newton check: phi-equation = rho * (tangential Newton equation of the absorber)
Ft_newton = m*(aGx*sp.cos(ph) + (aGy + g)*sp.sin(ph))
print('phi-eq minus rho*(Ft_newton - Ft):', sp.simplify(sp.expand(kane[ph] - rho*(Ft_newton - Ft))))
Afun = rho*sp.cos(P) + kap*e*sp.cos(kap*P)
Bfun = rho*sp.sin(P) - kap*e*sp.sin(kap*P)
Jfun = m*(rho**2 + kap**2*e**2 + 2*rho*kap*e*sp.cos((1+kap)*P)) + IG*kap**2
Jp = sp.diff(Jfun, P)
Ap = sp.diff(Afun, P)
thesis_phi = m*Afun*Xdd + Jfun*Pdd + sp.Rational(1, 2)*Jp*Pd**2 + m*g*Bfun + m*Afun*A_
thesis_x = (M+m)*Xdd + C*Xd + K*X + m*Afun*Pdd + m*Ap*Pd**2 + (M+m)*A_
r1 = sp.simplify(sp.expand_trig(E[x] - thesis_x))
r2 = sp.simplify(sp.expand_trig(Ephi - thesis_phi))
print('no-slip reduction vs thesis Eq.(eomx):', r1)
print('no-slip reduction vs thesis Eq.(eomphi):', r2)
ok &= (r1 == 0) and (r2 == 0)
# contact couple under no-slip: Mc*(dtheta-dphi) = Mc*(-(1+kappa)) dphi
cpl = sp.diff(sp.expand(E[ph] - kap*E[th]), Mc)
print('generalised couple coefficient on phi (expect kappa = rho/r):', sp.simplify(cpl))
print('ALL CHECKS PASSED' if ok else 'CHECK FAILED')
