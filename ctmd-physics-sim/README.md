# ctmd-physics-sim

Independent, verified simulation environment for the rolling eccentric-cylinder Compact Tuned Mass Damper (CTMD).
Does not modify or depend on the thesis files or the earlier simulation code.

## Layout
- `ctmd_sim/` reference core (Python): provenance-tagged parameters, 27 lab presets (thesis signed copy 2026-12-08),
  3-DOF model q = [x, phi, theta] with stick-slip Coulomb contact, rolling-resistance couple, optional rail friction,
  event-driven DOP853 integration, energy bookkeeping (E - E0 + D - W = 0).
- `derivation/derive_3dof.py` SymPy proof: Lagrange = coded equations; no-slip reduction = thesis Eqs. (eomx), (eomphi).
- `tests/` 45 verification tests (`python -m pytest -q`).
- `web/engine.js` browser engine (RK4 + bisection events), `web/app.template.html` UI; `python tools/build_web.py` -> `web/index.html`.
- `tools/crosscheck.py` browser engine vs Python core (needs node).
- `studies/mu_required_lab.py` friction demand in the 27 lab sweeps.

## Conventions (thesis)
phi rolling angle at track centre from downward vertical; theta absolute spin, same sense as phi; e > 0 = CoM above axis;
x relative to base; rho = R - r; kappa = rho/r; no slip <=> rho*phid + r*thd = 0.

## Evidence status of inputs
measured / calculated / calibrated (zeta_phi = 2.79 %, 100 mm 4 % Above only) / assumed / numerical.
Contact friction, rolling resistance and EVA properties were never measured: treat any value as a placeholder.

Requirements: Python >= 3.10, numpy, scipy, sympy, pytest; node for the cross-check.
