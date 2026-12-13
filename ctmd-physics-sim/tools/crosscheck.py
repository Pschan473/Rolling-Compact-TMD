"""Cross-check of the browser engine (web/engine.js, RK4 + bisection events) against the
Python reference core (scipy DOP853 + root-finding events). Requires node."""
import json, subprocess, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ctmd_sim import lab_system, simulate, Excitation, analysis

def sysdict(s):
    a, p, c = s.ab, s.pr, s.ct
    return dict(ab=dict(R=a.R, r_o=a.r_o, r_i=a.r_i, m_c=a.m_c, m_r=a.m_r, m_e=a.m_e, a=a.a, b=a.b, L_r=a.L_r, h=a.h,
                        t_eva=a.t_eva, m_eva=a.m_eva, I_extra=a.I_extra),
                pr=dict(M=p.M, K=p.K, C=p.C, F_c=p.F_c, locked=p.locked),
                ct=dict(c_phi=c.c_phi, mu_s=c.mu_s if np.isfinite(c.mu_s) else 1e300, mu_k=c.mu_k if np.isfinite(c.mu_k) else 1e300,
                        delta_rr=c.delta_rr, no_slip=c.no_slip, omega_eps=c.omega_eps, v_eps=c.v_eps))

CASES = [
  ('no-slip, harmonic 1.12 Hz, 100mm 4% Above', lab_system(100, 4, 'Above'), Excitation('harmonic', X=0.0015, f=1.12, ramp_cycles=3),
   dict(kind='harmonic', X=0.0015, f=1.12, ramp_cycles=3), 30.0, [0]*6),
  ('no-slip, free 60 deg, undamped, 120mm 5% Above', lab_system(120, 5, 'Above', zeta_phi=0).with_(C=0.0), Excitation('free'),
   dict(kind='free'), 20.0, [0.03, np.deg2rad(60), 0, 0, 0, 0]),
  ('stick-slip mu 0.05/0.04, harmonic 1.16 Hz, 100mm 4% Above', lab_system(100, 4, 'Above', mu_s=0.05, mu_k=0.04, no_slip=False),
   Excitation('harmonic', X=0.0015, f=1.16, ramp_cycles=2), dict(kind='harmonic', X=0.0015, f=1.16, ramp_cycles=2), 20.0, [0]*6),
  ('stick-slip + rolling resistance + rail friction, free, 140mm 5% Below',
   lab_system(140, 5, 'Below', mu_s=0.15, mu_k=0.12, no_slip=False, delta_rr=3e-4).with_(F_c=0.05),
   Excitation('free'), dict(kind='free'), 15.0, [0.05, 0, 0, 0, 0, 0]),
  ('stepped sine 1.10-1.20 Hz, 140mm 3% Center', lab_system(140, 3, 'Center'),
   Excitation('stepped', X=0.002, steps=[(1.10, 20), (1.14, 20), (1.18, 20), (1.20, 20)]),
   dict(kind='stepped', X=0.002, steps=[[1.10, 20], [1.14, 20], [1.18, 20], [1.20, 20]]), 80.0, [0]*6),
]

js = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'web', 'engine.js')
ok = True
for name, s, exc, exd, T, y0 in CASES:
    r = simulate(s, exc, T, y0, dt_out=0.001)
    spec = dict(sys=sysdict(s), ex=exd, opts=dict(t_end=T, dt=1e-3, y0=list(map(float, y0)), out_every=10))
    code = f"const E=require({json.dumps(os.path.abspath(js))});const s={json.dumps(spec)};" \
           "const o=E.simulate(s.sys,s.ex,s.opts);console.log(JSON.stringify({t:o.t,y:o.y,ev:o.events,bal:o.stats.balance_error,stopped:o.stopped}))"
    o = json.loads(subprocess.run(['node', '-e', code], capture_output=True, text=True, check=True).stdout)
    tj = np.array(o['t']); yj = np.array(o['y'])
    from scipy.interpolate import CubicSpline
    _, iu = np.unique(r.t, return_index=True)
    yi = np.array([CubicSpline(r.t[iu], r.y[i][iu])(tj) for i in range(6)])
    dx = np.max(np.abs(yj[0] - yi[0])) / max(np.max(np.abs(r.y[0])), 1e-12)
    dphi = np.degrees(np.max(np.abs(yj[1] - yi[1])))
    evp = [e[0] for e in r.events]; evj = [e[0] for e in o['ev']]
    n = min(len(evp), len(evj))
    dte = max([abs(a - b) for a, b in zip(evp[:n], evj[:n])], default=0.0)
    print(f"{name}\n   rel. max |dx| = {dx:.2e}   max |dphi| = {dphi:.2e} deg   events py/js = {len(evp)}/{len(evj)}"
          f"   max |dt_event| (first {n}) = {dte:.2e} s   balance py/js = {r.balance_error:.1e}/{o['bal']:.1e}")
    ok &= dx < 1e-4 and dphi < 1e-2 and o['bal'] < 1e-6

# static quantities
from ctmd_sim import lab_absorber
for cfg in [(100, 3, 'Above'), (120, 5, 'Below'), (140, 4, 'Center')]:
    s = lab_system(*cfg); sd = sysdict(s)
    code = f"const E=require({json.dumps(os.path.abspath(js))});const s={json.dumps(sd)};" \
           "const d=E.derived(s.ab),L=E.linear(s);console.log(JSON.stringify({f0:d.f0,eta:d.eta,IG:d.I_G," \
           "fnl:[10,45,80].map(a=>E.fNL(s.ab,a*Math.PI/180)),fl:L.f,H:[1.0,1.1,1.2].map(L.H)}))"
    o = json.loads(subprocess.run(['node', '-e', code], capture_output=True, text=True, check=True).stdout)
    fnl_py = [analysis.f_nl_quadrature(s.ab, np.deg2rad(a)) for a in (10, 45, 80)]
    H_py = np.abs(analysis.linear_frf(s, [1.0, 1.1, 1.2]))
    errs = [abs(o['f0'] - s.ab.f0), abs(o['IG'] - s.ab.I_G) / s.ab.I_G, max(abs(np.array(o['fnl']) - fnl_py)),
            max(abs(np.array(o['fl']) - analysis.linear_modes(s))), max(abs(np.array(o['H']) - H_py) / H_py)]
    print(f"static {cfg}: |df0|={errs[0]:.1e}  rel dIG={errs[1]:.1e}  |dfNL|={errs[2]:.1e}  |dflin|={errs[3]:.1e}  rel d|H|={errs[4]:.1e}")
    ok &= max(errs) < 1e-8
print('CROSS-CHECK PASSED' if ok else 'CROSS-CHECK FAILED')
