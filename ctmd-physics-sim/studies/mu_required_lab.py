"""Study S1: friction coefficient required for rolling without slip in the lab sweeps.

No-slip thesis model (c_phi from zeta_phi = 2.79 %, calibrated on ONE configuration and
transferred to all 27 = assumption). Harmonic base displacement amplitude X (nominal crank
1.5 mm; measured median ~2.1 mm), frequencies 0.95-1.30 Hz, 60 s each, statistics over last 25 s.
Output: max |Ft/N|, max |phi|, min N/(m g) per configuration.
"""
import sys, numpy as np, itertools, json
sys.path.insert(0, '.')
from ctmd_sim import lab_system, simulate, Excitation, LAB_GROUPS
from ctmd_sim.params import G

X = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0015
freqs = np.round(np.arange(0.95, 1.301, 0.025), 3)
out = []
for (D, mu), pos in itertools.product(LAB_GROUPS, ('Above', 'Center', 'Below')):
    s = lab_system(D, mu, pos)
    best = dict(mu_req=0, phi=0, Nmin=9, f_mu=None)
    for f in freqs:
        r = simulate(s, Excitation('harmonic', X=X, f=f, ramp_cycles=3), 60.0, np.zeros(6), dt_out=0.01,
                     rtol=1e-8, atol=1e-10)
        w = r.t > 35
        mr = np.nanmax(r.mu_req[w]); ph = np.max(np.abs(r.y[1][w])); nm = np.min(r.N[w]) / (s.ab.m_a * G)
        if mr > best['mu_req']:
            best.update(mu_req=mr, f_mu=f)
        best['phi'] = max(best['phi'], ph); best['Nmin'] = min(best['Nmin'], nm)
    row = dict(cfg=f'{D}mm {mu}% {pos}', f0=s.ab.f0, mu_req=best['mu_req'], f_at=best['f_mu'],
               phi_max_deg=np.degrees(best['phi']), N_min_over_mg=best['Nmin'])
    out.append(row)
    print(f"{row['cfg']:<18} f0={row['f0']:.3f}  max mu_req={row['mu_req']:.3f} @ {row['f_at']} Hz  "
          f"max|phi|={row['phi_max_deg']:.1f} deg  min N/mg={row['N_min_over_mg']:.3f}", flush=True)
json.dump(out, open(f'studies/mu_required_X{X*1000:.1f}mm.json', 'w'), indent=1)
