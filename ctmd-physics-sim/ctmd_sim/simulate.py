"""Event-driven time integration (stick <-> slip switching, lift-off detection).

Integrator: scipy DOP853 (8th-order explicit RK, adaptive) between events; switching
instants are located by root finding on event functions:
  stick: g = mu_s*N - |Ft|  (breakaway when it reaches 0)
  slip : g = slip_dir * v_s  (slip velocity returns to zero -> test re-stick)
  both : g = N               (loss of contact: the model is not valid beyond, run stops)
Two extra states integrate the dissipated energy D and the base work W, so that
E(t) - E(0) + D(t) - W(t) = 0 is an exact consistency check of every run.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from scipy.integrate import solve_ivp
from .model import accelerations, energy, powers, contact_newton, _consts, MODE_STICK, MODE_SLIP


@dataclass
class Excitation:
    kind: str = 'free'              # 'free' | 'harmonic' | 'stepped' | 'record'
    X: float = 0.0                  # displacement amplitude [m] (harmonic/stepped)
    f: float = 1.0                  # [Hz] (harmonic)
    ramp_cycles: float = 0.0        # cosine ramp of the acceleration amplitude
    steps: list = field(default_factory=list)   # [(f_Hz, hold_s), ...] (stepped)
    t_rec: np.ndarray | None = None
    a_rec: np.ndarray | None = None

    def __post_init__(self):
        if self.kind == 'stepped':
            fs = np.array([s[0] for s in self.steps]); hs = np.array([s[1] for s in self.steps])
            self._tb = np.concatenate([[0.0], np.cumsum(hs)])
            self._fs = fs
            self._psi0 = np.concatenate([[0.0], np.cumsum(2 * np.pi * fs * hs)])

    def acc(self, t):
        if self.kind == 'free':
            return 0.0
        if self.kind == 'harmonic':
            w = 2 * np.pi * self.f
            env = 1.0
            if self.ramp_cycles > 0:
                tr = self.ramp_cycles / self.f
                env = 0.5 * (1 - np.cos(np.pi * t / tr)) if t < tr else 1.0
            return -self.X * w**2 * env * np.sin(w * t)
        if self.kind == 'stepped':
            k = min(np.searchsorted(self._tb, t, side='right') - 1, len(self._fs) - 1)
            k = max(k, 0)
            w = 2 * np.pi * self._fs[k]
            return -self.X * w**2 * np.sin(self._psi0[k] + w * (t - self._tb[k]))
        if self.kind == 'record':
            return float(np.interp(t, self.t_rec, self.a_rec))
        raise ValueError(self.kind)

    @property
    def duration(self):
        if self.kind == 'stepped':
            return float(self._tb[-1])
        if self.kind == 'record':
            return float(self.t_rec[-1])
        return None


@dataclass
class Result:
    t: np.ndarray
    y: np.ndarray          # (6, n)
    mode: np.ndarray
    Ft: np.ndarray
    N: np.ndarray
    E: np.ndarray
    D: np.ndarray
    W: np.ndarray
    acc_base: np.ndarray
    acc_abs: np.ndarray    # absolute platform acceleration
    events: list
    stopped: str | None
    E_rest: float = 0.0

    @property
    def mu_req(self):
        return np.abs(self.Ft) / np.where(self.N > 0, self.N, np.nan)

    @property
    def balance_error(self):
        """max |E - E0 + D - W| / max(|E0|-ref scale)."""
        res = self.E - self.E[0] + self.D - self.W
        scale = max(np.max(self.E) - self.E_rest, np.max(np.abs(self.D)), np.max(np.abs(self.W)), 1e-300)
        return float(np.max(np.abs(res)) / scale)


def simulate(sys, exc: Excitation, t_end, y0, dt_out=0.005, rtol=1e-10, atol=1e-12,
             max_step=np.inf, max_events=100000):
    P = _consts(sys)
    no_slip = sys.ct.no_slip or not np.isfinite(sys.ct.mu_s)
    y0 = np.asarray(y0, float).copy()
    rho, r = P['rho'], P['r']
    vs0 = rho * y0[4] + r * y0[5]
    if no_slip:
        y0[2] = -P['kap'] * y0[1]; y0[5] = -P['kap'] * y0[4]; vs0 = 0.0
    mode = MODE_STICK if abs(vs0) < 1e-12 else MODE_SLIP
    slip_dir = np.sign(vs0)
    if mode == MODE_STICK and not no_slip:
        z = accelerations(y0, exc.acc(0.0), P, MODE_STICK)
        if abs(z[3]) > P['mu_s'] * z[4]:
            mode, slip_dir = MODE_SLIP, -np.sign(z[3])

    def rhs_factory(mode, sd):
        def rhs(t, Y):
            a = exc.acc(t)
            z = accelerations(Y[:6], a, P, mode, sd)
            pd_, pb = powers(Y[:6], z, a, P)
            return [Y[3], Y[4], Y[5], z[0], z[1], z[2], pd_, pb]
        return rhs

    def ev_factory(mode, sd):
        def g_lift(t, Y):
            return accelerations(Y[:6], exc.acc(t), P, mode, sd)[4]
        g_lift.terminal, g_lift.direction = True, -1
        evs = [g_lift]
        if not no_slip:
            if mode == MODE_STICK:
                def g_brk(t, Y):
                    z = accelerations(Y[:6], exc.acc(t), P, MODE_STICK)
                    return P['mu_s'] * z[4] - abs(z[3])
                g_brk.terminal, g_brk.direction = True, -1
                evs.append(g_brk)
            else:
                def g_stop(t, Y):
                    return sd * (rho * Y[4] + r * Y[5])
                g_stop.terminal, g_stop.direction = True, -1
                evs.append(g_stop)
        return evs

    t_grid = np.arange(0.0, t_end + 0.5 * dt_out, dt_out)
    T, Ys, modes, sds, events = [], [], [], [], []
    t0, Y = 0.0, np.concatenate([y0, [0.0, 0.0]])
    stopped = None
    while t0 < t_end - 1e-12:
        sel = t_grid[(t_grid > t0 + 1e-12) & (t_grid <= t_end + 1e-12)]
        sol = solve_ivp(rhs_factory(mode, slip_dir), (t0, t_end), Y, method='DOP853', rtol=rtol, atol=atol,
                        t_eval=np.concatenate([[t0], sel]) if not T else sel, events=ev_factory(mode, slip_dir),
                        max_step=max_step)
        if sol.status == -1:
            raise RuntimeError(sol.message)
        T.append(sol.t); Ys.append(sol.y); modes.append(np.full(sol.t.size, mode)); sds.append(np.full(sol.t.size, slip_dir))
        if sol.status == 0:
            break
        # an event fired
        idx = [i for i, te in enumerate(sol.t_events) if te.size]
        i = idx[0]
        te, Ye = sol.t_events[i][0], sol.y_events[i][0].copy()
        if i == 0:
            stopped = f'loss of contact (N=0) at t={te:.4f} s: flight phase not modelled'
            events.append((te, 'lift-off'))
            T.append(np.array([te])); Ys.append(Ye[:, None]); modes.append(np.array([mode])); sds.append(np.array([slip_dir]))
            break
        if mode == MODE_STICK:
            z = accelerations(Ye[:6], exc.acc(te), P, MODE_STICK)
            mode, slip_dir = MODE_SLIP, -np.sign(z[3])
            events.append((te, 'stick->slip'))
        else:
            Ye[5] = -rho * Ye[4] / r        # v_s = 0 exactly
            z = accelerations(Ye[:6], exc.acc(te), P, MODE_STICK)
            if abs(z[3]) <= P['mu_s'] * z[4]:
                mode = MODE_STICK; events.append((te, 'slip->stick'))
            else:
                slip_dir = -slip_dir; events.append((te, 'slip reversal'))
        t0, Y = te, Ye
        if len(events) > max_events:
            stopped = 'too many switching events (chattering?)'
            break
    t = np.concatenate(T); Yall = np.concatenate(Ys, axis=1); md = np.concatenate(modes); sdv = np.concatenate(sds)
    # post-process forces and energies
    n = t.size
    Ft, N, E, ab, aa = (np.empty(n) for _ in range(5))
    for k in range(n):
        a = exc.acc(t[k])
        z = accelerations(Yall[:6, k], a, P, md[k], sdv[k])
        Ft[k], N[k] = z[3], z[4]
        E[k] = energy(Yall[:6, k], P)
        ab[k] = a; aa[k] = z[0] + a
    return Result(t, Yall[:6], md, Ft, N, E, Yall[6], Yall[7], ab, aa, events, stopped, energy(np.zeros(6), P))
