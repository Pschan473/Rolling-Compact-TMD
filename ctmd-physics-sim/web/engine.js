/* CTMD reference engine (browser/Node). Port of ctmd_sim.model + event-driven integration.
   Same equations and sign conventions as the Python reference core (see README):
   q = [x, phi, theta]; theta absolute spin (same sense as phi); e > 0 = CoM above axis;
   rolling without slip <=> v_s = rho*phid + r*thd = 0.
   Integrator: classical RK4, fixed step, with switching instants (stick->slip, slip stop,
   loss of contact) located by bisection of the step to 1e-10 s. Cross-checked against
   scipy DOP853 in tools/crosscheck.py. */
(function (root) {
  'use strict';
  const G = 9.81;
  const STICK = 0, SLIP = 1;

  function derived(ab) {
    const m_a = ab.m_c + ab.m_r + ab.m_e;
    const rho = ab.R - ab.r_o, kappa = rho / ab.r_o;
    const e = ab.m_e * ab.h / m_a;
    let Ish;
    if (ab.m_eva == null || !(ab.m_eva > 0)) Ish = 0.5 * ab.m_c * (ab.r_o ** 2 + ab.r_i ** 2);
    else { const rm = ab.r_o - ab.t_eva; Ish = 0.5 * (ab.m_c - ab.m_eva) * (rm ** 2 + ab.r_i ** 2) + 0.5 * ab.m_eva * (ab.r_o ** 2 + rm ** 2); }
    const I_G = Ish + ab.m_e * (ab.a ** 2 + ab.b ** 2) / 12 + ab.m_r * ab.L_r ** 2 / 12 + ab.m_e * (ab.m_c + ab.m_r) / m_a * ab.h ** 2 + (ab.I_extra || 0);
    const A0 = rho + kappa * e, J0 = m_a * A0 ** 2 + I_G * kappa ** 2;
    const k_phi = m_a * G * (rho - kappa ** 2 * e);
    const f0 = k_phi > 0 ? Math.sqrt(k_phi / J0) / (2 * Math.PI) : NaN;
    const eta = m_a * A0 ** 2 / J0;
    const h_crit = ab.m_e > 0 ? rho * m_a / (kappa ** 2 * ab.m_e) : Infinity;
    return { m_a, rho, kappa, e, I_G, A0, J0, k_phi, f0, eta, m_eq: eta * m_a, h_crit };
  }

  function consts(sys) {
    const d = derived(sys.ab);
    return { M: sys.pr.M, K: sys.pr.K, C: sys.pr.C, Fc: sys.pr.F_c || 0, lock: !!sys.pr.locked,
      m: d.m_a, IG: d.I_G, rho: d.rho, r: sys.ab.r_o, e: d.e, kap: d.kappa,
      c_th: sys.ct.c_phi / d.kappa ** 2, mu_s: sys.ct.mu_s, mu_k: sys.ct.mu_k, d_rr: sys.ct.delta_rr || 0,
      w_eps: sys.ct.omega_eps || 1e-3, v_eps: sys.ct.v_eps || 1e-4,
      no_slip: sys.ct.no_slip || !isFinite(sys.ct.mu_s) };
  }

  function solve5(A, b) { // Gaussian elimination with partial pivoting (5x5)
    const n = 5;
    for (let c = 0; c < n; c++) {
      let p = c, mx = Math.abs(A[c][c]);
      for (let i = c + 1; i < n; i++) if (Math.abs(A[i][c]) > mx) { mx = Math.abs(A[i][c]); p = i; }
      if (p !== c) { const t = A[p]; A[p] = A[c]; A[c] = t; const tb = b[p]; b[p] = b[c]; b[c] = tb; }
      const d = A[c][c];
      for (let i = c + 1; i < n; i++) {
        const f = A[i][c] / d; if (f === 0) continue;
        for (let j = c; j < n; j++) A[i][j] -= f * A[c][j];
        b[i] -= f * b[c];
      }
    }
    const z = new Array(n);
    for (let i = n - 1; i >= 0; i--) { let s = b[i]; for (let j = i + 1; j < n; j++) s -= A[i][j] * z[j]; z[i] = s / A[i][i]; }
    return z;
  }

  // returns [xdd, phidd, thdd, Ft, N]
  function accel(y, a, P, mode, sd) {
    const ph = y[1], th = y[2], xd = y[3], pd = y[4], td = y[5];
    const { M, m, IG, rho, r, e } = P;
    const cph = Math.cos(ph), sph = Math.sin(ph), cth = Math.cos(th), sth = Math.sin(th);
    const hx = -rho * sph * pd * pd + e * sth * td * td;
    const hy = rho * cph * pd * pd - e * cth * td * td;
    const Mcv = -P.c_th * td;
    const srr = P.d_rr > 0 ? Math.tanh(td / P.w_eps) : 0;
    const Fr = P.Fc > 0 ? P.Fc * Math.tanh(xd / P.v_eps) : 0;
    const A = [
      [M + m, m * rho * cph, -m * e * cth, 0, 0],
      [m * rho * cph, m * rho * rho, -m * rho * e * Math.cos(ph - th), -rho, 0],
      [-m * e * cth, -m * e * rho * Math.cos(ph - th), m * e * e + IG, -r, P.d_rr * srr],
      [m * sph, 0, m * e * Math.sin(th - ph), 0, 1],
      [0, 0, 0, 0, 0]];
    const b = [
      -M * a - m * (a + hx) - P.C * xd - P.K * y[0] - Fr,
      -m * rho * (cph * (a + hx) + sph * hy) - m * G * rho * sph,
      m * e * (cth * (a + hx) + sth * hy) + m * G * e * sth + Mcv,
      m * G * cph - m * sph * (a + hx) + m * cph * hy, 0];
    if (P.lock) { A[0] = [1, 0, 0, 0, 0]; b[0] = 0; }
    if (mode === STICK) { A[4][1] = rho; A[4][2] = r; }
    else {
      A[4][3] = 1; A[4][4] = P.mu_k * sd;   // friction direction fixed within a slip phase
    }
    return solve5(A, b);
  }

  function energy(y, P) {
    const { M, m, IG, rho, e } = P;
    const vx = y[3] + rho * Math.cos(y[1]) * y[4] - e * Math.cos(y[2]) * y[5];
    const vy = rho * Math.sin(y[1]) * y[4] - e * Math.sin(y[2]) * y[5];
    return 0.5 * M * y[3] ** 2 + 0.5 * m * (vx * vx + vy * vy) + 0.5 * IG * y[5] ** 2
      + 0.5 * P.K * y[0] ** 2 + m * G * (-rho * Math.cos(y[1]) + e * Math.cos(y[2]));
  }

  function powers(y, z, a, P) {
    const vs = P.rho * y[4] + P.r * y[5];
    const Mc = -P.c_th * y[5] - (P.d_rr > 0 ? P.d_rr * z[4] * Math.tanh(y[5] / P.w_eps) : 0);
    const Fr = P.Fc > 0 ? P.Fc * Math.tanh(y[3] / P.v_eps) : 0;
    const Pd = P.C * y[3] ** 2 + Fr * y[3] - Mc * y[5] - z[3] * vs;
    const Pb = P.lock ? 0 : -a * ((P.M + P.m) * y[3] + P.m * (P.rho * Math.cos(y[1]) * y[4] - P.e * Math.cos(y[2]) * y[5]));
    return [Pd, Pb];
  }

  // ---------------- excitation ----------------
  function makeExcitation(ex) {
    if (ex.kind === 'harmonic') {
      const w = 2 * Math.PI * ex.f, tr = ex.ramp_cycles > 0 ? ex.ramp_cycles / ex.f : 0;
      const env = t => (tr > 0 && t < tr) ? 0.5 * (1 - Math.cos(Math.PI * t / tr)) : 1;
      return { acc: t => -ex.X * w * w * env(t) * Math.sin(w * t), disp: t => ex.X * env(t) * Math.sin(w * t), duration: null };
    }
    if (ex.kind === 'stepped') {
      const tb = [0], psi = [0];
      ex.steps.forEach(([f, h], i) => { tb.push(tb[i] + h); psi.push(psi[i] + 2 * Math.PI * f * h); });
      const idx = t => { let k = 0; while (k < ex.steps.length - 1 && t >= tb[k + 1]) k++; return k; };
      return {
        acc: t => { const k = idx(t), w = 2 * Math.PI * ex.steps[k][0]; return -ex.X * w * w * Math.sin(psi[k] + w * (t - tb[k])); },
        disp: t => { const k = idx(t), w = 2 * Math.PI * ex.steps[k][0]; return ex.X * Math.sin(psi[k] + w * (t - tb[k])); },
        freq: t => ex.steps[idx(t)][0], duration: tb[tb.length - 1] };
    }
    if (ex.kind === 'record') {
      const T = ex.t, Aa = ex.a, n = T.length;
      const acc = t => { if (t <= T[0]) return Aa[0]; if (t >= T[n - 1]) return Aa[n - 1];
        let lo = 0, hi = n - 1; while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (T[mid] <= t) lo = mid; else hi = mid; }
        return Aa[lo] + (Aa[hi] - Aa[lo]) * (t - T[lo]) / (T[hi] - T[lo]); };
      return { acc, disp: () => 0, duration: T[n - 1] };
    }
    return { acc: () => 0, disp: () => 0, duration: null };
  }

  // ---------------- integration ----------------
  function deriv(t, Y, P, exc, mode, sd) {
    const a = exc.acc(t), z = accel(Y, a, P, mode, sd), pw = powers(Y, z, a, P);
    return [Y[3], Y[4], Y[5], z[0], z[1], z[2], pw[0], pw[1]];
  }
  function rk4(t, Y, h, P, exc, mode, sd) {
    const k1 = deriv(t, Y, P, exc, mode, sd);
    const Y2 = Y.map((v, i) => v + 0.5 * h * k1[i]);
    const k2 = deriv(t + 0.5 * h, Y2, P, exc, mode, sd);
    const Y3 = Y.map((v, i) => v + 0.5 * h * k2[i]);
    const k3 = deriv(t + 0.5 * h, Y3, P, exc, mode, sd);
    const Y4 = Y.map((v, i) => v + h * k3[i]);
    const k4 = deriv(t + h, Y4, P, exc, mode, sd);
    return Y.map((v, i) => v + h / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
  }
  function events(t, Y, P, exc, mode, sd) {
    const z = accel(Y, exc.acc(t), P, mode, sd);
    const g = [z[4]];
    if (!P.no_slip) g.push(mode === STICK ? P.mu_s * z[4] - Math.abs(z[3]) : sd * (P.rho * Y[4] + P.r * Y[5]));
    return g;
  }

  /* simulate(sys, ex, opts): opts = {t_end, dt, y0:[6], out_every, onProgress}
     returns {t, y:[6][n], mode, Ft, N, E, D, W, ab, aa, xg, events, stopped, stats} */
  function simulate(sys, ex, opts) {
    const P = consts(sys), exc = makeExcitation(ex);
    const dt = opts.dt || 1e-3, t_end = opts.t_end, every = opts.out_every || 1;
    let Y = opts.y0.slice(0, 6).concat([0, 0]);
    if (P.no_slip) { Y[2] = -P.kap * Y[1]; Y[5] = -P.kap * Y[4]; }
    let vs0 = P.rho * Y[4] + P.r * Y[5];
    let mode = Math.abs(vs0) < 1e-12 ? STICK : SLIP, sd = Math.sign(vs0) || 1;
    if (mode === STICK && !P.no_slip) {
      const z = accel(Y, exc.acc(0), P, STICK, 1);
      if (Math.abs(z[3]) > P.mu_s * z[4]) { mode = SLIP; sd = -Math.sign(z[3]) || 1; }
    }
    const E_rest = energy([0, 0, 0, 0, 0, 0], P);
    const out = { t: [], y: [[], [], [], [], [], []], mode: [], sd: [], Ft: [], N: [], E: [], D: [], W: [], ab: [], aa: [], xg: [], events: [], stopped: null };
    const stats = { mu_req_max: 0, N_min: Infinity, phi_max: 0, x_max: 0, steps: 0, E_rest };
    let t = 0, k = 0;
    const record = (tt, YY, md, s) => {
      const a = exc.acc(tt), z = accel(YY, a, P, md, s);
      out.t.push(tt); for (let i = 0; i < 6; i++) out.y[i].push(YY[i]);
      out.mode.push(md); out.sd.push(s); out.Ft.push(z[3]); out.N.push(z[4]); out.E.push(energy(YY, P));
      out.D.push(YY[6]); out.W.push(YY[7]); out.ab.push(a); out.aa.push(z[0] + a); out.xg.push(exc.disp(tt));
    };
    const track = (tt, YY, md, s) => {
      const z = accel(YY, exc.acc(tt), P, md, s);
      if (z[4] > 0) stats.mu_req_max = Math.max(stats.mu_req_max, Math.abs(z[3]) / z[4]);
      stats.N_min = Math.min(stats.N_min, z[4]); stats.phi_max = Math.max(stats.phi_max, Math.abs(YY[1]));
      stats.x_max = Math.max(stats.x_max, Math.abs(YY[0]));
    };
    record(t, Y, mode, sd); track(t, Y, mode, sd);
    const maxEv = opts.max_events || 20000;
    while (t < t_end - 1e-12) {
      const h = Math.min(dt, t_end - t);
      const g0 = events(t, Y, P, exc, mode, sd);
      let Y1 = rk4(t, Y, h, P, exc, mode, sd);
      const g1 = events(t + h, Y1, P, exc, mode, sd);
      let fired = -1;
      for (let i = 0; i < g1.length; i++) if (g0[i] > 0 && g1[i] <= 0) { fired = i; break; }
      if (fired < 0) { t += h; Y = Y1; }
      else {
        let lo = 0, hi = h;           // bisection on the step length
        while (hi - lo > 1e-10) {
          const mid = 0.5 * (lo + hi), Ym = rk4(t, Y, mid, P, exc, mode, sd);
          const gm = events(t + mid, Ym, P, exc, mode, sd);
          let any = false; for (let i = 0; i < gm.length; i++) if (g0[i] > 0 && gm[i] <= 0) { any = true; break; }
          if (any) hi = mid; else lo = mid;
        }
        Y = rk4(t, Y, hi, P, exc, mode, sd); t += hi;
        const gs = events(t, Y, P, exc, mode, sd);
        fired = gs[0] <= 0 ? 0 : 1;
        if (fired === 0) { out.events.push([t, 'lift-off']); out.stopped = `loss of contact (N = 0) at t = ${t.toFixed(4)} s: flight phase not modelled`; record(t, Y, mode, sd); break; }
        if (mode === STICK) { const z = accel(Y, exc.acc(t), P, STICK, 1); mode = SLIP; sd = -Math.sign(z[3]) || 1; out.events.push([t, 'stick->slip']); }
        else {
          Y[5] = -P.rho * Y[4] / P.r;
          const z = accel(Y, exc.acc(t), P, STICK, 1);
          if (Math.abs(z[3]) <= P.mu_s * z[4]) { mode = STICK; out.events.push([t, 'slip->stick']); }
          else { sd = -sd; out.events.push([t, 'slip reversal']); }
        }
        if (out.events.length > maxEv) { out.stopped = 'too many switching events'; break; }
      }
      k++; stats.steps++;
      if (opts.onProgress && k % 50000 === 0) opts.onProgress(t / t_end);
      track(t, Y, mode, sd);
      if (k % every === 0 || t >= t_end - 1e-12) record(t, Y, mode, sd);
    }
    // energy-balance residual
    let sc = 1e-300, res = 0;
    for (let i = 0; i < out.t.length; i++) { sc = Math.max(sc, out.E[i] - E_rest, Math.abs(out.D[i]), Math.abs(out.W[i])); }
    for (let i = 0; i < out.t.length; i++) res = Math.max(res, Math.abs(out.E[i] - out.E[0] + out.D[i] - out.W[i]));
    stats.balance_error = res / sc;
    out.stats = stats; out.P = P;
    return out;
  }

  // f_NL by quadrature (thesis Eq. tq with phi = Phi sin s), 96-point Gauss-Legendre on [0, pi/2]
  const GL = (() => { const n = 96, x = [], w = [];
    for (let i = 1; i <= n; i++) { let z = Math.cos(Math.PI * (i - 0.25) / (n + 0.5)), pp;
      for (let it = 0; it < 100; it++) { let p1 = 1, p2 = 0; for (let j = 1; j <= n; j++) { const p3 = p2; p2 = p1; p1 = ((2 * j - 1) * z * p2 - (j - 1) * p3) / j; }
        pp = n * (z * p1 - p2) / (z * z - 1); const z1 = z; z = z1 - p1 / pp; if (Math.abs(z - z1) < 1e-15) break; }
      x.push(z); w.push(2 / ((1 - z * z) * pp * pp)); }
    return { x, w }; })();
  function fNL(ab, Phi) {
    const d = derived(ab), { rho, kappa: k, e, m_a: m, I_G } = d;
    const J = p => m * (rho * rho + k * k * e * e + 2 * rho * k * e * Math.cos((1 + k) * p)) + I_G * k * k;
    const V = p => m * G * (-rho * Math.cos(p) + e * Math.cos(k * p));
    let tq = 0;
    for (let i = 0; i < GL.x.length; i++) {
      const s = (GL.x[i] + 1) * Math.PI / 4, p = Phi * Math.sin(s);
      let f;
      const dV = V(Phi) - V(p);
      if (Math.PI / 2 - s < 1e-7 || dV <= 0) f = Phi * Math.sqrt(J(Phi) / (2 * m * G * (rho * Math.sin(Phi) - k * e * Math.sin(k * Phi)) * Phi));
      else f = Phi * Math.cos(s) * Math.sqrt(J(p) / (2 * dV));
      tq += GL.w[i] * f * Math.PI / 4;
    }
    return 1 / (4 * tq);
  }

  // linearised no-slip model: coupled frequencies and |H| = absolute platform acc / base acc
  function linear(sys) {
    const d = derived(sys.ab), M = sys.pr.M, m = d.m_a;
    const Ml = [[M + m, m * d.A0], [m * d.A0, d.J0]], Kd = [sys.pr.K, d.k_phi], Cd = [sys.pr.C, sys.ct.c_phi];
    // eigenvalues of Ml^-1 K
    const det = Ml[0][0] * Ml[1][1] - Ml[0][1] ** 2;
    const a11 = Ml[1][1] * Kd[0] / det, a12 = -Ml[0][1] * Kd[1] / det, a21 = -Ml[1][0] * Kd[0] / det, a22 = Ml[0][0] * Kd[1] / det;
    const tr = a11 + a22, dt = a11 * a22 - a12 * a21, disc = Math.sqrt(Math.max(tr * tr / 4 - dt, 0));
    const f = [tr / 2 - disc, tr / 2 + disc].map(v => Math.sqrt(Math.max(v, 0)) / (2 * Math.PI));
    const H = fr => { const w = 2 * Math.PI * fr;
      // complex 2x2 solve of (-w^2 Ml + i w C + K) q = -[M+m, m A0]
      const A = [[[-w * w * Ml[0][0] + Kd[0], w * Cd[0]], [-w * w * Ml[0][1], 0]], [[-w * w * Ml[1][0], 0], [-w * w * Ml[1][1] + Kd[1], w * Cd[1]]]];
      const F = [[-(M + m), 0], [-m * d.A0, 0]];
      const mul = (p, q) => [p[0] * q[0] - p[1] * q[1], p[0] * q[1] + p[1] * q[0]], sub = (p, q) => [p[0] - q[0], p[1] - q[1]];
      const D = sub(mul(A[0][0], A[1][1]), mul(A[0][1], A[1][0]));
      const num = sub(mul(F[0], A[1][1]), mul(A[0][1], F[1]));
      const den = D[0] * D[0] + D[1] * D[1];
      const q0 = [(num[0] * D[0] + num[1] * D[1]) / den, (num[1] * D[0] - num[0] * D[1]) / den];
      const Hc = [1 - w * w * q0[0], -w * w * q0[1]];
      return Math.hypot(Hc[0], Hc[1]); };
    return { f, H };
  }

  const api = { G, STICK, SLIP, derived, consts, accel, energy, powers, makeExcitation, simulate, fNL, linear };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.CTMD = api;
})(this);
