"""Component-level parameters with provenance.

Every quantity carries a provenance tag:
  measured    - weighed / measured in the laboratory (thesis Table 3.x)
  calculated  - derived from measured quantities by a stated formula
  calibrated  - fitted to a test record (state which)
  assumed     - modelling choice or placeholder, NOT supported by a measurement
  numerical   - numerical-regularisation parameter with no physical meaning
"""
from __future__ import annotations
from dataclasses import dataclass, field, replace
import math

G = 9.81  # m/s^2, value used throughout the thesis


@dataclass
class Provenance:
    tags: dict = field(default_factory=dict)   # name -> (tag, note)

    def set(self, name, tag, note=''):
        self.tags[name] = (tag, note)
        return self


@dataclass
class Absorber:
    """Rolling assembly: cylinder shell (incl. EVA layer) + diametral rod + eccentric block.

    Geometry/inertia idealisation of thesis Appendix B (Eq. B.1):
      shell: uniform hollow cylinder r_i..r_o (r_o includes the EVA layer)
      block: rectangular block a x b normal to the axis, centroid on the rod at h
      rod:   slender rod of length L_r about its midpoint (on the axis)
    Optional two-layer shell: give m_eva (mass of the EVA layer, thickness t_eva)
    to replace the uniform-shell assumption.
    """
    R: float            # track radius [m]
    r_o: float          # rolling radius = outer radius incl. EVA [m]
    r_i: float          # inner radius of shell [m]
    m_c: float          # cylinder shell incl. EVA [kg]
    m_r: float          # rod [kg]
    m_e: float          # eccentric mass [kg]
    a: float            # block side a [m]
    b: float            # block side b [m]
    L_r: float          # rod length [m]
    h: float            # signed offset of eccentric mass, + above axis [m]
    t_eva: float = 0.003   # EVA thickness [m] (thesis 3.5.1)
    m_eva: float | None = None  # None -> uniform-shell idealisation (thesis)
    I_extra: float = 0.0        # user correction to I_G [kg m^2]
    prov: Provenance = field(default_factory=Provenance)

    # ---- derived quantities (all 'calculated') ----
    @property
    def m_a(self):
        return self.m_c + self.m_r + self.m_e

    @property
    def rho(self):
        return self.R - self.r_o

    @property
    def kappa(self):
        return self.rho / self.r_o

    @property
    def e(self):
        """Signed CoM offset from axis (thesis Eq. e): cylinder and rod symmetric about axis."""
        return self.m_e * self.h / self.m_a

    @property
    def I_shell(self):
        if self.m_eva is None:
            return 0.5 * self.m_c * (self.r_o**2 + self.r_i**2)
        r_m = self.r_o - self.t_eva
        m_core = self.m_c - self.m_eva
        return 0.5 * m_core * (r_m**2 + self.r_i**2) + 0.5 * self.m_eva * (self.r_o**2 + r_m**2)

    @property
    def I_G(self):
        """Centroidal inertia of the absorber about G (thesis Eq. B.1, parallel axis as 2-body)."""
        return (self.I_shell + self.m_e * (self.a**2 + self.b**2) / 12.0 + self.m_r * self.L_r**2 / 12.0
                + self.m_e * (self.m_c + self.m_r) / self.m_a * self.h**2 + self.I_extra)

    @property
    def A0(self):
        return self.rho + self.kappa * self.e

    @property
    def J0(self):
        return self.m_a * self.A0**2 + self.I_G * self.kappa**2

    @property
    def k_phi(self):
        return self.m_a * G * (self.rho - self.kappa**2 * self.e)

    @property
    def f0(self):
        k = self.k_phi
        return math.sqrt(k / self.J0) / (2 * math.pi) if k > 0 else float('nan')

    @property
    def eta(self):
        return self.m_a * self.A0**2 / self.J0

    @property
    def m_eq(self):
        return self.eta * self.m_a

    @property
    def h_crit(self):
        return self.rho * self.m_a / (self.kappa**2 * self.m_e) if self.m_e > 0 else float('inf')


@dataclass
class Primary:
    M: float     # moving mass [kg]
    K: float     # stiffness [N/m]
    C: float     # viscous damping [N s/m]
    F_c: float = 0.0     # Coulomb (rail) friction force [N]; 0 = not modelled (hypothesis switch)
    locked: bool = False # True: platform held fixed (absorber-alone studies)
    prov: Provenance = field(default_factory=Provenance)

    @property
    def f_n(self):
        return math.sqrt(self.K / self.M) / (2 * math.pi)

    @property
    def zeta(self):
        return self.C / (2 * math.sqrt(self.K * self.M))


@dataclass
class Contact:
    """Absorber dissipation and contact law.

    c_phi : equivalent viscous rolling damping as in the thesis (N m s/rad on phi).
            In the 3-DOF model it is applied as a contact couple on the absorber spin,
            -c_th*thetadot with c_th = c_phi/kappa^2, which reduces exactly to the thesis
            term c_phi*phidot under rolling without slip (assumption for slip phases).
    mu_s, mu_k : static / kinetic Coulomb friction at the cylinder-track contact.
    delta_rr : rolling-resistance lever arm [m]; couple = -delta_rr*N*sgn(thetadot).
    no_slip : True -> thesis model (rolling without slip enforced, friction only monitored).
    """
    c_phi: float = 0.0
    mu_s: float = math.inf
    mu_k: float = math.inf
    delta_rr: float = 0.0
    no_slip: bool = True
    omega_eps: float = 1e-3   # [rad/s] numerical smoothing of sgn() in rolling resistance
    v_eps: float = 1e-4       # [m/s] numerical smoothing of sgn() in rail friction
    prov: Provenance = field(default_factory=Provenance)


@dataclass
class System:
    ab: Absorber
    pr: Primary
    ct: Contact

    @property
    def mu(self):
        return self.ab.m_a / self.pr.M

    @property
    def mu_eff(self):
        return self.ab.m_eq / self.pr.M

    def with_(self, **kw):  # noqa
        """Copy with changed fields, e.g. sys.with_(h=0.0, c_phi=0.0, M=12.0)."""
        ab, pr, ct = self.ab, self.pr, self.ct
        for k, v in kw.items():
            if hasattr(ab, k) and not isinstance(getattr(type(ab), k, None), property):
                ab = replace(ab, **{k: v})
            elif hasattr(pr, k) and not isinstance(getattr(type(pr), k, None), property):
                pr = replace(pr, **{k: v})
            elif hasattr(ct, k):
                ct = replace(ct, **{k: v})
            else:
                raise KeyError(k)
        return System(ab, pr, ct)

    def summary(self):
        a = self.ab
        return dict(m_a=a.m_a, e=a.e, rho=a.rho, kappa=a.kappa, I_G=a.I_G, A0=a.A0, J0=a.J0,
                    k_phi=a.k_phi, f0=a.f0, eta=a.eta, m_eq=a.m_eq, mu=self.mu, mu_eff=self.mu_eff,
                    h_crit=a.h_crit, f_primary=self.pr.f_n, zeta_primary=self.pr.zeta)
