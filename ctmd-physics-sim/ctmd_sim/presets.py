"""Laboratory configurations of the thesis (27 absorbers + bare SDOF).

Sources (thesis, signed copy 2026-12-08):
  Table 3.x 'masses' (Sec. 3.5.1)   m_c (cylinder with EVA), m_r, m_e, r, Above offsets   [measured]
  Table B.1 'Bdims' (App. B)        r_o, r_i, a, b, L_r                                   [measured/nominal dims]
  Sec. 3.5.1                        R = 168 mm, EVA 3 mm                                  [measured/nominal]
  Sec. 3.5.2                        M = 12.356 kg                                         [measured]
  Table 4.x 'baresdof' (Sec. 4.2.2) K = 667.7 N/m (1.17 Hz peak), C = 2.089 N s/m (1.15 %) [calculated from measured]
  Live script CTMD_Validation_100mm_4pct_Above: zeta_phi = 2.79 % (c_phi = 3.907e-3 N m s/rad),
                                    fitted on FV release 1 of that ONE configuration     [calibrated]
Below offsets are the mirrored Above offsets (h -> -h), Center h = 0.
"""
from .params import Absorber, Primary, Contact, System, Provenance
import math

R_TRACK = 0.168

# group key -> (r_o, r_i, a, b, L_r, m_c, m_r, m_e, h_above)  [m, kg]
LAB_GROUPS = {
    (100, 3): (0.053, 0.040, 0.032, 0.006, 0.080, 0.212, 0.027, 0.136, 0.003),
    (100, 4): (0.053, 0.040, 0.032, 0.025, 0.080, 0.212, 0.027, 0.259, 0.004),
    (100, 5): (0.053, 0.040, 0.032, 0.018, 0.080, 0.212, 0.027, 0.385, 0.005),
    (120, 3): (0.063, 0.045, 0.023, 0.011, 0.090, 0.218, 0.033, 0.136, 0.011),
    (120, 4): (0.063, 0.045, 0.032, 0.020, 0.090, 0.218, 0.033, 0.249, 0.010),
    (120, 5): (0.063, 0.045, 0.032, 0.023, 0.090, 0.218, 0.033, 0.378, 0.0095),
    (140, 3): (0.073, 0.060, 0.023, 0.011, 0.120, 0.209, 0.040, 0.139, 0.019),
    (140, 4): (0.073, 0.060, 0.023, 0.011, 0.120, 0.209, 0.040, 0.250, 0.017),
    (140, 5): (0.073, 0.060, 0.023, 0.011, 0.120, 0.209, 0.040, 0.373, 0.016),
}
POSITIONS = {'Above': 1.0, 'Center': 0.0, 'Below': -1.0}

ZETA_PHI_CAL = 0.0279   # calibrated, 100 mm 4 % Above only


def lab_absorber(diameter=100, ratio=4, position='Above'):
    r_o, r_i, a, b, L_r, m_c, m_r, m_e, h_up = LAB_GROUPS[(diameter, ratio)]
    p = Provenance()
    for k in ('m_c', 'm_r', 'm_e'):
        p.set(k, 'measured', 'thesis Table masses (Sec. 3.5.1)')
    for k in ('r_o', 'r_i', 'a', 'b', 'L_r'):
        p.set(k, 'measured', 'thesis Table B.1; L_r = 2 r_i')
    p.set('R', 'measured', 'thesis Sec. 3.5.1')
    p.set('h', 'measured', 'offset set with the tuning app (Above); Below mirrored')
    p.set('I_G', 'calculated', 'Eq. B.1, uniform shell incl. EVA (assumption: EVA same density as shell)')
    return Absorber(R=R_TRACK, r_o=r_o, r_i=r_i, m_c=m_c, m_r=m_r, m_e=m_e, a=a, b=b, L_r=L_r,
                    h=POSITIONS[position] * h_up, prov=p)


def lab_primary():
    p = Provenance()
    p.set('M', 'measured', 'thesis Sec. 3.5.2')
    p.set('K', 'calculated', 'M(2pi 1.17 Hz)^2, thesis Table bare SDOF')
    p.set('C', 'calculated', '2 zeta sqrt(KM), zeta = 1.15 % from N50 of bare-SDOF release')
    p.set('F_c', 'assumed', 'rail Coulomb friction not modelled in thesis; 0 = off')
    return Primary(M=12.356, K=667.7, C=2.089, prov=p)


def lab_system(diameter=100, ratio=4, position='Above', zeta_phi=ZETA_PHI_CAL, **contact):
    ab = lab_absorber(diameter, ratio, position)
    c_phi = 2 * zeta_phi * math.sqrt(ab.J0 * ab.k_phi) if ab.k_phi > 0 else 0.0
    ct = Contact(c_phi=c_phi, **contact)
    ct.prov.set('c_phi', 'calibrated' if (diameter, ratio, position) == (100, 4, 'Above') else 'assumed',
                'zeta_phi = 2.79 % fitted on 100 mm 4 % Above FV release 1 only; transferred elsewhere = assumption')
    ct.prov.set('mu_s', 'assumed', 'EVA-on-sandpaper friction never measured')
    ct.prov.set('delta_rr', 'assumed', 'rolling resistance never measured; 0 = off')
    return System(ab, lab_primary(), ct)
