"""ctmd_sim: verified reference core for the rolling eccentric CTMD.

Independent of the thesis code. Physics convention follows the thesis (Ch.3):
phi rolling angle, theta absolute spin (same sense as phi), e>0 = CoM above axis,
x platform displacement relative to the base.
"""
from .params import Absorber, Primary, Contact, System, Provenance
from .presets import lab_absorber, lab_primary, LAB_GROUPS, lab_system
from .model import accelerations, energy, MODE_STICK, MODE_SLIP
from .simulate import simulate, Excitation
from . import analysis
