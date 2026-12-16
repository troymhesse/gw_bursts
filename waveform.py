import numpy as np
from dataclasses import dataclass
from constants import *
from evolution import BinaryParameters, EvolutionResult


@dataclass
class Observer:
    distance: float
    inclination: float
    omega: float



@dataclass
class WaveformResult:
    binary: BinaryParameters
    observer: Observer
    t: npt.NDArray[np.float64]
    h0: npt.NDArray[np.float64]
    hplus: npt.NDArray[np.float64]
    hcross: npt.NDArray[np.float64]




def quadrupole_estimate():
    rt = a * (1 - e**2) / (1 + e * np.cos(nu))
    return m_red * rt**2 * (np.cos(nu))**2


def quadrupole_derivative_estimate():
    rdot = np.sqrt(G * (m1 + m2) / a / (1 - e**2)) * e * np.sin(nu)
    nudot = np.sqrt(G * (m1 + m2) * a * (1 - e**2)) / rt**2
    x = rt * np.cos(nu)
    xdot = rdot * np.cos(nu) - rt * nudot * np.sin(nu)

    return 2 * m_red * (xdot**2 - G * (m1 + m2) * x**2 / rt**3)


# def strain_amplitude():
#     return 2 * G / C**4 / R * Qdotdot


def scalefree_hplus(ev: EvolutionResult, ob: Observer):
    # i = inclination, om = longitude of pericenter
    e = ev.e
    phi = ev.phi
    i = ob.inclination
    om = ob.omega
    return (
        -(1 + np.cos(i)**2) * 
        (np.cos(2*phi + 2*om) + 5/4*e*np.cos(phi + 2*om) + 1/4*e*np.cos(3*phi + 2*om) + 1/2*e**2*np.cos(2*om))
        + 1/2*e*np.sin(i)**2*(np.cos(phi)+e)
    )


def scalefree_hcross(ev: EvolutionResult, ob: Observer):
    # i = inclination, om = longitude of pericenter
    e = ev.e
    phi = ev.phi
    i = ob.inclination
    om = ob.omega
    return (
        -2*np.cos(i) * 
        (np.sin(2*phi + 2*om) + 5/4*e*np.sin(phi + 2*om) + 1/4*e*np.sin(3*phi + 2*om) + 1/2*e**2*np.sin(2*om))
    )


def polarizations(ev: EvolutionResult, ob: Observer):
    R = ob.distance
    eta = ev.binary.sym_mass_ratio()
    M = ev.binary.total_mass()
    p = ev.a * (1 - ev.e**2)

    h0 = 2 * eta / C**4 / R * (G * M)**2 / p

    hplus = h0 * scalefree_hplus(ev, ob)
    hcross = h0 * scalefree_hcross(ev, ob)

    return WaveformResult(ev.binary, ob, ev.t, h0, hplus, hcross)