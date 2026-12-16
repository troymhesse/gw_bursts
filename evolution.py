import numpy as np
import numpy.typing as npt
from dataclasses import dataclass
from numba import njit
from constants import *
from numerical_tools import runge_kutta as rk


@dataclass
class NumericalSettings:
    atol: float
    etol: float



@dataclass
class BinaryParameters:
    m1: float
    m2: float
    a0: float
    e0: float

    def __post_init__(self):
        if self.m1 <= 0 or self.m2 <= 0:
            raise ValueError("Both masses must be positive")
        if not 0 <= self.e0 < 1:
            raise ValueError("Eccentricity must satisfy 0 <= e0 < 1")

    def total_mass(self):
        return self.m1 + self.m2

    def reduced_mass(self):
        return self.m1 * self.m2 / (self.m1 + self.m2)

    def sym_mass_ratio(self):
        return self.m1 * self.m2 / self.total_mass()**2

    def chirp_mass(self):
        return (self.m1 * self.m2)**(3/5) / (self.m1 + self.m2)**(1/5)

    def beta_peters(self):
        return 64 / 5 * G**3 * self.m1 * self.m2 * (self.m1 + self.m2) / C**5

    def coalescence_time(self):
        beta = self.beta_peters()
        return 768/425 * self.a0**4 / 4 / beta * (1 - self.e0**2)**(7/2)



@dataclass
class EvolutionResult:
    binary: BinaryParameters
    t: npt.NDArray[np.float64]
    a: npt.NDArray[np.float64]
    e: npt.NDArray[np.float64]
    phi: npt.NDArray[np.float64]



def diff_eqs(p: BinaryParameters):
    # Coupled ODEs for semimajor axis, eccentricity, and mean anomaly (from Peters 1964 and the Kepler problem)
    beta = p.beta_peters()
    da = lambda t, a, e, M: -beta / a**3 / (1-e**2)**(7/2) * (1 + 73/24 * e**2 + 37/96 * e**4)
    de = lambda t, a, e, M: -19/12 * beta * e / a**4 / (1-e**2)**(5/2) * (1 + 121/304 * e**2)
    dM = lambda t, a, e, M: np.sqrt(G * (p.m1 + p.m2) / a**3)

    return np.array([da, de, dM])


def newton_raphson(f, fprime, x0, tol=1e-13, max_iter=20):
    # Root solver; to be used in solving the Kepler problem
    x = np.array(x0, dtype=float, copy=True)
    for _ in range(max_iter):
        diff = f(x) / fprime(x)
        x -= diff
        if np.max(np.abs(diff)) < tol:
            break
    
    return x


def kepler_problem(ecc, mean_anom):
    # Kepler problem: eccentric anomaly from mean anomaly
    f = lambda ecc_anom: ecc_anom - ecc * np.sin(ecc_anom) - mean_anom
    fprime = lambda ecc_anom: 1 - ecc * np.cos(ecc_anom)

    # Initial guesses for low eccentricity
    mean_anom_guesses = mean_anom
    # Initial guesses for high eccentricity
    high_ecc = np.where(ecc >= 0.8)
    mean_anom_guesses[high_ecc] = mean_anom[high_ecc] + ecc[high_ecc] * np.sin(mean_anom[high_ecc])

    return newton_raphson(f, fprime, mean_anom_guesses)  # eccentric anomaly


def true_anom(ecc, ecc_anom):
        # true anomaly; phi = nu for newtonian gravity, ignoring precession to post-newtonian order
        return 2 * np.atan2(np.sqrt(1 + ecc) * np.tan(ecc_anom / 2), np.sqrt(1 - ecc))


def evolve_binary(p: BinaryParameters, tol=1e-5):
    M0 = 0
    Y0 = np.array([p.a0, p.e0, M0])
    dY = diff_eqs(p)

    smallest_period = 2 * np.pi * np.sqrt(p.a0**3 / G / (p.m1 + p.m2))
    dt = smallest_period / 100

    ti = 0
    tf = p.coalescence_time()

    t, Y = rk.rk45(dY, Y0, ti, tf, dt, tol, p.m1, p.m2)

    e = Y[1]
    M = Y[2]

    phi = true_anom(e, kepler_problem(e, M))

    return EvolutionResult(p, t, Y[0], Y[1], phi)