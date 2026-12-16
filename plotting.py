import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as colors
from constants import *
from waveform import WaveformResult


plt.rcParams["text.usetex"] = True
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.size"] = 9

COLUMN_WIDTH = 3.32
TEXT_WIDTH = 6.97




def plot_polarizations(waveform: WaveformResult, plot_name=None):
    t = (waveform.t - waveform.t[-1]) / YEAR
    m1 = waveform.binary.m1 / M_SUN
    m2 = waveform.binary.m2 / M_SUN
    a0 = waveform.binary.a0 / PARSEC
    e0 = waveform.binary.e0

    hplus = waveform.hplus
    hcross = waveform.hcross

    fig, ax = plt.subplots(2, figsize=(TEXT_WIDTH, 0.75 * TEXT_WIDTH), layout="constrained")

    fig.suptitle(f"$M_1$=10$^{np.log10(m1):.0f}$ M$_{{sun}}$,  $M_2$=10$^{np.log10(m2):.0f}$ M$_{{sun}}$,  $e_0=${e0},  $a_0$=10$^{{{np.log10(a0):.0f}}}$ pc")
    ax[0].set_xlabel(r"$t \,[{\rm years}]$")
    ax[1].set_xlabel(r"$t \,[{\rm years}]$")
    ax[0].set_ylabel("$h(t)$")
    ax[1].set_ylabel("$h(t)$")

    inds0 = np.arange(0, 1000)
    inds1 = np.arange(-1000, -1)

    ax[0].plot(t[inds0], hplus[inds0], lw=0.75, c="black", label="plus polarization")
    ax[0].plot(t[inds0], hcross[inds0], ls=':', lw=0.75, c="black", label="cross polarization")
    ax[1].plot(t[inds1], hplus[inds1], lw=0.75, c="black", label="plus polarization")
    ax[1].plot(t[inds1], hcross[inds1], ls=':', lw=0.75, c="black", label="cross polarization")

    plt.legend()
    if plot_name!=None: 
        plt.savefig(plot_name)
    plt.show()