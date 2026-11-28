"""Shared constants for the whole team.

RULE: everything inside the code is in ATOMIC UNITS
(bohr, hartree, atomic time units, electron masses).
Convert to Å / eV / fs / cm^-1 ONLY when printing or plotting.

Don't change a value here without telling the group chat — every module reads it.
"""

# ---------------------------------------------------------------- unit conversions
BOHR_TO_ANG = 0.529177210903
ANG_TO_BOHR = 1.0 / BOHR_TO_ANG
HA_TO_EV = 27.211386245988
HA_TO_CM1 = 219474.6313632
AU_TIME_TO_FS = 0.02418884326585747
FS_TO_AU_TIME = 1.0 / AU_TIME_TO_FS

# ---------------------------------------------------------------- molecule (H2)
M_H = 1837.15267            # mass of an H atom (proton + electron), electron masses
MU = M_H / 2.0              # reduced mass of H2, ~918.6 m_e

# ---------------------------------------------------------------- nuclear grid (Track 3)
N_QUBITS = 3                # 2**3 = 8 grid points
WINDOW = (0.75, 2.35)       # [a, b) in bohr  -> x_k = 0.75 ... 2.15 bohr (0.397 ... 1.138 Å)

# ---------------------------------------------------------------- initial wave packet
STRETCH_D = 0.30            # initial stretch from R_eq, bohr
SIGMA0 = 0.155              # packet width (harmonic ground-state width), bohr

# ---------------------------------------------------------------- stability test (simulator only)
STAB_N_QUBITS = 8           # 256 points
STAB_WINDOW = (0.5, 20.0)   # bohr, big box so the periodic QFT boundary doesn't matter (~10.6 Å)
BREAK_RADIUS = 4.0          # bohr (~2.1 Å): beyond this we call the molecule "broken"


def grid(n_qubits=N_QUBITS, window=WINDOW):
    """Positions x_k (bohr) and spacing for an n-qubit register."""
    import numpy as np
    a, b = window
    N = 2 ** n_qubits
    dx = (b - a) / N
    return a + dx * np.arange(N), dx
