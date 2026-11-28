"""Role 4 — Classical reference ("the truth") for the nuclear dynamics.

Everything here is plain numpy, no Qiskit, so it's fast and it's what the quantum
circuits get compared against.

  * nuclear_hamiltonian : H = p^2/2mu + V(x) on a periodic grid (same physics as the QFT circuit)
  * gaussian_packet     : initial wave packet
  * exact_evolve        : exact e^{-iHt} psi (no Trotter error)
  * trotter_evolve      : Trotterized evolution, order 1 or 2 (mirrors the circuit exactly)
  * expect_R            : <R>(t)
  * vib_frequency       : frequency of an <R>(t) signal (FFT + peak interpolation)
  * vibrational_levels  : E0, E1, ... on a fine grid -> nu_01, ZPE
  * break_probability   : P(R > BREAK_RADIUS) for the stability panel

Run `python -m src.reference` to reproduce the main numbers of the guide.
Atomic units throughout.
"""
from __future__ import annotations

import numpy as np

from config import (MU, N_QUBITS, WINDOW, SIGMA0, STRETCH_D, STAB_N_QUBITS, STAB_WINDOW,
                    BREAK_RADIUS, grid)


# ------------------------------------------------------------------ building blocks
def momenta(N, L):
    """Grid momenta in FFT order (0, 1, ..., N/2-1, -N/2, ..., -1) * 2pi/L."""
    m = np.arange(N)
    return 2 * np.pi / L * np.where(m < N // 2, m, m - N)


def kinetic_diag(N, L, mu=MU):
    return momenta(N, L) ** 2 / (2 * mu)


def nuclear_hamiltonian(V, L, mu=MU):
    """Dense N x N Hamiltonian. V: potential on the grid (hartree), L: window length (bohr)."""
    N = len(V)
    F = np.fft.fft(np.eye(N), axis=0, norm="ortho")      # unitary DFT
    T = F.conj().T @ np.diag(kinetic_diag(N, L, mu)) @ F
    return T + np.diag(V)


def gaussian_packet(x, center, sigma=SIGMA0):
    """Normalised Gaussian amplitudes on the grid. sigma = std of |psi|^2."""
    psi = np.exp(-((x - center) ** 2) / (4 * sigma**2)).astype(complex)
    return psi / np.linalg.norm(psi)


def expect_R(states, x):
    """<R> for one state (1D) or many states (rows)."""
    states = np.atleast_2d(states)
    out = (np.abs(states) ** 2) @ x
    return out if out.size > 1 else out[0]


# ------------------------------------------------------------------ time evolution
def exact_evolve(H, psi0, times):
    """States at each time, exact (diagonalisation). Returns array (len(times), N)."""
    w, U = np.linalg.eigh(H)
    c = U.conj().T @ psi0
    return np.array([U @ (np.exp(-1j * w * t) * c) for t in times])


def trotter_step_ops(V, L, dt, mu=MU):
    N = len(V)
    return (np.exp(-1j * V * dt), np.exp(-1j * V * dt / 2), np.exp(-1j * kinetic_diag(N, L, mu) * dt))


def trotter_evolve(V, L, psi0, dt, nsteps, order=2, mu=MU, return_all=False):
    """Split-operator evolution, identical in structure to src.dynamics.split_operator_circuit."""
    eV, eV2, eT = trotter_step_ops(V, L, dt, mu)
    psi = psi0.astype(complex).copy()
    out = [psi.copy()]
    for _ in range(nsteps):
        if order == 1:
            psi = eV * np.fft.ifft(eT * np.fft.fft(psi))
        else:
            psi = eV2 * np.fft.ifft(eT * np.fft.fft(eV2 * psi))
        if return_all:
            out.append(psi.copy())
    return np.array(out) if return_all else psi


# ------------------------------------------------------------------ analysis
def vib_frequency(signal, dt):
    """Dominant angular frequency (hartree, since hbar=1) of a real signal sampled every dt.
    Zero-padded FFT + parabolic peak interpolation. Multiply by HA_TO_CM1 for cm^-1."""
    s = np.asarray(signal, float) - np.mean(signal)
    s = s * np.hanning(len(s))
    nfft = 64 * len(s)
    spec = np.abs(np.fft.rfft(s, nfft))
    k = np.argmax(spec[1:]) + 1
    if 1 <= k < len(spec) - 1:
        a, b, c = np.log(spec[k - 1:k + 2] + 1e-300)
        k = k + 0.5 * (a - c) / (a - 2 * b + c)
    freq = k / (nfft * dt)                      # cycles per a.u. time
    return 2 * np.pi * freq


def vibrational_levels(pes, n_levels=5, window=(0.6, 8.0), N=1024, mu=MU):
    """Lowest vibrational energies on a fine grid. pes: callable V(R)."""
    x = np.linspace(*window, N, endpoint=False)
    L = window[1] - window[0]
    H = nuclear_hamiltonian(pes(x), L, mu)
    return np.linalg.eigvalsh(H)[:n_levels]


def break_probability(states, x, radius=BREAK_RADIUS):
    states = np.atleast_2d(states)
    return (np.abs(states[:, x > radius]) ** 2).sum(axis=1)


# ------------------------------------------------------------------ convenience
def equilibrium(pes):
    from scipy.optimize import minimize_scalar
    r = minimize_scalar(lambda R: float(pes(R)), bounds=(1.0, 2.0), method="bounded")
    return r.x, float(pes(r.x))


if __name__ == "__main__":
    from config import BOHR_TO_ANG, HA_TO_EV, HA_TO_CM1, AU_TIME_TO_FS
    from src.pes import exact_energy

    pes = exact_energy
    Req, Vmin = equilibrium(pes)
    Vinf = pes(50.0)
    lev = vibrational_levels(pes)
    curv = (pes(Req + 1e-3) - 2 * Vmin + pes(Req - 1e-3)) / 1e-6
    print("== Panel 1 (guide table 5.1) ==")
    print(f"R_eq        {Req*BOHR_TO_ANG:.3f} Å        (guide 0.735)")
    print(f"D_e         {(Vinf-Vmin)*HA_TO_EV:.2f} eV        (guide 5.55)")
    print(f"ZPE         {(lev[0]-Vmin)*HA_TO_EV:.2f} eV        (guide 0.31)")
    print(f"nu_01       {(lev[1]-lev[0])*HA_TO_CM1:.0f} cm^-1    (guide 4764)")
    print(f"harmonic    {np.sqrt(curv/MU)*HA_TO_CM1:.0f} cm^-1    (guide 5002)")

    # ---- Panel 2: 3-qubit grid vs fine grid
    x3, dx3 = grid()
    L3 = WINDOW[1] - WINDOW[0]
    V3 = pes(x3) - Vmin
    H3 = nuclear_hamiltonian(V3, L3)
    period = 2 * np.pi / (lev[1] - lev[0])
    t = np.linspace(0, 4 * period, 400)
    R3 = expect_R(exact_evolve(H3, gaussian_packet(x3, Req + STRETCH_D), t), x3)
    xf = np.linspace(0.4, 0.4 + 512 * 0.0125, 512, endpoint=False)   # fine reference grid
    Hf = nuclear_hamiltonian(pes(xf) - Vmin, 512 * 0.0125)
    Rf = expect_R(exact_evolve(Hf, gaussian_packet(xf, Req + STRETCH_D), t), xf)
    print("\n== Panel 2 ==")
    print(f"period      {period*AU_TIME_TO_FS:.2f} fs       (guide ~7)")
    print(f"<R> range   {R3.min()*BOHR_TO_ANG:.3f} - {R3.max()*BOHR_TO_ANG:.3f} Å   (guide 0.66 - 0.89)")
    print(f"max |3q - fine| over 4 periods: {np.abs(R3-Rf).max()*BOHR_TO_ANG:.4f} Å   (guide <= 0.005)")

    print("\n  frequency vs stretch (fine grid, 12 periods):")
    t12 = np.linspace(0, 12 * period, 2400)
    for d in [0.05, 0.15, 0.30, 0.50]:
        Rt = expect_R(exact_evolve(Hf, gaussian_packet(xf, Req + d), t12), xf)
        print(f"   d={d:.2f} bohr -> {vib_frequency(Rt, t12[1]-t12[0])*HA_TO_CM1:.0f} cm^-1")

    print("\n== Panel 3 (max error in <R>, Å, 4 periods, 3 qubits) ==")
    psi0 = gaussian_packet(x3, Req + STRETCH_D)
    for order in (1, 2):
        row = []
        for spp in (4, 8, 16, 32, 64):
            dt = period / spp
            tr = trotter_evolve(V3, L3, psi0, dt, 4 * spp, order, return_all=True)
            ex = exact_evolve(H3, psi0, dt * np.arange(4 * spp + 1))
            row.append(np.abs(expect_R(tr, x3) - expect_R(ex, x3)).max() * BOHR_TO_ANG)
        print(f"  order {order}: " + "  ".join(f"{e:.4f}" for e in row))

    print("\n== Panel 4 (stability, 8 qubits, simulator only) ==")
    xs, _ = grid(STAB_N_QUBITS, STAB_WINDOW)
    Ls = STAB_WINDOW[1] - STAB_WINDOW[0]
    Hs = nuclear_hamiltonian(pes(xs) - Vmin, Ls)
    w, U = np.linalg.eigh(Hs)
    tfin = 13 / AU_TIME_TO_FS
    for R0_ang in (0.89, 0.47, 0.42):
        psi = gaussian_packet(xs, R0_ang / BOHR_TO_ANG)
        c2 = np.abs(U.conj().T @ psi) ** 2
        above = c2[w > Vinf - Vmin].sum()
        Pb = break_probability(exact_evolve(Hs, psi, [tfin]), xs)[0]
        print(f"  from {R0_ang:.2f} Å: <E>={c2@w*HA_TO_EV:.2f} eV, weight above D_e={above:.3f}, "
              f"P(R>2.1 Å)={Pb:.3f}")
