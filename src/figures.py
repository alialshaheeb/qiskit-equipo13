"""Role 5 — The 4-panel figure (ideal simulation version).

    python -m src.figures            -> figures/overview.png

Swap in hardware/VQE results as they arrive: each panel is its own function, so you can
add a "hardware" curve to the axes it returns.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import (WINDOW, STRETCH_D, STAB_N_QUBITS, STAB_WINDOW, BREAK_RADIUS, grid,
                    BOHR_TO_ANG, HA_TO_EV, AU_TIME_TO_FS)
from src.pes import exact_energy
from src.reference import (nuclear_hamiltonian, gaussian_packet, exact_evolve, trotter_evolve,
                           expect_R, vibrational_levels, equilibrium, break_probability)

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
A, B = WINDOW
L = B - A


def panel_pes(ax, pes, Req, Vmin):
    R = np.linspace(0.7, 6.0, 400)
    ax.plot(R * BOHR_TO_ANG, (pes(R) - Vmin) * HA_TO_EV, "k-", label="FCI/STO-3G")
    x, _ = grid()
    ax.plot(x * BOHR_TO_ANG, (pes(x) - Vmin) * HA_TO_EV, "o", color="C3", label="3-qubit grid points")
    for E in vibrational_levels(pes, 6):
        ax.axhline((E - Vmin) * HA_TO_EV, color="C0", lw=0.7, alpha=0.6)
    ax.set(xlabel="R (Å)", ylabel="V(R) − V_min (eV)", ylim=(-0.3, 7), title="1 · PES + vibrational levels")
    ax.legend(fontsize=8)


def panel_vibration(ax, pes, Req, Vmin, period):
    x, _ = grid()
    V = pes(x) - Vmin
    H = nuclear_hamiltonian(V, L)
    psi0 = gaussian_packet(x, Req + STRETCH_D)
    t = np.linspace(0, 4 * period, 400)
    ax.plot(t * AU_TIME_TO_FS, expect_R(exact_evolve(H, psi0, t), x) * BOHR_TO_ANG, "k-", label="exact (3 qubits)")
    spp = 32
    tt = period / spp * np.arange(4 * spp + 1)
    Rt = expect_R(trotter_evolve(V, L, psi0, period / spp, 4 * spp, 2, return_all=True), x)
    ax.plot(tt * AU_TIME_TO_FS, Rt * BOHR_TO_ANG, ".", ms=3, color="C1", label="Trotter o2, 32 steps/period")
    ax.axhline((A + (L / 8) * 3.5) * BOHR_TO_ANG, color="gray", ls=":", lw=1, label="noise limit (window centre)")
    ax.set(xlabel="t (fs)", ylabel="⟨R⟩ (Å)", title="2 · Bond vibration")
    ax.legend(fontsize=8)


def panel_trotter(ax, pes, Req, Vmin, period):
    x, _ = grid()
    V = pes(x) - Vmin
    H = nuclear_hamiltonian(V, L)
    psi0 = gaussian_packet(x, Req + STRETCH_D)
    spps = np.array([4, 8, 16, 32, 64])
    for order in (1, 2):
        errs = []
        for spp in spps:
            dt = period / spp
            tr = expect_R(trotter_evolve(V, L, psi0, dt, 4 * spp, order, return_all=True), x)
            ex = expect_R(exact_evolve(H, psi0, dt * np.arange(4 * spp + 1)), x)
            errs.append(np.abs(tr - ex).max() * BOHR_TO_ANG)
        ax.loglog(spps, errs, "o-", label=f"order {order}")
    ax.set(xlabel="Trotter steps per period", ylabel="max |Δ⟨R⟩| (Å)", title="3 · Trotter error (ideal)")
    ax.legend(fontsize=8)


def panel_stability(ax, pes, Vmin):
    xs, _ = grid(STAB_N_QUBITS, STAB_WINDOW)
    Hs = nuclear_hamiltonian(pes(xs) - Vmin, STAB_WINDOW[1] - STAB_WINDOW[0])
    t = np.linspace(0, 13 / AU_TIME_TO_FS, 120)
    for R0 in (0.89, 0.47, 0.42):
        P = break_probability(exact_evolve(Hs, gaussian_packet(xs, R0 / BOHR_TO_ANG), t), xs, BREAK_RADIUS)
        ax.plot(t * AU_TIME_TO_FS, P, label=f"released from {R0} Å")
    ax.set(xlabel="t (fs)", ylabel="P(R > 2.1 Å)", title="4 · Does it break? (8 qubits, simulator)")
    ax.legend(fontsize=8)


def make_overview(path=None):
    pes = exact_energy
    Req, Vmin = equilibrium(pes)
    lev = vibrational_levels(pes, 2)
    period = 2 * np.pi / (lev[1] - lev[0])
    fig, axs = plt.subplots(2, 2, figsize=(12, 9))
    panel_pes(axs[0, 0], pes, Req, Vmin)
    panel_vibration(axs[0, 1], pes, Req, Vmin, period)
    panel_trotter(axs[1, 0], pes, Req, Vmin, period)
    panel_stability(axs[1, 1], pes, Vmin)
    fig.tight_layout()
    FIG_DIR.mkdir(exist_ok=True)
    path = Path(path) if path else FIG_DIR / "overview.png"
    fig.savefig(path, dpi=150)
    return path


if __name__ == "__main__":
    print(make_overview())
