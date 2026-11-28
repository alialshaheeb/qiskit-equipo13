"""Role 1 — Potential energy surface (PES) of H2.

What's here:
  * exact_energy(R)       : exact (FCI) energy of H2 in STO-3G, from analytic integrals
                            (Szabo & Ostlund). This is exactly what a perfect VQE should give.
  * hf_energy(R)          : Hartree-Fock energy (useful baseline / Option A starting state).
  * qubit_hamiltonian_1q  : the fully tapered 1-qubit Hamiltonian of H2/STO-3G (for quick
                            VQE tests and for Option A).
  * fit_morse             : smooth a noisy PES (e.g. from hardware) before passing it to Track 3.
  * save_pes / load_pes   : the JSON handoff files in data/.

TODO (role 1): plug the VQE from the Track 1 tutorial notebook in, evaluate it at the
8 grid points from config.grid(), and save with save_pes(..., source="vqe_sim"/"vqe_hw").

Run `python -m src.pes` from the repo root to (re)generate data/pes_exact.json.
All energies in hartree, distances in bohr.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit
from scipy.special import erf

# ------------------------------------------------------------------ STO-3G for H (zeta = 1.24)
_ZETA = 1.24
_ALPHA = np.array([0.109818, 0.405771, 2.22766]) * _ZETA**2
_COEF = np.array([0.444635, 0.535328, 0.154329])
_NORM = (2 * _ALPHA / np.pi) ** 0.75          # primitive normalisation
_D = _COEF * _NORM                            # contraction coefficients incl. normalisation


def _f0(t):
    t = np.asarray(t, dtype=float)
    out = np.ones_like(t)
    m = t > 1e-10
    out[m] = 0.5 * np.sqrt(np.pi / t[m]) * erf(np.sqrt(t[m]))
    return out


def _integrals(R):
    """AO integrals for two 1s STO-3G functions on the z axis at 0 and R."""
    centers = np.array([0.0, R])
    a = _ALPHA[:, None]; b = _ALPHA[None, :]
    S = np.zeros((2, 2)); T = np.zeros((2, 2)); V = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            A, B = centers[i], centers[j]
            p = a + b; AB2 = (A - B) ** 2
            P = (a * A + b * B) / p
            pre = np.exp(-a * b / p * AB2)
            dd = _D[:, None] * _D[None, :]
            S[i, j] = np.sum(dd * (np.pi / p) ** 1.5 * pre)
            T[i, j] = np.sum(dd * a * b / p * (3 - 2 * a * b / p * AB2) * (np.pi / p) ** 1.5 * pre)
            for C in centers:  # both nuclei, Z = 1
                V[i, j] += np.sum(dd * (-2 * np.pi / p) * pre * _f0(p * (P - C) ** 2))
    # two-electron integrals (ij|kl), chemists' notation
    eri = np.zeros((2, 2, 2, 2))
    al = _ALPHA
    for i in range(2):
        for j in range(2):
            for k in range(2):
                for l in range(2):
                    A, B, C, Dc = centers[[i, j, k, l]]
                    tot = 0.0
                    for pa in range(3):
                        for pb in range(3):
                            p = al[pa] + al[pb]
                            P = (al[pa] * A + al[pb] * B) / p
                            Kab = np.exp(-al[pa] * al[pb] / p * (A - B) ** 2)
                            for pc in range(3):
                                for pd in range(3):
                                    q = al[pc] + al[pd]
                                    Q = (al[pc] * C + al[pd] * Dc) / q
                                    Kcd = np.exp(-al[pc] * al[pd] / q * (C - Dc) ** 2)
                                    tot += (_D[pa] * _D[pb] * _D[pc] * _D[pd]
                                            * 2 * np.pi**2.5 / (p * q * np.sqrt(p + q))
                                            * Kab * Kcd * _f0(p * q / (p + q) * (P - Q) ** 2))
                    eri[i, j, k, l] = tot
    return S, T + V, eri


def _mo_quantities(R):
    """Return E_HF, E_doubly-excited, coupling K (all electronic, hartree) at distance R."""
    S, h, eri = _integrals(R)
    s = S[0, 1]
    C = np.array([[1, 1], [1, -1]], float)
    C[:, 0] /= np.sqrt(2 * (1 + s))     # sigma_g (bonding)
    C[:, 1] /= np.sqrt(2 * (1 - s))     # sigma_u (antibonding)
    hmo = C.T @ h @ C
    g = np.einsum("pi,qj,rk,sl,pqrs->ijkl", C, C, C, C, eri)
    e_hf = 2 * hmo[0, 0] + g[0, 0, 0, 0]
    e_d = 2 * hmo[1, 1] + g[1, 1, 1, 1]
    k = g[0, 1, 0, 1]
    return e_hf, e_d, k


def qubit_hamiltonian_1q(R):
    """Fully tapered 1-qubit Hamiltonian H = c_I I + c_Z Z + c_X X (incl. nuclear repulsion).

    |0> = Hartree-Fock (sigma_g^2), |1> = doubly excited (sigma_u^2).
    In STO-3G these are the only two determinants that mix, so this 2x2 is the exact FCI.
    Returns a qiskit SparsePauliOp.
    """
    from qiskit.quantum_info import SparsePauliOp
    e_hf, e_d, k = _mo_quantities(R)
    enuc = 1.0 / R
    return SparsePauliOp.from_list([("I", (e_hf + e_d) / 2 + enuc),
                                    ("Z", (e_hf - e_d) / 2),
                                    ("X", k)])


def exact_energy(R):
    """FCI energy (hartree) at bond length R (bohr). Accepts scalars or arrays."""
    R = np.atleast_1d(np.asarray(R, float))
    out = np.empty_like(R)
    for i, r in enumerate(R):
        e_hf, e_d, k = _mo_quantities(r)
        out[i] = np.linalg.eigvalsh([[e_hf, k], [k, e_d]])[0] + 1.0 / r
    return out if out.size > 1 else out[0]


def hf_energy(R):
    R = np.atleast_1d(np.asarray(R, float))
    out = np.array([_mo_quantities(r)[0] + 1.0 / r for r in R])
    return out if out.size > 1 else out[0]


def hf_weights(R):
    """(|c0|^2, |c1|^2): how much of the HF state is ground / excited state (Option A, table 6.3)."""
    e_hf, e_d, k = _mo_quantities(R)
    w, v = np.linalg.eigh([[e_hf, k], [k, e_d]])
    c0 = v[0, 0] ** 2
    return c0, 1 - c0


# ------------------------------------------------------------------ smoothing noisy PES
def morse(R, De, a, Re, E_inf):
    return De * (1 - np.exp(-a * (R - Re))) ** 2 - De + E_inf


def fit_morse(R, E, p0=None):
    """Fit a Morse curve to (R, E) points. Returns (params, function). Use on hardware PES."""
    R = np.asarray(R, float); E = np.asarray(E, float)
    if p0 is None:
        p0 = [0.2, 1.0, R[np.argmin(E)], E.min() + 0.2]
    params, _ = curve_fit(morse, R, E, p0=p0, maxfev=20000)
    return params, (lambda r: morse(np.asarray(r, float), *params))


# ------------------------------------------------------------------ JSON handoff
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def save_pes(x, V, source, path=None, **meta):
    """Write a PES handoff file. x in bohr, V in hartree (absolute energies)."""
    path = Path(path) if path else DATA_DIR / f"pes_{source}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"source": source, "units": {"x": "bohr", "V": "hartree"},
               "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "x": list(map(float, x)), "V": list(map(float, V)), **meta}
    path.write_text(json.dumps(payload, indent=2))
    return path


def load_pes(source="exact", path=None):
    path = Path(path) if path else DATA_DIR / f"pes_{source}.json"
    d = json.loads(path.read_text())
    return np.array(d["x"]), np.array(d["V"]), d


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from config import grid, HA_TO_EV, BOHR_TO_ANG

    print(f"Check vs Szabo-Ostlund at R=1.4 bohr: E_HF={hf_energy(1.4):.6f} (ref -1.116715), "
          f"E_FCI={exact_energy(1.4):.6f} (ref -1.137277)")
    x, _ = grid()
    V = exact_energy(x)
    p = save_pes(x, V, "exact", method="FCI/STO-3G analytic")
    Vmin = exact_energy(np.linspace(1.3, 1.5, 201)).min()
    print(f"wrote {p}")
    for xi, vi in zip(x, V):
        print(f"  x = {xi*BOHR_TO_ANG:.3f} Å   V - Vmin = {(vi - Vmin)*HA_TO_EV:6.3f} eV")
