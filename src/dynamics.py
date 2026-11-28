"""Role 2 — The Track 3 circuit: nuclear wave packet on n qubits, split-operator Trotter.

One 2nd-order step:   e^{-iV dt/2} . QFT . e^{-iT dt} . QFT^dag . e^{-iV dt/2}
  * V is diagonal in position  -> DiagonalGate of phases
  * T = p^2/2mu is diagonal in momentum -> go there with a QFT, apply phases, come back
  * consecutive V/2 halves are merged into one full V

Verified against src.reference (exact numpy) in tests/test_dynamics.py.
Atomic units throughout. V should be shifted (V - V.min()) — only a global phase, but keeps
numbers small.
"""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import DiagonalGate, QFTGate, StatePreparation
from qiskit.quantum_info import SparsePauliOp

from config import MU
from src.reference import kinetic_diag


def split_operator_circuit(V, L, dt, nsteps, psi0, order=2, mu=MU):
    """Build the Trotter circuit.

    V      : potential on the 2^n grid points (hartree)
    L      : window length b - a (bohr)
    dt     : time step (a.u.)
    nsteps : number of Trotter steps
    psi0   : initial amplitudes (normalised, length 2^n, index = basis-state integer)
    order  : 1 or 2
    """
    V = np.asarray(V, float)
    N = len(V); n = int(round(np.log2(N)))
    assert 2**n == N, "len(V) must be a power of 2"

    Vfull = DiagonalGate(list(np.exp(-1j * V * dt)))
    Vhalf = DiagonalGate(list(np.exp(-1j * V * dt / 2)))
    K = DiagonalGate(list(np.exp(-1j * kinetic_diag(N, L, mu) * dt)))
    qft = QFTGate(n)
    q = list(range(n))

    qc = QuantumCircuit(n, name=f"split_op_o{order}_{nsteps}steps")
    qc.append(StatePreparation(list(psi0)), q)
    if nsteps == 0:
        return qc
    if order == 2:
        qc.append(Vhalf, q)
    for s in range(nsteps):
        # kinetic step in momentum basis (sign convention of the QFT doesn't matter: p^2 is even)
        qc.append(qft, q)
        qc.append(K, q)
        qc.append(qft.inverse(), q)
        if order == 1:
            qc.append(Vfull, q)
        else:
            qc.append(Vfull if s < nsteps - 1 else Vhalf, q)
    return qc


def R_observable(a, b, n):
    """<R> as a Pauli operator (bohr):  R = a + dx * k,  k = (N-1)/2 - 1/2 sum_j 2^j Z_j.
    Qiskit is little-endian: qubit j is the j-th character from the RIGHT of the label."""
    N = 2**n; dx = (b - a) / N
    terms = [("I" * n, a + dx * (N - 1) / 2)]
    for j in range(n):
        z = ["I"] * n
        z[n - 1 - j] = "Z"
        terms.append(("".join(z), -dx * 2**j / 2))
    return SparsePauliOp.from_list(terms)


def exact_unitary_circuit(H, t, psi0):
    """Hardware baseline: exact e^{-iHt} compiled as ONE n-qubit unitary (no Trotter error,
    fixed depth). Compare 'Trotter on hardware' vs this to separate algorithm vs hardware error."""
    from scipy.linalg import expm
    from qiskit.circuit.library import UnitaryGate
    n = int(round(np.log2(len(psi0))))
    qc = QuantumCircuit(n, name=f"exact_U_t{t:.1f}")
    qc.append(StatePreparation(list(psi0)), range(n))
    qc.append(UnitaryGate(expm(-1j * H * t)), range(n))
    return qc


def simulate_R(circuits, a, b):
    """Ideal <R> for a list of circuits via Statevector (bohr). Quick check before Aer/hardware."""
    from qiskit.quantum_info import Statevector
    n = circuits[0].num_qubits
    obs = R_observable(a, b, n)
    return np.array([Statevector(qc).expectation_value(obs).real for qc in circuits])
