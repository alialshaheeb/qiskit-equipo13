"""Run with:  pytest -q   (from the repo root)

If any of these fail after you change something, don't go to hardware until they pass.
"""
import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from config import WINDOW, STRETCH_D, grid
from src.pes import exact_energy, hf_energy, qubit_hamiltonian_1q
from src.reference import (nuclear_hamiltonian, gaussian_packet, exact_evolve, trotter_evolve,
                           expect_R, equilibrium)
from src.dynamics import split_operator_circuit, R_observable, exact_unitary_circuit, simulate_R

A, B = WINDOW
L = B - A


@pytest.fixture(scope="module")
def setup():
    x, _ = grid()
    Req, Vmin = equilibrium(exact_energy)
    V = exact_energy(x) - Vmin
    psi0 = gaussian_packet(x, Req + STRETCH_D)
    return x, V, psi0, nuclear_hamiltonian(V, L)


# ---------------------------------------------------------------- Track 1 side
def test_pes_matches_szabo_ostlund():
    assert hf_energy(1.4) == pytest.approx(-1.116715, abs=2e-6)
    assert exact_energy(1.4) == pytest.approx(-1.137277, abs=2e-6)


@pytest.mark.parametrize("R", [0.8, 1.4, 2.5, 4.0])
def test_one_qubit_hamiltonian_is_exact(R):
    H = qubit_hamiltonian_1q(R).to_matrix()
    assert np.linalg.eigvalsh(H)[0] == pytest.approx(exact_energy(R), abs=1e-10)


# ---------------------------------------------------------------- Track 3 side
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("nsteps", [1, 3, 10])
def test_circuit_matches_numpy_trotter(setup, order, nsteps):
    """The Qiskit circuit must reproduce the numpy split-operator state exactly (up to global phase)."""
    x, V, psi0, _ = setup
    dt = 40.0
    qc = split_operator_circuit(V, L, dt, nsteps, psi0, order=order)
    sv = Statevector(qc).data
    ref = trotter_evolve(V, L, psi0, dt, nsteps, order=order)
    assert abs(np.vdot(ref, sv)) ** 2 == pytest.approx(1.0, abs=1e-10)


def test_R_observable_bit_order(setup):
    """<R> measured as a Pauli observable must equal sum_k |psi_k|^2 x_k."""
    x, *_ = setup
    rng = np.random.default_rng(0)
    psi = rng.normal(size=8) + 1j * rng.normal(size=8)
    psi /= np.linalg.norm(psi)
    val = Statevector(psi).expectation_value(R_observable(A, B, 3)).real
    assert val == pytest.approx(expect_R(psi, x), abs=1e-12)


def test_exact_unitary_circuit(setup):
    x, V, psi0, H = setup
    t = 150.0
    sv = Statevector(exact_unitary_circuit(H, t, psi0)).data
    ref = exact_evolve(H, psi0, [t])[0]
    assert abs(np.vdot(ref, sv)) ** 2 == pytest.approx(1.0, abs=1e-10)


def test_second_order_converges_quadratically(setup):
    x, V, psi0, H = setup
    T_total = 290.0  # ~1 vibrational period in a.u.
    errs = []
    for n in (32, 64, 128):
        R_tr = expect_R(trotter_evolve(V, L, psi0, T_total / n, n, order=2), x)
        R_ex = expect_R(exact_evolve(H, psi0, [T_total])[0], x)
        errs.append(abs(R_tr - R_ex))
    assert errs[0] / errs[1] == pytest.approx(4, rel=0.3)
    assert errs[1] / errs[2] == pytest.approx(4, rel=0.3)


def test_simulate_R_end_to_end(setup):
    x, V, psi0, H = setup
    dt, steps = 290.0 / 32, [0, 8, 16, 24, 32]
    circs = [split_operator_circuit(V, L, dt, s, psi0) for s in steps]
    R_q = simulate_R(circs, A, B)
    R_np = [expect_R(trotter_evolve(V, L, psi0, dt, s), x) for s in steps]
    np.testing.assert_allclose(R_q, R_np, atol=1e-10)
