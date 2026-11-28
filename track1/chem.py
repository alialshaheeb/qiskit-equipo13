"""Track 1 helpers (BasQ challenge 1): molecules, reductions, VQE, resource counting.

Built on the official tutorial (B. Tirado, BasQ Qiskit Fall Fest 2026): same stack
(PySCFDriver -> mapper -> HartreeFock + UCCSD -> VQE), wrapped so we can sweep geometries
and compare resource-reduction strategies.

!! TRAP in the tutorial: NumPyMinimumEigensolver() with no filter searches ALL electron
!! numbers. For H2 that happens to be fine; for HeH+ or LiH it returns a state with the wrong
!! number of electrons (way too low). exact_energy() below always applies the filter.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

warnings.filterwarnings("ignore")

from qiskit import transpile
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import Statevector
from qiskit_algorithms import VQE, NumPyMinimumEigensolver
from qiskit_algorithms.optimizers import SLSQP
from qiskit_nature.second_q.algorithms import GroundStateEigensolver
from qiskit_nature.second_q.circuit.library import UCC, UCCSD, PUCCD, HartreeFock
from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import JordanWignerMapper, ParityMapper
from qiskit_nature.second_q.transformers import ActiveSpaceTransformer, FreezeCoreTransformer
from qiskit_nature.units import DistanceUnit

CHEM_ACC = 1.6e-3  # hartree (~1 kcal/mol)


# ------------------------------------------------------------------ molecules
def geometry(molecule: str, R: float) -> tuple[str, int]:
    """(atom string, charge) for a bond length R in Å."""
    if molecule == "H2":
        return f"H 0 0 0; H 0 0 {R}", 0
    if molecule == "HeH+":
        return f"He 0 0 0; H 0 0 {R}", 1
    if molecule == "LiH":
        return f"Li 0 0 0; H 0 0 {R}", 0
    if molecule == "BeH2":  # linear H-Be-H, R = Be-H distance
        return f"H 0 0 {-R}; Be 0 0 0; H 0 0 {R}", 0
    raise ValueError(molecule)


def build_problem(molecule: str, R: float, basis: str = "sto3g"):
    atom, charge = geometry(molecule, R)
    return PySCFDriver(atom=atom, basis=basis, charge=charge, spin=0,
                       unit=DistanceUnit.ANGSTROM).run()


# ------------------------------------------------------------------ reductions
def reduce_problem(problem, freeze_core=False, active=None):
    """active = (num_electrons, num_spatial_orbitals, active_orbital_indices or None)."""
    if active is not None:
        ne, no, idx = active
        return ActiveSpaceTransformer(ne, no, active_orbitals=idx).transform(problem)
    if freeze_core:
        return FreezeCoreTransformer().transform(problem)
    return problem


def sigma_active_space(problem, n_electrons=2):
    """Active space for linear molecules: drop the core orbital and any degenerate (pi) pairs.
    For LiH/STO-3G -> the 3 sigma valence orbitals. Chosen from orbital energies at THIS
    geometry, so it stays correct if the orbital order changes along the curve."""
    e = np.asarray(problem.orbital_energies)
    n_core = (sum(problem.num_particles) - n_electrons) // 2
    keep = []
    for i in range(n_core, len(e)):
        degenerate = any(abs(e[i] - e[j]) < 1e-5 for j in range(n_core, len(e)) if j != i)
        if not degenerate:
            keep.append(i)
    return (n_electrons, len(keep), keep)


def make_mapper(problem, kind="jw"):
    """'jw' | 'parity' (two-qubit reduction) | 'jw_tapered' (all Z2 symmetries) | 'parity_tapered'."""
    if kind == "jw":
        return JordanWignerMapper()
    if kind == "parity":
        return ParityMapper(num_particles=problem.num_particles)
    if kind == "jw_tapered":
        return problem.get_tapered_mapper(JordanWignerMapper())
    if kind == "parity_tapered":
        return problem.get_tapered_mapper(ParityMapper(num_particles=problem.num_particles))
    raise ValueError(kind)


def make_ansatz(problem, mapper, kind="uccsd"):
    """'uccsd' | 'uccd' (doubles only) | 'puccd' (paired doubles) | 'hea<reps>' e.g. 'hea2'
    (hardware-efficient: HF state + RY layers with a linear chain of CZ/CX, fits heavy-hex)."""
    hf = HartreeFock(problem.num_spatial_orbitals, problem.num_particles, mapper)
    if kind == "uccsd":
        return UCCSD(problem.num_spatial_orbitals, problem.num_particles, mapper, initial_state=hf)
    if kind == "uccd":
        return UCC(problem.num_spatial_orbitals, problem.num_particles, "d", mapper, initial_state=hf)
    if kind == "puccd":
        return PUCCD(problem.num_spatial_orbitals, problem.num_particles, mapper, initial_state=hf)
    if kind.startswith("hea"):
        from qiskit.circuit.library import real_amplitudes
        reps = int(kind[3:] or 1)
        var = real_amplitudes(hf.num_qubits, reps=reps, entanglement="linear")
        return hf.compose(var)
    raise ValueError(kind)


# ------------------------------------------------------------------ solvers
def exact_energy(problem, mapper=None):
    """Exact total energy in the correct electron-number sector (filtered)."""
    mapper = mapper or JordanWignerMapper()
    solver = NumPyMinimumEigensolver(filter_criterion=problem.get_default_filter_criterion())
    return GroundStateEigensolver(mapper, solver).solve(problem).total_energies[0]


def fci_energy(molecule, R, basis="sto3g"):
    """Full-space exact energy straight from PySCF (fast reference, no qubits involved)."""
    from pyscf import gto, scf, fci
    atom, charge = geometry(molecule, R)
    mol = gto.M(atom=atom, basis=basis, charge=charge, spin=0, unit="Angstrom", verbose=0)
    mf = scf.RHF(mol).run()
    return fci.FCI(mf).kernel()[0], mf.e_tot


@dataclass
class VQEResult:
    energy: float
    params: np.ndarray
    ansatz: object
    qubit_op: object
    constant: float          # nuclear repulsion + frozen-core energy etc. (added to <H>)
    n_evals: int = 0
    extra: dict = field(default_factory=dict)


def run_vqe(problem, mapper, ansatz_kind="uccsd", initial_point=None, maxiter=300):
    ansatz = make_ansatz(problem, mapper, ansatz_kind)
    vqe = VQE(StatevectorEstimator(), ansatz, SLSQP(maxiter=maxiter))
    vqe.initial_point = (np.zeros(ansatz.num_parameters) if initial_point is None
                         else np.asarray(initial_point))
    res = GroundStateEigensolver(mapper, vqe).solve(problem)
    qubit_op = mapper.map(problem.hamiltonian.second_q_op())
    const = float(sum(problem.hamiltonian.constants.values()))
    return VQEResult(res.total_energies[0], res.raw_result.optimal_point, ansatz, qubit_op, const,
                     res.raw_result.cost_function_evals)


# ------------------------------------------------------------------ resources
def bound_circuit(r: VQEResult):
    return r.ansatz.assign_parameters(r.params)


def ansatz_cz(problem, mapper, ansatz_kind, backend, seed=7):
    """CZ count of an ansatz WITHOUT running VQE (random non-zero angles, so the transpiler
    can't delete zero-angle gates). Use for setups too big to optimise in the time available."""
    a = make_ansatz(problem, mapper, ansatz_kind)
    rng = np.random.default_rng(seed)
    return count_cz(a.assign_parameters(rng.uniform(0.1, 0.5, a.num_parameters)), backend)[0], a.num_parameters


def count_cz(circuit, backend, seed=1):
    isa = transpile(circuit, backend, optimization_level=3, seed_transpiler=seed)
    ops = isa.count_ops()
    return sum(v for k, v in ops.items() if k in ("cz", "ecr", "cx")), isa


def measurement_groups(qubit_op):
    """Qubit-wise commuting groups = number of distinct circuits you must measure."""
    return qubit_op.group_commuting(qubit_wise=True)


def shots_for_chemical_accuracy(r: VQEResult, eps=CHEM_ACC, grouped=True):
    """Total shots so the statistical error of <H> is eps, with optimal shot allocation:
    N = (sum_g sigma_g)^2 / eps^2,  sigma_g^2 = <H_g^2> - <H_g>^2 in the VQE state."""
    psi = Statevector(bound_circuit(r))
    groups = measurement_groups(r.qubit_op) if grouped else [r.qubit_op[i] for i in range(len(r.qubit_op))]
    sig = 0.0
    for g in groups:
        g = g.simplify()
        m = psi.expectation_value(g).real
        m2 = psi.expectation_value((g @ g).simplify()).real
        sig += np.sqrt(max(m2 - m * m, 0.0))
    return int(np.ceil(sig**2 / eps**2))


def noisy_energy(r: VQEResult, backend, shots=None):
    """Energy of the optimised circuit on a noisy local copy of an IBM device (no mitigation).
    shots=None -> exact expectation under the noise model (isolates the gate-noise error)."""
    from qiskit_aer import AerSimulator
    from qiskit_aer.primitives import EstimatorV2 as AerEstimator
    _, isa = count_cz(bound_circuit(r), backend)
    noise = AerSimulator.from_backend(backend).options.noise_model
    opts = {"backend_options": {"noise_model": noise}}
    if shots is None:
        opts["run_options"] = {"approximation": True}
    else:
        opts["default_precision"] = 1 / np.sqrt(shots)
    est = AerEstimator(options=opts)
    ev = est.run([(isa, r.qubit_op.apply_layout(isa.layout))]).result()[0].data.evs
    return float(ev) + r.constant
