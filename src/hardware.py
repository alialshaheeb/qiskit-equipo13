"""Role 3 — Running on IBM hardware (or a noisy local copy of it) with error mitigation.

Typical use:
    from src.hardware import get_backend, run_estimator, count_2q
    backend = get_backend("ibm_fez")          # or get_backend("fake")  for local noisy sim
    evs, stds, job_id = run_estimator(circuits, R_observable(a, b, 3), backend,
                                      mitigation="zne", tag="trotter_4steps")

Token: save it ONCE on your own machine, never in the repo:
    from qiskit_ibm_runtime import QiskitRuntimeService
    QiskitRuntimeService.save_account(channel="ibm_quantum_platform", token="...", instance="...")

Every real job is appended to results/jobs.jsonl (job id, backend, settings) so you can
re-fetch results later with  QiskitRuntimeService().job(job_id).result().

Measured 2-qubit gate counts (transpiled to FakeFez / FakeTorino, optimization_level=3):
    state prep only          ~5 CZ
    order-2 Trotter          ~44 CZ for 1 step, then ~30 CZ per extra step
    exact unitary baseline   ~32 CZ (fixed, any t)
Cheapest possible noise baseline: prepare the exact final state psi(t) directly with
StatePreparation (~5 CZ). It isn't "dynamics", but it shows the hardware noise floor.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from qiskit import transpile
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def get_backend(name="fake"):
    """'fake' -> local noisy copy of a Heron device (no account needed, no queue).
    'least_busy' -> least busy real device. Anything else -> that real device by name."""
    if name == "fake":
        from qiskit_ibm_runtime.fake_provider import FakeFez
        return FakeFez()
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService()
    if name == "least_busy":
        return service.least_busy(operational=True, simulator=False)
    return service.backend(name)


def count_2q(qc, backend, optimization_level=3, seed=1):
    """Number of 2-qubit gates after transpiling for this backend (what actually costs fidelity)."""
    isa = transpile(qc, backend, optimization_level=optimization_level, seed_transpiler=seed)
    ops = isa.count_ops()
    return sum(v for k, v in ops.items() if k in ("cz", "ecr", "cx"))


def _configure(est, mitigation, shots):
    o = est.options
    o.default_shots = shots
    if mitigation == "none":
        o.resilience_level = 0
        return
    # TREX (readout mitigation) + dynamical decoupling + gate twirling are cheap: always on
    o.resilience_level = 1
    o.resilience.measure_mitigation = True
    o.dynamical_decoupling.enable = True
    o.dynamical_decoupling.sequence_type = "XpXm"
    o.twirling.enable_gates = True
    if mitigation == "zne":
        o.resilience.zne_mitigation = True
        o.resilience.zne.noise_factors = (1, 3, 5)
        o.resilience.zne.extrapolator = ("exponential", "linear")


def run_estimator(circuits, observable, backend, mitigation="zne", shots=4096, tag="",
                  optimization_level=3):
    """Estimate <observable> for each circuit. mitigation: 'none' | 'trex' | 'zne'.
    Returns (expectation values, standard errors, job_id)."""
    from qiskit_ibm_runtime import EstimatorV2

    pm = generate_preset_pass_manager(optimization_level=optimization_level, backend=backend,
                                      seed_transpiler=1)
    pubs = []
    for qc in circuits:
        isa = pm.run(qc)
        pubs.append((isa, observable.apply_layout(isa.layout)))

    if _is_fake(backend):
        # Local noisy simulation. Mitigation options are NOT applied here (Runtime-only);
        # use it to see what raw noise does to the curve before spending hardware time.
        from qiskit_aer import AerSimulator
        from qiskit_aer.primitives import EstimatorV2 as AerEstimator
        noise = AerSimulator.from_backend(backend).options.noise_model
        est = AerEstimator(options={"default_precision": 1 / np.sqrt(shots),
                                    "backend_options": {"noise_model": noise}})
        job = est.run(pubs)
    else:
        est = EstimatorV2(mode=backend)
        _configure(est, mitigation, shots)
        job = est.run(pubs)
    res = job.result()
    evs = np.array([float(r.data.evs) for r in res])
    stds = np.array([float(r.data.stds) for r in res])

    if _is_fake(backend):
        return evs, stds, None
    job_id = job.job_id()
    _log_job(job_id, backend, mitigation, shots, tag, len(circuits),
             [count_2q(qc, backend) for qc in circuits[:1]])
    return evs, stds, job_id


def _is_fake(backend):
    return getattr(backend, "name", "").startswith("fake")


def _log_job(job_id, backend, mitigation, shots, tag, n_circuits, cz_first):
    RESULTS_DIR.mkdir(exist_ok=True)
    entry = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "job_id": job_id, "backend": getattr(backend, "name", str(backend)),
             "mitigation": mitigation, "shots": shots, "tag": tag,
             "n_circuits": n_circuits, "twoq_first_circuit": cz_first}
    with open(RESULTS_DIR / "jobs.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")
