# Team 13 · Qiskit Fall Fest Madrid 2026

This repo has two parts:

- **`track1/`: the official BasQ challenge 1 (quantum chemistry).** Beginner: the HeH⁺ energy curve. Intermediate: LiH with fewer quantum resources. Start with `track1/README.md`.
- **Everything else: the Track 1 + Track 3 prototype** (H₂ bond vibration), described below.

---

# H₂ in motion: from a VQE energy curve to bond vibration on qubits

**Qiskit Fall Fest Madrid 2026 · Track 1 + Track 3 combined prototype**

Track 1 computes the potential energy surface (PES) of H₂. We feed 8 points of that PES into a
3-qubit split-operator circuit (Track 3) that simulates the nuclei moving: the bond vibrates,
and with enough energy, it breaks.

> ⚠️ Still to confirm with BasQ mentors: which category this competes in (Track 1, Track 3 or own challenge).

## Quick start

```bash
pip install -r requirements.txt
pytest -q tests                # 15 tests, ~2 s — must pass before anything goes to hardware
python -m src.pes              # writes data/pes_exact.json (the 8 grid energies)
python -m src.reference        # reproduces the guide's numbers (panels 1–4)
python -m src.figures          # figures/overview.png (4-panel figure, ideal simulation)
```

In a notebook under `notebooks/`, start with:
```python
import sys; sys.path.insert(0, "..")
```

## Team and ownership

| Role | Owner | Files | Delivers |
|---|---|---|---|
| 1. PES / VQE (Track 1) | _name_ | `src/pes.py` | Panel 1, PES-noise sensitivity, `data/pes_vqe_*.json` |
| 2. Dynamics circuit (Track 3) | _name_ | `src/dynamics.py` | Panels 2 + 3 |
| 3. Hardware & mitigation | _name_ | `src/hardware.py` | U-curve, mitigation comparison |
| 4. Classical reference & physics | _name_ | `src/reference.py` | Panel 4, cross-validation table |
| 5. Integration & pitch | _name_ | `src/figures.py`, slides | Final figure, slides, demo |

## Conventions (read this)

- **Atomic units inside the code** (bohr, hartree, a.u. time ≈ 0.0242 fs, electron masses).
  Convert to Å / eV / fs / cm⁻¹ only for printing and plots. Constants are in `config.py`.
- **Grid:** 3 qubits, window [0.75, 2.35) bohr, 8 points x_k = 0.75 + 0.2·k bohr.
- **Handoff between roles 1 → 2:** `data/pes_<source>.json` with `x` (bohr) and `V` (hartree),
  written by `src.pes.save_pes`, read by `src.pes.load_pes`. Sources: `exact`, `vqe_sim`, `vqe_hw`.
- **Bit order:** Qiskit is little-endian; `R_observable` handles it and a test checks it.
- **Changing `config.py`?** Say so in the group chat first.

## Repo layout

```
config.py          shared constants and units
src/pes.py         exact FCI/STO-3G PES, 1-qubit H2 Hamiltonian, Morse fit, JSON handoff
src/reference.py   numpy "truth": exact + Trotter evolution, frequencies, levels, break probability
src/dynamics.py    Qiskit circuits: split-operator Trotter, <R> observable, exact-unitary baseline
src/hardware.py    backends, 2-qubit gate counts, Runtime Estimator with TREX/ZNE/DD, job log
src/figures.py     the 4-panel figure
tests/             circuit vs numpy, bit order, convergence order, PES checks
data/              PES handoff files
results/           raw outputs + results/jobs.jsonl (every hardware job id)
figures/           final panels
notebooks/         one personal notebook per person (outputs stripped)
```

## What has been verified (and what hasn't)

Verified here with Qiskit 2.6.2 (ideal simulation):
- PES reproduces Szabo & Ostlund (E_HF = −1.116715, E_FCI = −1.137277 Ha at 1.4 bohr) and the guide's 8 grid energies exactly.
- Panel 1 numbers match the guide: R_eq 0.735 Å, D_e 5.55 eV, ZPE 0.31 eV, ν₀₁ 4764 cm⁻¹, harmonic 5002 cm⁻¹.
- The split-operator **circuit reproduces the numpy evolution exactly** (orders 1 and 2), and the ⟨R⟩ Pauli observable has the correct bit order.
- Order-2 Trotter error falls 4× per doubling of steps.
- H₂/STO-3G fits in **1 qubit** after full tapering (`qubit_hamiltonian_1q`, tested against FCI).
- Noisy local simulation (FakeFez): noise pulls ⟨R⟩ toward the window centre (0.767 Å) and flattens the oscillation, as the guide predicts.

**Measured gate counts** (transpiled to FakeFez/FakeTorino, opt. level 3), replacing the guide's estimates:
- order-2 Trotter: ~44 CZ for 1 step, then **~30 CZ per extra step** (the guide estimated 24 before routing)
- exact-unitary baseline: **~32 CZ** (the guide estimated ~20)
- state prep alone: ~5 CZ

Not verified:
- Real hardware runs. The Runtime path in `src/hardware.py` builds valid options but hasn't been submitted.
- VQE (role 1 plugs in the Track 1 tutorial pipeline).
- Option A (electronic dynamics), not started.

## Never commit

Your IBM Quantum token. Save it once locally with `QiskitRuntimeService.save_account(...)`.
