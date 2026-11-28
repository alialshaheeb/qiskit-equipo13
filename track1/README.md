# Track 1 — BasQ challenge 1 (quantum chemistry)

Built on the official tutorial `challenge_1_tutorial.ipynb` (B. Tirado, BasQ Qiskit Fall Fest 2026).
Run the notebooks from this folder (`chem.py` is imported from here).

| File | Level | What it does | Runtime |
|---|---|---|---|
| `chem.py` | — | Molecules (H2, HeH+, LiH, BeH2), reductions, mappers, ansätze, filtered exact solver, VQE, CZ counts, measurement groups, shot estimate, noisy simulation | — |
| `01_beginner_HeH+_PES.ipynb` | Beginner | HeH⁺ energy curve with VQE vs HF vs exact; equilibrium, dissociation; 4 vs 2 qubits under noise | ~1 min |
| `02_intermediate_LiH_resources.ipynb` | Intermediate | LiH: freeze core, active space, parity, tapering, ansatz choice, measurement grouping; LiH curve with the 4-qubit setup | ~8 min |

## ⚠️ Trap in the tutorial
`NumPyMinimumEigensolver()` with no filter searches every electron number. For HeH⁺ and LiH it
returns a state with the wrong number of electrons (0.47 Ha too low for HeH⁺ at 1.5 Å). Always use
`chem.exact_energy`, which filters to the right electron count.

## Key results (ideal simulation + noisy local copy of an IBM Heron device, FakeFez)

**Beginner (HeH⁺, STO-3G):** VQE = exact to about 2×10⁻⁷ Ha along the whole curve. R_eq = 0.914 Å
(measured 0.772 Å; the gap is the STO-3G basis). Tapering takes it from 4 qubits / 45 CZ to **2 qubits / 2 CZ**, and the noisy error drops from 105 to 7 mHa.

**Intermediate (LiH, STO-3G, 1.6 Å):**

| Setup | Qubits | CZ | Error vs FCI | Noisy error |
|---|---|---|---|---|
| Full, JW, UCCSD | 12 | 8,460 | 0 (exact in space) | — |
| Frozen core, tapered, UCCSD | 6 | 376 | 0.23 mHa | 769 mHa |
| Active (2e,3o), tapered, UCCSD | 4 | 137 | 1.25 mHa | 201 mHa |
| **Active (2e,3o), tapered, HEA 3 layers** | **4** | **9** | **1.27 mHa** | **24 mHa** |

Measurement circuits: 136 groups → 25. Shots for 1.6 mHa statistical error: about 10⁵.
Limits: the 3-orbital active space exceeds chemical accuracy below about 1.3 Å (use (2e,4o) there, 5 qubits).
Noise without mitigation is still above chemical accuracy, so the next step is TREX + ZNE on real hardware.
