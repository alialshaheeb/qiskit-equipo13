# Track 1 — BasQ challenge 1 (quantum chemistry)

Built on the official tutorial `challenge_1_tutorial.ipynb` (B. Tirado, BasQ Qiskit Fall Fest 2026).
Run the notebooks from this folder (`chem.py` is imported from here).

| File | Level | What it does | Runtime |
|---|---|---|---|
| `chem.py` | — | Molecules (H2, HeH+, LiH, BeH2), reductions, mappers, ansätze, filtered exact solver, VQE, CZ counts, measurement groups, shot estimate, noisy simulation | — |
| `01_beginner_HeH+_PES.ipynb` | Beginner | HeH⁺ energy curve with VQE vs HF vs exact; equilibrium, dissociation; 4 vs 2 qubits under noise | ~1 min |
| `02_intermediate_LiH_resources.ipynb` | Intermediate | LiH: freeze core, active space, parity, tapering, ansatz choice, measurement grouping; LiH curve with the 4-qubit setup | ~8 min |
| `03_lih_battery_study_data.ipynb` | Intermediate + extension | Reads `data/`: LiH chemistry numbers vs bigger models and experiment, charge transfer (dipole), noise + local ZNE, measurement budget, LiH/LiD vibration, bond breaking | ~10 s |
| `lih_study.py` | — | Generates everything in `data/` (`python lih_study.py pes|basis|noise|dynamics`) | ~30 min total |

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

## LiH study (notebook 03, data in `data/`)
- **Charge transfer:** the 4-qubit VQE dipole follows the exact one to within 0.09 D; the bond goes from ionic (q ≈ 0.6 at R_e) to neutral atoms between 2 and 3.5 Å.
- **Bigger models:** cc-pVTZ/CCSD(T) gives 1.596 Å, 1413 cm⁻¹, 5.82 D vs experiment 1.595 Å, 1405.5 cm⁻¹, 5.88 D, so the STO-3G gap is the basis, not the method.
- **Noise:** local ZNE recovers about 70% of the gate-noise error (24 → 7 mHa at 1.6 Å); about 1.3×10⁵ shots per point for chemical accuracy.
- **Dynamics:** LiH period 20.4 fs, LiD 27.0 fs (ratio 0.755); D₀ isotope shift 25.7 meV (experiment 22.1 meV); breaking is probabilistic and matches the share of energy above D_e.
- **Caveat:** beyond about 5 Å the RHF orbitals become unstable, so the long-range tail uses classical FCI. One isolated molecule, not the solid in a battery.
