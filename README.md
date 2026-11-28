# Lithium battery bonds on a quantum computer — LiH and LiF with VQE

**Team 13 · Qiskit Fall Fest Madrid 2026 · BasQ Track 1 (quantum chemistry)**

Everything is in one notebook: **[`lithium_battery_bonds_VQE.ipynb`](lithium_battery_bonds_VQE.ipynb)**. It computes every result and plot itself; no other files are needed.

Extension (in Spanish, not run yet): **[`LiH_LiF_campo_electrico_VQE.ipynb`](LiH_LiF_campo_electrico_VQE.ipynb)** is self-contained and compares LiH and LiF with one method for both (6-31G, CASSCF orbitals, UCCSD, 2 and 6 qubits). It has four sections:

1. The two energy curves.
2. How those curves change on real IBM hardware (`TRUE_Hardware = False` by default).
3. Both molecules under the same uniform fields (0.44–2.0 V/Å, both directions), with critical fields and a stability comparison.
4. What carries over to the application deliverable.

An appendix compares ansätze.

| Part | Level | Result (simulation, STO-3G) |
|---|---|---|
| A · HeH⁺ energy curve | Beginner | VQE = exact along the whole curve, on 2 qubits after symmetry tapering |
| B · LiH with fewer resources | Intermediate | 12 qubits / ~8,500 CZ → **4 qubits / 9 CZ**, within chemical accuracy from 1.3 Å; VQE also gets the dipole (ionic → covalent) |
| C · Toward real hardware | Intermediate | Zero-noise extrapolation removes ~70% of gate-noise error; ~10⁵ shots per energy; ready-to-run IBM hardware cell |
| D · LiF | Extension | Fluorine's lone pairs carry 80% of the correlation → 11 qubits (shape) / 13 qubits (chemical accuracy), ~22,000–49,000 CZ |
| E · Nuclear dynamics | Extension | Li–H bond vibration on 3 qubits, LiH vs LiD isotope effect, bond breaking as a probability |

## Run it

```bash
pip install -r requirements.txt
jupyter lab lithium_battery_bonds_VQE.ipynb
```

- PySCF needs Linux, macOS or WSL (it doesn't install on native Windows).
- A full run takes ~30 min. Set `QUICK = True` in the first cell for a ~5-minute test run.
- Real hardware: set `RUN_ON_HARDWARE = True` after saving your IBM Quantum account once with `QiskitRuntimeService.save_account(...)`. Never commit your token.

Built on the official BasQ tutorial: B. Tirado, *Ground-State Energy of a Molecule with VQE*, BasQ Qiskit Fall Fest 2026 (code: Apache 2.0).
