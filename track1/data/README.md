# LiH study data

Made by `track1/lih_study.py` (see the notebook `03_lih_battery_study_data.ipynb` for plots).
Units: R in Å, energies in hartree (Ha), dipoles in debye (D), frequencies in cm⁻¹, times in fs.
All quantum results are **simulations** (ideal statevector, or a noisy local copy of an IBM Heron device, FakeFez). Nothing here ran on real hardware.

| File | What it contains |
|---|---|
| `lih_pes.csv` | Energy curve, 24 points from 0.8 to 5.0 Å: Hartree-Fock, exact FCI (full space), best possible in the 4- and 5-qubit spaces, 4-qubit VQE (HEA, 3 layers, 9 CZ), dipole (FCI and VQE), effective charge q = μ/(eR), optimal VQE parameters |
| `lih_pes_with_sigma.csv` | Same, plus `sigma_sum` (shot-noise std per shot; divide by √shots) |
| `lih_basis.csv` | Same molecule in bigger chemistry models (classical): STO-3G, 6-31G, cc-pVDZ (FCI), cc-pVTZ (CCSD(T)): bond length, bond energy, vibration constant, dipole |
| `lih_noise_zne.csv` | 6 bond lengths: ideal VQE, noisy chip (raw), noise ×3 and ×5 (gate folding), zero-noise extrapolation (linear, quadratic), shots needed for chemical accuracy |
| `lih_error_budget.csv` | How shot noise on 9 points (1.2–2.0 Å) spreads the fitted bond length and vibration frequency (300 repeats per shot count) |
| `lih_curve_for_dynamics.csv` | Curve used for the dynamics: VQE 0.8–5 Å, 4-qubit exact below 0.8 Å, classical FCI (shifted 0.33 mHa) beyond 5 Å |
| `lih_dynamics_summary.csv` | Bond length, bond energy, vibration frequency, zero-point energy, D0, period for LiH and LiD; isotope effects; chosen 3-qubit window; circuit check |
| `lih_window_scan.csv` | 3-qubit frequency error for 70 different grid windows (why the window choice matters) |
| `lih_vibration_trajectories.csv` | ⟨R⟩(t) for LiH and LiD, 3 qubits vs fine grid, 3 periods |
| `lih_trotter_error.csv` | Max error in ⟨R⟩ vs Trotter steps per period, order 1 and 2 (LiH, 3 qubits, 3 periods) |
| `lih_hardware_preview.csv` | Half a vibration (8 Trotter steps) on the noisy chip vs ideal, with CZ count per circuit |
| `lih_breaking.csv` | Released from 1.15–0.90 Å: mean energy, energy spread, share above D_e, probability of breaking at 50/100/150 fs (LiH and LiD, 10-qubit box) |
| `lih_breaking_vs_time.csv` | Breaking probability vs time for every case |

## Experimental reference values
| Quantity | Value | Source |
|---|---|---|
| Bond length r_e (⁷LiH) | 1.5949 Å | NIST Diatomic Spectral Database (physics.nist.gov/PhysRefData/MolSpec/Diatomic/Html/Tables/LiH.html) |
| ω_e, ω_e x_e | 1405.498, 23.1679 cm⁻¹ | NIST CCCBDB experimental diatomic data (cccbdb.nist.gov/expdiatomics.asp) |
| D₀(LiH), D₀(LiD) | 2.4288, 2.4509 eV | Absorption spectra of LiH and LiD, B¹Π predissociation (abstract on scilit.net); verify the original paper before quoting |
| Dipole moment | 5.88 D | Wharton, Gold & Klemperer, J. Chem. Phys. 33, 1255 (1960), per the JPL spectral catalog; value as quoted in arXiv:2002.05469 |
| D_e (derived) | ≈ 2.515 eV | D₀ + zero-point energy (ω_e/2 − ω_e x_e/4) |
