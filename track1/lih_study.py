"""LiH data generation for the battery-motivated study. Writes CSV files to track1/data/.

    python lih_study.py pes        # A+B: energy curve + dipole (~8 min)
    python lih_study.py basis      # D: basis-set context, classical FCI (~5 min)
    python lih_study.py noise      # C: shot noise, noisy device, local ZNE (~10 min)
    python lih_study.py dynamics   # E: LiH / LiD vibration and bond breaking (~2 min, needs pes)

Units in the CSVs: R in Å, energies in hartree, dipole in debye (unless the column says otherwise).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from chem import (build_problem, reduce_problem, sigma_active_space, make_mapper, make_ansatz,
                  exact_energy, CHEM_ACC)

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
DATA.mkdir(exist_ok=True)
sys.path.insert(0, str(HERE.parent))  # repo root, for src.reference

HA_TO_EV = 27.211386245988
HA_TO_CM1 = 219474.6313632
BOHR = 0.529177210903
AU_TIME_FS = 0.02418884326585747
AU_PER_U = 1822.888486
DEBYE_PER_AU = 2.541746

M_LI7, M_H, M_D = 7.016003, 1.007825, 2.014102   # u
MU_LIH = M_LI7 * M_H / (M_LI7 + M_H) * AU_PER_U    # ~1606.4 m_e
MU_LID = M_LI7 * M_D / (M_LI7 + M_D) * AU_PER_U    # ~2852.6 m_e

R_GRID = np.round(np.r_[np.arange(0.8, 2.0, 0.1), np.arange(2.0, 3.0, 0.2), np.arange(3.0, 5.01, 0.5)], 2)


# ------------------------------------------------------------------ helpers
def fci_with_dipole(R, basis="sto3g", method="fci"):
    """Exact (FCI) energy, RHF energy and |dipole| (debye). method='ccsd(t)' for large bases:
    for 4 electrons CCSD(T) is within a fraction of a mHa of FCI and much faster."""
    from pyscf import gto, scf, fci, cc
    mol = gto.M(atom=f"Li 0 0 0; H 0 0 {R}", basis=basis, unit="Angstrom", verbose=0)
    mf = scf.RHF(mol).run()
    if method != "fci":
        mycc = cc.CCSD(mf).run()
        e = mycc.e_tot + mycc.ccsd_t()
        dm = mf.mo_coeff @ mycc.make_rdm1() @ mf.mo_coeff.T          # CCSD density for the dipole
        mu = mf.dip_moment(mol, dm, unit="Debye", verbose=0)
        return e, mf.e_tot, abs(mu[2])
    cis = fci.FCI(mf)
    e, c = cis.kernel()
    dm = mf.mo_coeff @ cis.make_rdm1(c, mol.nao, mol.nelec) @ mf.mo_coeff.T
    mu = mf.dip_moment(mol, dm, unit="Debye", verbose=0)
    return e, mf.e_tot, abs(mu[2])


def vqe_with_dipole(problem, mapper, x0s):
    from qiskit_algorithms import VQE
    from qiskit_algorithms.optimizers import SLSQP
    from qiskit.primitives import StatevectorEstimator
    from qiskit_nature.second_q.algorithms import GroundStateEigensolver
    best = None
    for x0 in x0s:
        a = make_ansatz(problem, mapper, "hea3")
        v = VQE(StatevectorEstimator(), a, SLSQP(maxiter=300)); v.initial_point = x0
        r = GroundStateEigensolver(mapper, v).solve(problem)
        if best is None or r.total_energies[0] < best.total_energies[0]:
            best = r
    return best


def morse(R, De, a, Re, Einf):
    return De * (1 - np.exp(-a * (R - Re))) ** 2 - De + Einf


def fit_constants(R_ang, E, mu=MU_LIH):
    """Morse fit -> Re (Å), De (eV), harmonic we (cm^-1)."""
    from scipy.optimize import curve_fit
    R = np.asarray(R_ang) / BOHR
    p0 = [0.09, 0.6, R[np.argmin(E)], E.min() + 0.09]
    (De, a, Re, Einf), _ = curve_fit(morse, R, E, p0=p0, maxfev=20000)
    we = a * np.sqrt(2 * De / mu)
    return dict(Re_A=Re * BOHR, De_eV=De * HA_TO_EV, we_cm1=we * HA_TO_CM1), (De, a, Re, Einf)


# ------------------------------------------------------------------ A + B
def run_pes():
    rows, xprev = [], None
    for R in R_GRID:
        t = time.time()
        e_fci, e_hf, mu_fci = fci_with_dipole(R)
        p = build_problem("LiH", R)
        pr = reduce_problem(p, active=sigma_active_space(p)); m = make_mapper(pr, "jw_tapered")
        e_act = exact_energy(pr, m)
        p5 = reduce_problem(p, active=(2, 4, [1, 2, 3, 5]))
        e_act5 = exact_energy(p5, make_mapper(p5, "jw_tapered"))
        x0s = ([xprev] if xprev is not None else []) + [np.random.default_rng(s).uniform(-.1, .1, 16) for s in range(2)]
        r = vqe_with_dipole(pr, m, x0s)
        xprev = r.raw_result.optimal_point
        rows.append(dict(R_A=R, E_HF=e_hf, E_FCI=e_fci, E_active4q_exact=e_act, E_active5q_exact=e_act5,
                         E_VQE_4q=r.total_energies[0], dipole_FCI_D=mu_fci,
                         dipole_VQE_D=float(np.abs(r.total_dipole_moment_in_debye[0])),
                         vqe_params=" ".join(f"{v:.6f}" for v in xprev)))
        print(f"R={R:.2f}  VQE-FCI={1000*(rows[-1]['E_VQE_4q']-e_fci):6.3f} mHa  dipole FCI {mu_fci:.2f} VQE {rows[-1]['dipole_VQE_D']:.2f} D  ({time.time()-t:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df["q_eff_FCI"] = df.dipole_FCI_D / DEBYE_PER_AU / (df.R_A / BOHR)   # effective charge, 1 = fully ionic Li+H-
    df["q_eff_VQE"] = df.dipole_VQE_D / DEBYE_PER_AU / (df.R_A / BOHR)
    df.to_csv(DATA / "lih_pes.csv", index=False)
    return df


# ------------------------------------------------------------------ D
def run_basis():
    rows = []
    near = np.round(np.arange(1.40, 1.81, 0.05), 3)
    for basis, method in [("sto3g", "fci"), ("6-31g", "fci"), ("cc-pvdz", "fci"), ("cc-pvtz", "ccsd(t)")]:
        t = time.time()
        E = np.array([fci_with_dipole(R, basis, method)[0] for R in near])
        c = np.polyfit(near / BOHR, E, 4)
        roots = np.roots(np.polyder(c)); roots = roots[np.isreal(roots)].real
        Re = roots[np.argmin(np.abs(roots - near.mean() / BOHR))]
        Emin = np.polyval(c, Re); k = np.polyval(np.polyder(c, 2), Re)
        e_far, _, _ = fci_with_dipole(10.0, basis, method)
        _, _, mu_eq = fci_with_dipole(Re * BOHR, basis, method)
        rows.append(dict(basis=basis, method=method, Re_A=Re * BOHR, De_eV=(e_far - Emin) * HA_TO_EV,
                         we_cm1=np.sqrt(k / MU_LIH) * HA_TO_CM1, dipole_D=mu_eq))
        print(rows[-1], f"({time.time()-t:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "lih_basis.csv", index=False)
    return df


# ------------------------------------------------------------------ C
def _rebuild(R, params):
    """Problem, mapper, qubit Hamiltonian, constant and bound HEA-3 circuit at R (from saved VQE params)."""
    p = build_problem("LiH", R)
    pr = reduce_problem(p, active=sigma_active_space(p)); m = make_mapper(pr, "jw_tapered")
    a = make_ansatz(pr, m, "hea3")
    qop = m.map(pr.hamiltonian.second_q_op())
    const = float(sum(pr.hamiltonian.constants.values()))
    return qop, const, a.assign_parameters(params)


def _sigma_sum(qop, circ):
    """sum_g sigma_g over qubit-wise-commuting groups: shot-noise std = this / sqrt(total shots)."""
    from qiskit.quantum_info import Statevector
    psi = Statevector(circ); s = 0.0
    for g in qop.group_commuting(qubit_wise=True):
        g = g.simplify(); m1 = psi.expectation_value(g).real; m2 = psi.expectation_value((g @ g).simplify()).real
        s += np.sqrt(max(m2 - m1 * m1, 0))
    return s


def _fold(isa, factor):
    """Zero-noise extrapolation by gate folding: every CZ becomes CZ^factor (CZ is its own inverse)."""
    out = isa.copy_empty_like()
    for inst in isa.data:
        out.append(inst)
        if inst.operation.num_qubits == 2 and inst.operation.name in ("cz", "ecr", "cx"):
            for _ in range(factor - 1):
                out.barrier(inst.qubits); out.append(inst)
    out._layout = isa._layout
    return out


def run_noise(R_subset=(1.2, 1.4, 1.6, 1.8, 2.2, 3.0), n_rep=300, seed=1):
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    from qiskit_aer.primitives import EstimatorV2 as AerEstimator
    from qiskit_ibm_runtime.fake_provider import FakeFez
    pes = pd.read_csv(DATA / "lih_pes.csv")
    backend = FakeFez()
    est = AerEstimator(options={"backend_options": {"noise_model": AerSimulator.from_backend(backend).options.noise_model},
                                "run_options": {"approximation": True}})
    # (1) shot-noise scale at every R
    S = []
    for _, r in pes.iterrows():
        qop, const, circ = _rebuild(r.R_A, np.array(r.vqe_params.split(), float))
        S.append(_sigma_sum(qop, circ))
    pes["sigma_sum"] = S
    # (2) device noise + local ZNE on a subset
    rows = []
    for R in R_subset:
        r = pes.loc[np.isclose(pes.R_A, R)].iloc[0]
        qop, const, circ = _rebuild(R, np.array(r.vqe_params.split(), float))
        isa = transpile(circ, backend, optimization_level=3, seed_transpiler=1)
        obs = qop.apply_layout(isa.layout)
        evs = [float(est.run([(_fold(isa, f), obs)]).result()[0].data.evs) + const for f in (1, 3, 5)]
        lin = np.polyfit([1, 3, 5], evs, 1)[1]; quad = np.polyfit([1, 3, 5], evs, 2)[-1]
        cz = sum(v for k, v in isa.count_ops().items() if k == "cz")
        rows.append(dict(R_A=R, CZ=cz, E_FCI=r.E_FCI, E_VQE_ideal=r.E_VQE_4q, E_noisy_raw=evs[0], E_noisy_x3=evs[1],
                         E_noisy_x5=evs[2], E_ZNE_linear=lin, E_ZNE_quadratic=quad,
                         shot_std_1e4_mHa=1000 * r.sigma_sum / 100, shot_std_1e5_mHa=1000 * r.sigma_sum / np.sqrt(1e5),
                         shots_for_chem_acc=int(np.ceil((r.sigma_sum / CHEM_ACC) ** 2))))
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    pd.DataFrame(rows).to_csv(DATA / "lih_noise_zne.csv", index=False)
    # (3) error budget: shot noise on the whole curve -> spread of the fitted constants
    rng = np.random.default_rng(seed)
    win = pes[(pes.R_A >= 1.2 - 1e-9) & (pes.R_A <= 2.0 + 1e-9)]   # 9 points around the minimum
    exact_c, _ = local_constants(win.R_A.values, win.E_VQE_4q.values)
    out = []
    for shots in (1e3, 1e4, 1e5, 1e6):
        res = []
        for _ in range(n_rep):
            noisy = win.E_VQE_4q.values + rng.normal(0, win.sigma_sum.values / np.sqrt(shots))
            try:
                res.append(local_constants(win.R_A.values, noisy)[0])
            except Exception:
                pass
        res = pd.DataFrame(res)
        out.append(dict(shots_per_point=int(shots), energy_std_mHa=1000 * win.sigma_sum.mean() / np.sqrt(shots),
                        Re_A_mean=res.Re_A.mean(), Re_A_std=res.Re_A.std(),
                        we_cm1_mean=res.we_cm1.mean(), we_cm1_std=res.we_cm1.std(), n_fits=len(res),
                        Re_A_noisefree=exact_c["Re_A"], we_cm1_noisefree=exact_c["we_cm1"]))
        print(out[-1], flush=True)
    pd.DataFrame(out).to_csv(DATA / "lih_error_budget.csv", index=False)
    pes.drop(columns=["vqe_params"]).to_csv(DATA / "lih_pes_with_sigma.csv", index=False)


def local_constants(R_ang, E, mu=MU_LIH, deg=4):
    """Re and harmonic frequency from a polynomial fit near the minimum (what the vibration depends on)."""
    R = np.asarray(R_ang) / BOHR
    c = np.polyfit(R, E, deg)
    roots = np.roots(np.polyder(c)); roots = roots[np.isreal(roots)].real
    roots = roots[(roots > R.min()) & (roots < R.max())]
    Re = roots[np.argmin(np.polyval(c, roots))]
    k = np.polyval(np.polyder(c, 2), Re)
    return dict(Re_A=Re * BOHR, we_cm1=np.sqrt(k / mu) * HA_TO_CM1), c


# ------------------------------------------------------------------ E
def _extended_curve():
    """Energy curve for the dynamics.
      0.8-5.0 Å : the 4-qubit VQE curve (lih_pes.csv)
      < 0.8 Å   : 4-qubit active-space exact energies (= what ideal VQE gives, to ~0.02 mHa)
      > 5.0 Å   : classical FCI/STO-3G, shifted to join the VQE curve at 5 Å (offset 0.33 mHa).
                  Beyond ~5 Å the RHF orbitals become unstable, so the active-space choice (and HF)
                  can't be trusted there; FCI in the full space doesn't depend on the orbitals."""
    from scipy.interpolate import CubicSpline
    pes = pd.read_csv(DATA / "lih_pes.csv")
    R, E = list(pes.R_A.values), list(pes.E_VQE_4q.values)
    for Rs in [0.5, 0.55, 0.6, 0.65, 0.7, 0.75]:
        p = build_problem("LiH", Rs); act = sigma_active_space(p)
        assert act[1] == 3, (Rs, act)
        pr = reduce_problem(p, active=act)
        R.append(Rs); E.append(exact_energy(pr, make_mapper(pr, "jw")))
    last = pes.iloc[-1]; shift = last.E_VQE_4q - last.E_FCI
    for Rl in [5.5, 6, 7, 8, 10, 12, 15, 20]:
        R.append(Rl); E.append(fci_with_dipole(Rl)[0] + shift)
    R, E = np.array(R), np.array(E); o = np.argsort(R)
    spl = CubicSpline(R[o] / BOHR, E[o])
    Rmax = R.max() / BOHR
    pd.DataFrame(dict(R_A=R[o], E=E[o])).to_csv(DATA / "lih_curve_for_dynamics.csv", index=False)
    return (lambda x: spl(np.minimum(x, Rmax))), float(E[o][-1])


def run_dynamics():
    from src.reference import (nuclear_hamiltonian, gaussian_packet, exact_evolve, trotter_evolve, expect_R,
                               vib_frequency, vibrational_levels, break_probability)
    from src.dynamics import split_operator_circuit, R_observable
    from qiskit.quantum_info import Statevector
    from scipy.optimize import minimize_scalar
    V, E_inf = _extended_curve()
    rmin = minimize_scalar(V, bounds=(2.5, 3.6), method="bounded"); Re, Vmin = rmin.x, float(rmin.fun)
    De = E_inf - Vmin
    Vs = lambda x: V(x) - Vmin
    summary = dict(Re_A=Re * BOHR, De_eV=De * HA_TO_EV)

    # (1) fine-grid vibrational levels, LiH vs LiD
    for name, mu in (("LiH", MU_LIH), ("LiD", MU_LID)):
        lev = vibrational_levels(Vs, 4, window=(1.4, 12.0), N=1024, mu=mu)
        summary[f"{name}_nu01_cm1"] = (lev[1] - lev[0]) * HA_TO_CM1
        summary[f"{name}_ZPE_eV"] = lev[0] * HA_TO_EV
        summary[f"{name}_D0_eV"] = (De - lev[0]) * HA_TO_EV
        summary[f"{name}_period_fs"] = 2 * np.pi / (lev[1] - lev[0]) * AU_TIME_FS
    summary["D0_isotope_shift_eV"] = summary["LiD_D0_eV"] - summary["LiH_D0_eV"]
    summary["nu_ratio_LiD_over_LiH"] = summary["LiD_nu01_cm1"] / summary["LiH_nu01_cm1"]
    print(summary, flush=True)

    # (2) choose the 3-qubit window: scan, compare 3-qubit frequency with the fine-grid one
    d = 0.35
    xf = np.linspace(1.4, 1.4 + 1024 * 0.01, 1024, endpoint=False)
    Hf = nuclear_hamiltonian(Vs(xf), 1024 * 0.01, MU_LIH)
    sig = np.sqrt(1 / (2 * MU_LIH * (summary["LiH_nu01_cm1"] / HA_TO_CM1)))
    T = summary["LiH_period_fs"] / AU_TIME_FS
    t = np.linspace(0, 12 * T, 2400)
    nu_ref = vib_frequency(expect_R(exact_evolve(Hf, gaussian_packet(xf, Re + d, sig), t), xf), t[1] - t[0]) * HA_TO_CM1
    wins = []
    for a in np.arange(Re - 0.9, Re - 0.2, 0.05):
        for width in (2.0, 2.25, 2.5, 2.75, 3.0):
            x = a + width / 8 * np.arange(8)
            H = nuclear_hamiltonian(Vs(x), width, MU_LIH)
            nu = vib_frequency(expect_R(exact_evolve(H, gaussian_packet(x, Re + d, sig), t), x), t[1] - t[0]) * HA_TO_CM1
            wins.append(dict(a_bohr=a, width_bohr=width, a_A=a * BOHR, b_A=(a + width) * BOHR, nu_3q_cm1=nu,
                             error_cm1=nu - nu_ref))
    wins = pd.DataFrame(wins); wins.to_csv(DATA / "lih_window_scan.csv", index=False)
    best = wins.loc[wins.error_cm1.abs().idxmin()]
    a, width = best.a_bohr, best.width_bohr
    print("best window", best.to_dict(), "nu_ref", nu_ref, flush=True)
    summary.update(window_a_A=a * BOHR, window_b_A=(a + width) * BOHR, nu_fine_stretched_cm1=nu_ref,
                   nu_3q_stretched_cm1=best.nu_3q_cm1)

    # (3) 3-qubit dynamics LiH / LiD: <R>(t), frequency
    x3 = a + width / 8 * np.arange(8); V3 = Vs(x3)
    traj = {"t_fs": np.linspace(0, 3 * T, 300) * AU_TIME_FS}
    for name, mu in (("LiH", MU_LIH), ("LiD", MU_LID)):
        s = np.sqrt(1 / (2 * mu * (summary[f"{name}_nu01_cm1"] / HA_TO_CM1)))
        H3 = nuclear_hamiltonian(V3, width, mu)
        tt = traj["t_fs"] / AU_TIME_FS
        traj[f"R_{name}_3q_A"] = expect_R(exact_evolve(H3, gaussian_packet(x3, Re + d, s), tt), x3) * BOHR
        Hfm = nuclear_hamiltonian(Vs(xf), 1024 * 0.01, mu)
        traj[f"R_{name}_fine_A"] = expect_R(exact_evolve(Hfm, gaussian_packet(xf, Re + d, s), tt), xf) * BOHR
        t12 = np.linspace(0, 12 * T * np.sqrt(mu / MU_LIH), 2400)
        summary[f"{name}_nu_3q_cm1"] = vib_frequency(expect_R(exact_evolve(H3, gaussian_packet(x3, Re + d, s), t12), x3), t12[1] - t12[0]) * HA_TO_CM1
        summary[f"{name}_nu_fine_cm1"] = vib_frequency(expect_R(exact_evolve(Hfm, gaussian_packet(xf, Re + d, s), t12), xf), t12[1] - t12[0]) * HA_TO_CM1
    pd.DataFrame(traj).to_csv(DATA / "lih_vibration_trajectories.csv", index=False)

    # (4) Trotter error (LiH, 3 periods)
    psi0 = gaussian_packet(x3, Re + d, sig); H3 = nuclear_hamiltonian(V3, width, MU_LIH)
    trot = []
    for order in (1, 2):
        for spp in (4, 8, 16, 32, 64):
            dt = T / spp
            tr = expect_R(trotter_evolve(V3, width, psi0, dt, 3 * spp, order, mu=MU_LIH, return_all=True), x3)
            ex = expect_R(exact_evolve(H3, psi0, dt * np.arange(3 * spp + 1)), x3)
            trot.append(dict(order=order, steps_per_period=spp, max_err_A=np.abs(tr - ex).max() * BOHR))
    pd.DataFrame(trot).to_csv(DATA / "lih_trotter_error.csv", index=False)

    # (5) Qiskit circuit check + noisy half period on FakeFez
    from src.hardware import get_backend, run_estimator, count_2q
    dt = T / 16
    circs = [split_operator_circuit(V3, width, dt, s, psi0, order=2, mu=MU_LIH) for s in range(9)]
    fid = abs(np.vdot(Statevector(circs[8]).data, trotter_evolve(V3, width, psi0, dt, 8, 2, mu=MU_LIH))) ** 2
    be = get_backend("fake")
    obs = R_observable(a, a + width, 3)
    ideal = np.array([Statevector(c).expectation_value(obs).real for c in circs])
    noisy, _, _ = run_estimator(circs, obs, be, mitigation="none", shots=20000)
    cz = [count_2q(c, be) for c in circs]
    pd.DataFrame(dict(step=range(9), t_fs=dt * np.arange(9) * AU_TIME_FS, CZ=cz, R_ideal_A=ideal * BOHR,
                      R_noisy_A=noisy * BOHR)).to_csv(DATA / "lih_hardware_preview.csv", index=False)
    summary.update(circuit_fidelity_vs_numpy=fid, window_centre_A=(a + width * 7 / 16) * BOHR)

    # (6) bond breaking: big 10-qubit box, release from compressed distances
    N = 1024; dx = 0.06; ab = 1.0
    xs = ab + dx * np.arange(N); Ls = N * dx
    brk = []
    for name, mu in (("LiH", MU_LIH), ("LiD", MU_LID)):
        Hs = nuclear_hamiltonian(Vs(xs), Ls, mu); w, U = np.linalg.eigh(Hs)
        s = np.sqrt(1 / (2 * mu * (summary[f"{name}_nu01_cm1"] / HA_TO_CM1)))
        tt = np.linspace(0, 40 / AU_TIME_FS, 81)
        for R0 in (1.15, 1.10, 1.05, 1.00, 0.95, 0.90):
            psi = gaussian_packet(xs, R0 / BOHR, s); c2 = np.abs(U.conj().T @ psi) ** 2
            P = break_probability(exact_evolve(Hs, psi, tt), xs, radius=6.3 / BOHR)
            brk.append(dict(molecule=name, release_from_A=R0, mean_energy_eV=(c2 @ w) * HA_TO_EV,
                            energy_spread_eV=np.sqrt(c2 @ w**2 - (c2 @ w) ** 2) * HA_TO_EV,
                            weight_above_De=c2[w > De].sum(), P_break_40fs=P[-1], P_break_20fs=P[40]))
            print(brk[-1], flush=True)
    pd.DataFrame(brk).to_csv(DATA / "lih_breaking.csv", index=False)
    pd.DataFrame([summary]).T.rename(columns={0: "value"}).to_csv(DATA / "lih_dynamics_summary.csv")
    print(summary)


if __name__ == "__main__":
    what = sys.argv[1]
    {"pes": run_pes, "basis": run_basis, "noise": run_noise, "dynamics": run_dynamics}[what]()
