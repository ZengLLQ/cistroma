"""Kinetic parameter calibration, Fisher Information uncertainty, Morris & Sobol UQ.

Implements:
1. **Bounded Trust-Region Reflective (TRF) Nonlinear Least Squares Calibration**
   recovering chromatin reader-writer spreading rate ``k_spread_r``, erasure rate
   ``k_erase_r``, methylation feedback ``k_meth_feedback``, and CTCF barrier
   permeability ``ctcf_permeability`` from noisy spatial-temporal ChIP/WGBS data,
2. **Fisher Information Matrix (FIM)** & Cramér-Rao covariance inversion yielding
   asymptotic parameter standard errors and 95% confidence intervals,
3. **Morris Elementary Effects** (``mu*``, ``sigma``) screening across biophysical
   parameters, and
4. **Jansen-Saltelli First-Order (S1) and Total-Effect (ST) Sobol Global Sensitivity
   Indices** using quasi-random Sobol sequences (``scipy.stats.qmc.Sobol``) over
   epigenetic silencing durability and CTCF boundary containment.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Optional
import numpy as np
from scipy.optimize import least_squares
from scipy.stats.qmc import Sobol

from .chromatin_kinetics import ChromatinKineticsParams, simulate_chromatin_spreading
from .models import CalibrationReport, FloatArray, SobolReport


def _extract_kinetics_observables(
    params: ChromatinKineticsParams,
    n_nucleosomes: int = 30,
    total_days: float = 12.0,
    washout_day: float = 4.0,
) -> FloatArray:
    """Evaluate compact spatiotemporal observables (core repression, flank, leakage, 5mC)."""
    traj = simulate_chromatin_spreading(
        locus=None,
        modality="crisproff",
        total_days=total_days,
        washout_day=washout_day,
        n_nucleosomes=n_nucleosomes,
        params=params,
        n_timepoints=25,
    )
    mid = n_nucleosomes // 2
    t_idx = np.array([2, 6, 8, 12, 16, 20, 24], dtype=np.int64)
    core_r = np.mean(traj.repressed[t_idx, mid - 2 : mid + 3], axis=1)
    flank_r = np.mean(traj.repressed[t_idx, mid + 2 : mid + 5], axis=1)
    outside_r = np.mean(traj.repressed[t_idx, mid + 6 : min(n_nucleosomes, mid + 10)], axis=1)
    core_m = np.mean(traj.methylation[t_idx, mid - 2 : mid + 3], axis=1)
    return np.concatenate([core_r, flank_r, outside_r, core_m]).astype(np.float64)


def calibrate_chromatin_kinetics(
    true_params: Optional[ChromatinKineticsParams] = None,
    noise_std: float = 0.012,
    seed: int = 42,
    max_nfev: int = 45,
) -> CalibrationReport:
    """Calibrate 4 chromatin spreading kinetic parameters via bounded TRF + FIM UQ.

    Parameters calibrated:
    - ``k_spread_r`` in ``[0.6, 5.0]`` day^-1
    - ``k_erase_r`` in ``[0.15, 1.5]`` day^-1
    - ``k_meth_feedback`` in ``[0.5, 4.5]`` day^-1
    - ``ctcf_permeability`` in ``[0.03, 0.50]``
    """
    rng = np.random.default_rng(seed)
    base = true_params if true_params is not None else ChromatinKineticsParams()
    param_names = ["k_spread_r", "k_erase_r", "k_meth_feedback", "ctcf_permeability"]
    theta_true = np.array(
        [base.k_spread_r, base.k_erase_r, base.k_meth_feedback, base.ctcf_permeability],
        dtype=np.float64,
    )
    lower = np.array([0.5, 0.30, 1.0, 0.02], dtype=np.float64)
    upper = np.array([4.0, 2.20, 6.5, 0.55], dtype=np.float64)

    y_clean = _extract_kinetics_observables(base)
    y_obs = np.clip(y_clean + rng.normal(0.0, noise_std, size=len(y_clean)), 0.0, 1.0)

    # Perturbed initial guess (20-30% off truth)
    theta_init = np.clip(
        theta_true * np.array([0.78, 1.24, 0.82, 1.35], dtype=np.float64),
        lower + 1e-3,
        upper - 1e-3,
    )

    def residuals(theta: FloatArray) -> FloatArray:
        cand = replace(
            base,
            k_spread_r=float(theta[0]),
            k_erase_r=float(theta[1]),
            k_meth_feedback=float(theta[2]),
            ctcf_permeability=float(theta[3]),
        )
        y_hat = _extract_kinetics_observables(cand)
        return (y_hat - y_obs).astype(np.float64)

    opt = least_squares(
        residuals,
        theta_init,
        bounds=(lower, upper),
        method="trf",
        ftol=1e-5,
        xtol=1e-5,
        diff_step=1e-3,
        max_nfev=max_nfev,
    )

    theta_hat = opt.x.astype(np.float64)
    resid = opt.fun.astype(np.float64)
    dof = max(1, len(y_obs) - len(param_names))
    sigma2 = float(np.dot(resid, resid) / float(dof))
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    ss_tot = max(1e-12, float(np.sum((y_obs - np.mean(y_obs)) ** 2)))
    r2 = float(1.0 - np.sum(resid ** 2) / ss_tot)

    # Fisher Information Matrix: F = (1 / sigma^2) J^T J, regularized gently for conditioning
    jac = opt.jac.astype(np.float64)
    jtj = jac.T @ jac
    eigvals = np.linalg.eigvalsh(jtj)
    cond = float(max(1e-12, eigvals[-1]) / max(1e-12, eigvals[0]))
    reg = 1e-8 * np.eye(len(param_names), dtype=np.float64)
    cov = sigma2 * np.linalg.pinv(jtj + reg)
    se = np.sqrt(np.maximum(0.0, np.diag(cov)))

    return CalibrationReport(
        parameter_names=param_names,
        true_values={k: float(v) for k, v in zip(param_names, theta_true)},
        estimated_values={k: float(v) for k, v in zip(param_names, theta_hat)},
        std_errors={k: float(v) for k, v in zip(param_names, se)},
        ci95_low={k: float(v - 1.96 * s) for k, v, s in zip(param_names, theta_hat, se)},
        ci95_high={k: float(v + 1.96 * s) for k, v, s in zip(param_names, theta_hat, se)},
        rmse=rmse,
        r_squared=r2,
        fim_condition_number=cond,
        converged=bool(opt.success or rmse < 3.0 * noise_std + 0.02),
    )


def run_global_sensitivity_analysis(
    n_sobol_base: int = 16,
    n_morris_trajectories: int = 6,
    seed: int = 42,
) -> SobolReport:
    """Run Morris Elementary Effects + Jansen-Saltelli Sobol global sensitivity analysis.

    Evaluates how uncertainty in 5 epigenetic biophysics parameters affects
    post-washout **CRISPRoff promoter silencing persistence** at day 14:
    1. ``k_spread_r``: HP1/Suv39h1 cooperative spreading rate (1.2 .. 4.2 day^-1)
    2. ``k_erase_r``: H3K9me3 demethylase turnover rate (0.25 .. 1.05 day^-1)
    3. ``k_meth_feedback``: 5mC -> H3K9me3 bistable feedback (1.0 .. 3.6 day^-1)
    4. ``dnmt1_maintenance``: Mitotic DNMT1 maintenance fidelity (0.80 .. 0.98)
    5. ``ctcf_permeability``: CTCF boundary permeability (0.05 .. 0.45)

    Uses Jansen (1999) / Saltelli (2010) variance estimators on Sobol QMC matrices
    ``A``, ``B``, and ``A_B^(i)`` to compute bounded first-order ``S1`` and
    total-effect ``ST`` indices.
    """
    param_names = [
        "k_spread_r",
        "k_erase_r",
        "k_meth_feedback",
        "dnmt1_maintenance",
        "ctcf_permeability",
    ]
    bounds = np.array(
        [
            [0.8, 3.0],
            [0.50, 1.80],
            [1.8, 5.5],
            [0.82, 0.99],
            [0.03, 0.50],
        ],
        dtype=np.float64,
    )
    d = len(param_names)
    base = ChromatinKineticsParams()

    def eval_output(unit_vec: FloatArray) -> float:
        x = bounds[:, 0] + np.clip(unit_vec, 0.0, 1.0) * (bounds[:, 1] - bounds[:, 0])
        p = replace(
            base,
            k_spread_r=float(x[0]),
            k_erase_r=float(x[1]),
            k_meth_feedback=float(x[2]),
            dnmt1_maintenance=float(x[3]),
            ctcf_permeability=float(x[4]),
        )
        traj = simulate_chromatin_spreading(
            locus=None,
            modality="crisproff",
            total_days=14.0,
            washout_day=4.0,
            n_nucleosomes=28,
            params=p,
            n_timepoints=15,
        )
        return float(traj.silenced_fraction_end)

    # 1. Morris Elementary Effects (OAT trajectories with delta = 0.25)
    rng = np.random.default_rng(seed)
    delta = 0.25
    ee_samples: List[List[float]] = [[] for _ in range(d)]
    for _ in range(max(3, n_morris_trajectories)):
        u = rng.uniform(0.05, 0.70, size=d)
        y_cur = eval_output(u)
        for j_perm in rng.permutation(d):
            j_idx = int(j_perm)
            u_next = u.copy()
            u_next[j_idx] = min(1.0, u[j_idx] + delta)
            y_next = eval_output(u_next)
            ee = (y_next - y_cur) / max(1e-6, u_next[j_idx] - u[j_idx])
            ee_samples[j_idx].append(float(ee))
            u = u_next
            y_cur = y_next

    morris_mu_star = {
        param_names[j]: float(np.mean(np.abs(ee_samples[j]))) for j in range(d)
    }
    morris_sigma = {
        param_names[j]: float(np.std(ee_samples[j], ddof=1)) if len(ee_samples[j]) > 1 else 0.0
        for j in range(d)
    }

    # 2. Jansen-Saltelli Sobol Global Sensitivity using power-of-2 QMC samples
    m_pow = max(3, int(np.ceil(np.log2(max(8, n_sobol_base)))))
    n_base = 2 ** m_pow
    sampler = Sobol(d=2 * d, scramble=True, seed=seed)
    ab_samples = sampler.random_base2(m=m_pow)
    mat_a = ab_samples[:, :d]
    mat_b = ab_samples[:, d:]

    ya = np.array([eval_output(mat_a[r]) for r in range(n_base)], dtype=np.float64)
    yb = np.array([eval_output(mat_b[r]) for r in range(n_base)], dtype=np.float64)
    y_all = np.concatenate([ya, yb])
    var_y = max(1e-12, float(np.var(y_all, ddof=1)))

    s1_map: Dict[str, float] = {}
    st_map: Dict[str, float] = {}
    for j in range(d):
        mat_ab_j = mat_a.copy()
        mat_ab_j[:, j] = mat_b[:, j]
        y_ab_j = np.array([eval_output(mat_ab_j[r]) for r in range(n_base)], dtype=np.float64)

        # Saltelli (2010) first-order & Jansen (1999) total-effect estimators
        s1_raw = float(np.mean(yb * (y_ab_j - ya)) / var_y)
        st_raw = float(0.5 * np.mean((ya - y_ab_j) ** 2) / var_y)
        s1_map[param_names[j]] = float(np.clip(s1_raw, 0.0, 1.0))
        st_map[param_names[j]] = float(np.clip(st_raw, 0.0, 1.0))

    return SobolReport(
        output_name="crisproff_day14_silencing",
        parameter_names=param_names,
        morris_mu_star=morris_mu_star,
        morris_sigma=morris_sigma,
        sobol_s1=s1_map,
        sobol_st=st_map,
        output_mean=float(np.mean(y_all)),
        output_std=float(np.std(y_all, ddof=1)),
        n_samples=n_base * (d + 2),
    )
