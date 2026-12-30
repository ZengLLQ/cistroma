"""Simplex methylation cell-type deconvolution and Elastic-Net epigenetic clock.

Implements two foundational clinical epigenomics inference engines in pure NumPy/SciPy:
1. **Constrained Simplex Cell-Type Deconvolution (Houseman / EpiDISH)**:
   Solves the constrained quadratic program
       ``min_{w >= 0, sum(w) = 1} || R w - y ||_2^2``
   via SLSQP / active-set projection onto the probability simplex to infer bulk
   tissue cell-type compositions from marker CpG methylation profiles.
2. **Coordinate-Descent Elastic-Net Epigenetic Aging / Mitotic Clock**:
   Fits a Horvath-style penalized linear epigenetic clock
       ``min_{b0, b} (1 / 2N) || y - b0 - X b ||_2^2 + lambda * (alpha ||b||_1 + (1-alpha)/2 ||b||_2^2)``
   using cyclical soft-thresholding coordinate descent, computes k-fold cross-
   validated MAE and R^2, and reports sample-level epigenetic age acceleration
   residuals (``EAA = predicted_age - chronological_age``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np
from scipy.optimize import minimize

from .models import FloatArray


@dataclass
class DeconvolutionResult:
    """Estimated bulk-sample cell-type proportions from methylation markers."""

    cell_types: List[str]
    estimated_proportions: Dict[str, float]
    residual_rmse: float
    sum_proportions: float


@dataclass
class EpigeneticClockModel:
    """Fitted Elastic-Net epigenetic age / mitotic clock model."""

    intercept: float
    coefficients: FloatArray
    feature_means: FloatArray
    feature_stds: FloatArray
    alpha_l1_ratio: float
    lambda_penalty: float
    train_mae: float
    train_r2: float
    cv_mae: float
    cv_r2: float
    n_nonzero_cpgs: int


def project_to_simplex(weights: FloatArray) -> FloatArray:
    """Exact Euclidean projection onto the unit probability simplex ``{w >= 0, sum w = 1}``."""
    v = np.asarray(weights, dtype=np.float64)
    n = len(v)
    if n == 0:
        return v
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1, dtype=np.float64)
    cond = u - cssv / ind > 0.0
    rho = int(np.flatnonzero(cond)[-1])
    theta = float(cssv[rho] / float(rho + 1))
    return np.maximum(v - theta, 0.0).astype(np.float64)


def deconvolve_cell_types_simplex(
    reference_matrix: FloatArray,
    bulk_profile: FloatArray,
    cell_type_names: Sequence[str],
) -> DeconvolutionResult:
    """Infer exact simplex cell-type proportions via constrained quadratic programming.

    Args:
        reference_matrix: Marker CpG reference matrix ``R`` of shape ``(M_cpgs, K_types)``
            with entries in [0, 1].
        bulk_profile: Observed bulk methylation beta vector ``y`` of shape ``(M_cpgs,)``.
        cell_type_names: Names of the ``K_types`` reference cell populations.

    Returns:
        ``DeconvolutionResult`` guaranteeing ``w_k >= 0`` and ``sum(w_k) == 1.0``.
    """
    r_mat = np.asarray(reference_matrix, dtype=np.float64)
    y = np.asarray(bulk_profile, dtype=np.float64)
    n_markers, k_types = r_mat.shape
    if len(y) != n_markers or len(cell_type_names) != k_types:
        raise ValueError("Reference matrix dimensions do not match bulk_profile or cell_type_names")

    w0 = np.full(k_types, 1.0 / float(k_types), dtype=np.float64)

    def objective(w: FloatArray) -> float:
        resid = r_mat @ w - y
        return 0.5 * float(np.dot(resid, resid))

    def gradient(w: FloatArray) -> FloatArray:
        return np.asarray(r_mat.T @ (r_mat @ w - y), dtype=np.float64)

    res = minimize(
        objective,
        w0,
        jac=gradient,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k_types,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-12, "maxiter": 300},
    )
    w_hat = project_to_simplex(res.x if res.success else w0)
    resid = r_mat @ w_hat - y
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    prop_map = {name: float(val) for name, val in zip(cell_type_names, w_hat)}
    return DeconvolutionResult(
        cell_types=list(cell_type_names),
        estimated_proportions=prop_map,
        residual_rmse=rmse,
        sum_proportions=float(np.sum(w_hat)),
    )


def simulate_methylation_deconvolution_benchmark(
    n_markers: int = 80,
    cell_types: Sequence[str] = ("CD4_T", "CD8_T", "B_Cell", "Monocyte", "NK_Cell"),
    true_weights: Sequence[float] = (0.34, 0.21, 0.14, 0.22, 0.09),
    noise_std: float = 0.015,
    seed: int = 42,
) -> Tuple[FloatArray, FloatArray, Dict[str, float]]:
    """Generate a synthetic cell-type reference atlas and noisy bulk mixture."""
    rng = np.random.default_rng(seed)
    k = len(cell_types)
    w_true = np.asarray(true_weights, dtype=np.float64)
    w_true = w_true / float(np.sum(w_true))

    # Build marker reference with cell-type-specific hypomethylated/hypermethylated blocks
    ref = rng.uniform(0.30, 0.70, size=(n_markers, k))
    block = max(1, n_markers // k)
    for j in range(k):
        lo = j * block
        hi = min(n_markers, (j + 1) * block)
        ref[lo:hi, :] = rng.uniform(0.75, 0.94, size=(hi - lo, k))
        ref[lo:hi, j] = rng.uniform(0.04, 0.18, size=(hi - lo,))

    bulk = np.clip(ref @ w_true + rng.normal(0.0, noise_std, size=n_markers), 0.0, 1.0)
    truth = {name: float(val) for name, val in zip(cell_types, w_true)}
    return ref.astype(np.float64), bulk.astype(np.float64), truth


def _soft_threshold(z: float, gamma: float) -> float:
    """Proximal L1 soft-thresholding operator S(z, gamma)."""
    if z > gamma:
        return z - gamma
    if z < -gamma:
        return z + gamma
    return 0.0


def _fit_elastic_net_cd(
    x_std: FloatArray,
    y_centered: FloatArray,
    lam: float,
    alpha: float,
    max_iter: int = 400,
    tol: float = 1e-6,
) -> FloatArray:
    """Fit standardized Elastic-Net regression via cyclical coordinate descent."""
    n_samples, n_features = x_std.shape
    beta = np.zeros(n_features, dtype=np.float64)
    resid = y_centered.copy()
    l1_pen = lam * alpha
    l2_pen = lam * (1.0 - alpha)
    col_norms = np.sum(x_std ** 2, axis=0) / float(n_samples)

    for _ in range(max_iter):
        max_change = 0.0
        for j in range(n_features):
            old_b = float(beta[j])
            xj = x_std[:, j]
            if old_b != 0.0:
                resid += old_b * xj
            rho = float(np.dot(xj, resid)) / float(n_samples)
            denom = float(col_norms[j]) + l2_pen
            new_b = _soft_threshold(rho, l1_pen) / max(1e-12, denom)
            if new_b != 0.0:
                resid -= new_b * xj
            beta[j] = new_b
            diff = abs(new_b - old_b)
            if diff > max_change:
                max_change = diff
        if max_change < tol:
            break
    return beta


def fit_epigenetic_clock(
    beta_matrix: FloatArray,
    ages: FloatArray,
    alpha_l1_ratio: float = 0.5,
    lambda_penalty: float = 0.35,
    n_folds: int = 5,
    seed: int = 42,
) -> EpigeneticClockModel:
    """Train a Horvath-style Elastic-Net epigenetic age / mitotic clock with k-fold CV."""
    x = np.asarray(beta_matrix, dtype=np.float64)
    y = np.asarray(ages, dtype=np.float64)
    n_samples, n_features = x.shape
    if len(y) != n_samples or n_samples < 10:
        raise ValueError("Epigenetic clock requires at least 10 samples matching beta_matrix rows")

    means = np.mean(x, axis=0)
    stds = np.std(x, axis=0)
    stds_safe = np.where(stds > 1e-8, stds, 1.0)
    x_std = (x - means[None, :]) / stds_safe[None, :]
    y_mean = float(np.mean(y))
    y_c = y - y_mean

    coef = _fit_elastic_net_cd(x_std, y_c, lam=lambda_penalty, alpha=alpha_l1_ratio)
    y_pred_train = y_mean + x_std @ coef
    train_mae = float(np.mean(np.abs(y - y_pred_train)))
    ss_tot = max(1e-12, float(np.sum((y - y_mean) ** 2)))
    train_r2 = float(1.0 - np.sum((y - y_pred_train) ** 2) / ss_tot)

    # k-fold cross-validation
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_samples)
    k = max(2, min(n_folds, n_samples // 2))
    cv_preds = np.zeros(n_samples, dtype=np.float64)
    folds = np.array_split(perm, k)
    for fold_idx in range(k):
        val_idx = folds[fold_idx]
        tr_idx = np.concatenate([folds[j] for j in range(k) if j != fold_idx])
        x_tr, y_tr = x[tr_idx], y[tr_idx]
        x_va = x[val_idx]
        m_tr = np.mean(x_tr, axis=0)
        s_tr = np.std(x_tr, axis=0)
        s_tr_safe = np.where(s_tr > 1e-8, s_tr, 1.0)
        ym_tr = float(np.mean(y_tr))
        b_fold = _fit_elastic_net_cd(
            (x_tr - m_tr[None, :]) / s_tr_safe[None, :],
            y_tr - ym_tr,
            lam=lambda_penalty,
            alpha=alpha_l1_ratio,
        )
        cv_preds[val_idx] = ym_tr + ((x_va - m_tr[None, :]) / s_tr_safe[None, :]) @ b_fold

    cv_mae = float(np.mean(np.abs(y - cv_preds)))
    cv_r2 = float(1.0 - np.sum((y - cv_preds) ** 2) / ss_tot)
    n_nonzero = int(np.sum(np.abs(coef) > 1e-5))

    return EpigeneticClockModel(
        intercept=y_mean,
        coefficients=coef,
        feature_means=means,
        feature_stds=stds_safe,
        alpha_l1_ratio=alpha_l1_ratio,
        lambda_penalty=lambda_penalty,
        train_mae=train_mae,
        train_r2=train_r2,
        cv_mae=cv_mae,
        cv_r2=cv_r2,
        n_nonzero_cpgs=n_nonzero,
    )


def predict_epigenetic_age(model: EpigeneticClockModel, beta_matrix: FloatArray) -> FloatArray:
    """Predict biological epigenetic age from CpG methylation beta matrix."""
    x = np.asarray(beta_matrix, dtype=np.float64)
    x_std = (x - model.feature_means[None, :]) / model.feature_stds[None, :]
    return np.asarray(model.intercept + x_std @ model.coefficients, dtype=np.float64)


def simulate_epigenetic_clock_cohort(
    n_samples: int = 80,
    n_cpgs: int = 60,
    n_clock_cpgs: int = 12,
    seed: int = 42,
) -> Tuple[FloatArray, FloatArray, FloatArray]:
    """Generate a synthetic methylation aging cohort with sparse clock CpG drivers."""
    rng = np.random.default_rng(seed)
    ages = rng.uniform(20.0, 82.0, size=n_samples)
    age_norm = (ages - 50.0) / 30.0
    x = rng.uniform(0.25, 0.75, size=(n_samples, n_cpgs))

    true_slopes = np.zeros(n_cpgs, dtype=np.float64)
    for j in range(min(n_clock_cpgs, n_cpgs)):
        sign = 1.0 if (j % 2 == 0) else -1.0
        slope = sign * rng.uniform(0.18, 0.30)
        true_slopes[j] = slope
        x[:, j] = np.clip(0.50 + slope * age_norm + rng.normal(0.0, 0.045, size=n_samples), 0.02, 0.98)

    return x.astype(np.float64), ages.astype(np.float64), true_slopes
