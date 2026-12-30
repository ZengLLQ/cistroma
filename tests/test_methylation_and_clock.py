"""Tests for WGBS Beta-Binomial DML/DMR calling, simplex deconvolution, and epigenetic clock."""

from __future__ import annotations

import numpy as np

from cistroma.epigenetic_clock import (
    deconvolve_cell_types_simplex,
    fit_epigenetic_clock,
    predict_epigenetic_age,
    project_to_simplex,
    simulate_epigenetic_clock_cohort,
    simulate_methylation_deconvolution_benchmark,
)
from cistroma.genome import generate_synthetic_locus
from cistroma.methylation import (
    call_dmr_regions,
    detect_differential_methylation_loci,
    estimate_beta_binomial_dispersion,
    simulate_wgbs_dataset,
    smooth_methylation_profile,
)


def test_wgbs_beta_binomial_dispersion_and_dmr_recovery() -> None:
    locus = generate_synthetic_locus(length=10000, seed=81)
    wgbs = simulate_wgbs_dataset(
        locus=locus,
        n_cpgs=160,
        mean_coverage=40.0,
        overdispersion=0.03,
        seed=81,
    )
    sites, rho = detect_differential_methylation_loci(
        wgbs["positions"],  # type: ignore[arg-type]
        wgbs["ctrl_meth"],  # type: ignore[arg-type]
        wgbs["ctrl_total"],  # type: ignore[arg-type]
        wgbs["treat_meth"],  # type: ignore[arg-type]
        wgbs["treat_total"],  # type: ignore[arg-type]
    )
    assert 0.001 <= rho <= 0.25
    assert len(sites) == len(wgbs["positions"])  # type: ignore[arg-type]

    dmrs = call_dmr_regions(sites)
    assert len(dmrs) >= 2
    directions = {d.direction for d in dmrs}
    assert "hypermethylated" in directions
    assert "hypomethylated" in directions
    assert dmrs[0].q_value < 1e-3

    # Verify smoothing stays strictly inside [0, 1]
    pos = np.array([s.position for s in sites], dtype=np.int64)
    betas = np.array([s.treat_meth / max(1, s.treat_total) for s in sites], dtype=np.float64)
    sm = smooth_methylation_profile(pos, betas)
    assert np.all((sm >= 0.0) & (sm <= 1.0))

    rho2 = estimate_beta_binomial_dispersion(
        wgbs["ctrl_meth"],  # type: ignore[arg-type]
        wgbs["ctrl_total"],  # type: ignore[arg-type]
        wgbs["treat_meth"],  # type: ignore[arg-type]
        wgbs["treat_total"],  # type: ignore[arg-type]
    )
    assert abs(rho - rho2) < 1e-9


def test_simplex_projection_and_cell_type_deconvolution_accuracy() -> None:
    proj = project_to_simplex(np.array([-0.4, 0.8, 1.2, -0.1]))
    assert np.all(proj >= 0.0)
    assert abs(float(np.sum(proj)) - 1.0) < 1e-12

    cell_types = ["CD4_T", "CD8_T", "B_Cell", "Monocyte", "NK_Cell"]
    ref, bulk, truth = simulate_methylation_deconvolution_benchmark(
        n_markers=100, cell_types=cell_types, noise_std=0.01, seed=83
    )
    res = deconvolve_cell_types_simplex(ref, bulk, cell_types)
    assert abs(res.sum_proportions - 1.0) < 1e-9
    assert all(v >= 0.0 for v in res.estimated_proportions.values())
    max_err = max(abs(res.estimated_proportions[k] - truth[k]) for k in cell_types)
    assert max_err < 0.04, f"Deconvolution error too large: {max_err}"


def test_elastic_net_epigenetic_clock_cross_validation() -> None:
    x, ages, _ = simulate_epigenetic_clock_cohort(n_samples=90, n_cpgs=50, n_clock_cpgs=10, seed=85)
    model = fit_epigenetic_clock(x, ages, alpha_l1_ratio=0.5, lambda_penalty=0.35, n_folds=5, seed=85)
    assert model.n_nonzero_cpgs >= 5
    assert model.train_r2 > 0.85
    assert model.cv_r2 > 0.78
    assert model.cv_mae < 7.0

    preds = predict_epigenetic_age(model, x[:10])
    assert preds.shape == (10,)
    assert float(np.mean(np.abs(preds - ages[:10]))) < 7.0
