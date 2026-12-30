"""8-point physical, thermodynamic, and statistical invariant verification engine.

Audits exact mathematical conservation laws and monotonicity properties across
all Cistroma subsystems:
1. Statistical-mechanical nucleosome grand-canonical identity:
   ``|d(ln Z)/d(mu) - <N_nuc>| / <N_nuc> < 1e-3`` and ``0 <= O(x) <= 1``.
2. Exact discrete PWM score DP distribution normalization: ``|sum(pmf) - 1| < 1e-9``.
3. 4-state chromatin HMM Forward-Backward posterior simplex normalization:
   ``max_t |sum_k P(S_t = k | Y) - 1| < 1e-9``.
4. Epigenetic spreading simplex conservation across replication divisions:
   ``max_{t,i} |A_i(t) + U_i(t) + R_i(t) - 1| < 1e-9``.
5. CRISPRoff vs. CRISPRi epigenetic memory hierarchy:
   heritable CRISPRoff silencing exceeds transient CRISPRi post-washout persistence.
6. Off-target CFD/MIT mismatch monotonicity:
   strict score decrease whenever additional seed mismatches are introduced.
7. Simplex methylation cell-type deconvolution conservation:
   ``w_k >= 0`` and ``|sum(w_k) - 1| < 1e-9``.
8. Activity-by-Contact (ABC) per-gene probability normalization:
   ``max_g |sum_e ABC_{e,g} - 1| < 1e-9``.
"""

from __future__ import annotations

from typing import Dict, List
import numpy as np

from .abc_model import compute_abc_links
from .atac import simulate_atac_seq
from .chromatin_kinetics import simulate_chromatin_spreading
from .epigenetic_clock import (
    deconvolve_cell_types_simplex,
    simulate_methylation_deconvolution_benchmark,
)
from .footprinting import segment_chromatin_hmm
from .genome import build_canonical_tf_library, generate_synthetic_locus
from .models import InvariantCheck
from .motifs import exact_pwm_score_distribution
from .nucleosome import compute_locus_nucleosomes, verify_partition_derivative
from .offtarget import compute_cfd_score, compute_mit_score


def run_invariant_suite(seed: int = 42) -> List[InvariantCheck]:
    """Execute all 8 mathematical, physical, and statistical invariant checks."""
    checks: List[InvariantCheck] = []
    locus = generate_synthetic_locus(length=5000, seed=seed)
    tf_lib = build_canonical_tf_library()

    # 1. Nucleosome grand-canonical partition derivative identity & occupancy bounds
    nuc = compute_locus_nucleosomes(locus, chemical_potential=2.2)
    exp_n, deriv_n, rel_err = verify_partition_derivative(
        nuc.binding_energy, locus.length, footprint=nuc.footprint, chemical_potential=2.2
    )
    occ_ok = bool(np.all((nuc.occupancy >= -1e-12) & (nuc.occupancy <= 1.0 + 1e-12)))
    checks.append(
        InvariantCheck(
            name="nucleosome_partition_identity",
            passed=(rel_err < 1e-3 and occ_ok),
            observed=rel_err,
            threshold="< 1e-3 relative error & O(x) in [0,1]",
            detail=f"<N>={exp_n:.3f}, d(lnZ)/dmu={deriv_n:.3f}, rel_err={rel_err:.2e}",
        )
    )

    # 2. Exact PWM score DP survival boundary normalization (survival[0] == 1.0)
    _, surv = exact_pwm_score_distribution(tf_lib["CTCF"])
    pmf_err = abs(float(surv[0]) - 1.0)
    monotone_surv = bool(np.all(np.diff(surv) <= 1e-12))
    checks.append(
        InvariantCheck(
            name="pwm_exact_dp_normalization",
            passed=(pmf_err < 1e-9 and monotone_surv),
            observed=pmf_err,
            threshold="|P(S >= S_min) - 1| < 1e-9 & monotone",
            detail=f"CTCF survival[0]={surv[0]:.12f}, monotone={monotone_surv}",
        )
    )

    # 3. 4-state chromatin HMM posterior normalization
    atac = simulate_atac_seq(locus, nuc, n_fragments=6000, seed=seed)
    seg = segment_chromatin_hmm(locus, atac, nuc, bin_size=25, n_em_iters=8)
    hmm_err = float(np.max(np.abs(np.sum(seg.posteriors, axis=1) - 1.0)))
    checks.append(
        InvariantCheck(
            name="hmm_posterior_simplex",
            passed=(hmm_err < 1e-9),
            observed=hmm_err,
            threshold="max |sum_k gamma_t,k - 1| < 1e-9",
            detail=f"bins={len(seg.viterbi_states)}, max_err={hmm_err:.2e}",
        )
    )

    # 4. Chromatin spreading simplex conservation A + U + R == 1 across mitotic divisions
    traj_off = simulate_chromatin_spreading(
        locus=locus, modality="crisproff", total_days=14.0, washout_day=4.0, n_nucleosomes=30
    )
    simplex_err = float(
        np.max(np.abs((traj_off.active + traj_off.unmodified + traj_off.repressed) - 1.0))
    )
    checks.append(
        InvariantCheck(
            name="chromatin_simplex_conservation",
            passed=(simplex_err < 1e-9),
            observed=simplex_err,
            threshold="max |A+U+R - 1| < 1e-9",
            detail=f"divisions={traj_off.cell_divisions}, max_err={simplex_err:.2e}",
        )
    )

    # 5. Epigenetic memory hierarchy: CRISPRoff post-washout persistence > CRISPRi
    traj_i = simulate_chromatin_spreading(
        locus=locus, modality="crispri", total_days=14.0, washout_day=4.0, n_nucleosomes=30
    )
    mem_ratio = traj_off.silenced_fraction_end / max(1e-6, traj_i.silenced_fraction_end)
    checks.append(
        InvariantCheck(
            name="crisproff_vs_crispri_memory",
            passed=(traj_off.silenced_fraction_end > traj_i.silenced_fraction_end + 0.15),
            observed=mem_ratio,
            threshold="CRISPRoff_end > CRISPRi_end + 0.15",
            detail=(
                f"CRISPRoff_end={traj_off.silenced_fraction_end:.3f} vs "
                f"CRISPRi_end={traj_i.silenced_fraction_end:.3f}"
            ),
        )
    )

    # 6. CFD & MIT off-target mismatch strict monotonicity
    sp = "GCTAGCTGATCGATCGATCG"
    t0 = sp
    t1 = sp[:17] + ("A" if sp[17] != "A" else "C") + sp[18:]
    t2 = t1[:15] + ("A" if t1[15] != "A" else "C") + t1[16:]
    c0, _ = compute_cfd_score(sp, t0, "AGG")
    c1, _ = compute_cfd_score(sp, t1, "AGG")
    c2, _ = compute_cfd_score(sp, t2, "AGG")
    m0 = compute_mit_score(sp, t0, "AGG")
    m1 = compute_mit_score(sp, t1, "AGG")
    m2 = compute_mit_score(sp, t2, "AGG")
    mono_ok = (c0 > c1 > c2) and (m0 > m1 > m2)
    checks.append(
        InvariantCheck(
            name="offtarget_mismatch_monotonicity",
            passed=mono_ok,
            observed=c2,
            threshold="S(0mm) > S(1mm) > S(2mm) for CFD & MIT",
            detail=f"CFD=({c0:.3f}>{c1:.3f}>{c2:.3f}), MIT=({m0:.3f}>{m1:.3f}>{m2:.3f})",
        )
    )

    # 7. Methylation cell-type deconvolution simplex invariant
    ref, bulk, _ = simulate_methylation_deconvolution_benchmark(seed=seed)
    cell_names = ["CD4_T", "CD8_T", "B_Cell", "Monocyte", "NK_Cell"]
    deconv = deconvolve_cell_types_simplex(ref, bulk, cell_names)
    sum_err = abs(deconv.sum_proportions - 1.0)
    nonneg_ok = all(v >= -1e-12 for v in deconv.estimated_proportions.values())
    checks.append(
        InvariantCheck(
            name="methylation_deconvolution_simplex",
            passed=(sum_err < 1e-9 and nonneg_ok),
            observed=sum_err,
            threshold="|sum(w) - 1| < 1e-9 & w >= 0",
            detail=f"sum={deconv.sum_proportions:.12f}, rmse={deconv.residual_rmse:.4f}",
        )
    )

    # 8. Activity-by-Contact (ABC) per-gene probability normalization
    abc_links = compute_abc_links(locus, atac=atac)
    by_gene: Dict[str, float] = {}
    for lk in abc_links:
        by_gene[lk.gene_name] = by_gene.get(lk.gene_name, 0.0) + lk.abc_score
    abc_err = max((abs(total - 1.0) for total in by_gene.values()), default=0.0)
    checks.append(
        InvariantCheck(
            name="abc_gene_normalization",
            passed=(abc_err < 1e-9 and len(by_gene) > 0),
            observed=abc_err,
            threshold="max_g |sum_e ABC_{e,g} - 1| < 1e-9",
            detail=f"genes={len(by_gene)}, max_err={abc_err:.2e}",
        )
    )

    return checks
