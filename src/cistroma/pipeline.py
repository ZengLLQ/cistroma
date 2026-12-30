"""High-level end-to-end Cistroma workflow orchestrator and JSON/CSV telemetry export."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Sequence
import numpy as np

from .abc_model import compute_abc_links, compute_shadow_enhancer_redundancy
from .atac import call_atac_peaks, compute_atac_qc, simulate_atac_seq
from .calibration import calibrate_chromatin_kinetics, run_global_sensitivity_analysis
from .chromatin_kinetics import simulate_chromatin_spreading
from .circuits import simulate_cis_regulatory_circuit
from .epigenetic_clock import (
    deconvolve_cell_types_simplex,
    fit_epigenetic_clock,
    simulate_epigenetic_clock_cohort,
    simulate_methylation_deconvolution_benchmark,
)
from .footprinting import score_tf_footprint, segment_chromatin_hmm
from .genome import build_canonical_tf_library, generate_synthetic_locus
from .guides import design_guides_for_element
from .invariants import run_invariant_suite
from .methylation import (
    call_dmr_regions,
    detect_differential_methylation_loci,
    simulate_wgbs_dataset,
)
from .models import GuideCandidate
from .motifs import (
    discover_motif_zoops_em,
    match_motif_against_library,
    scan_locus_motifs,
)
from .nucleosome import compute_locus_nucleosomes, compute_nucleosome_periodicity_spectrum
from .offtarget import OffTargetIndex, analyze_pooled_crispri_screen, simulate_pooled_screen


def run_full_epigenomics_pipeline(
    seed: int = 42,
    locus_length: int = 8000,
    n_atac_fragments: int = 12000,
    modality: str = "crisproff",
    quick: bool = False,
) -> Dict[str, Any]:
    """Execute the complete multi-subsystem Cistroma workflow end-to-end.

    Integrates locus generation -> nucleosome statistical mechanics -> ATAC-seq
    peak calling & 4-state HMM -> TF motif scanning & footprinting -> chromatin-
    aware CRISPRi/a/off guide design & off-target indexing -> pooled RRA screen ->
    1D chromatin spreading & memory half-life -> WGBS Beta-Binomial DMRs & clock ->
    ABC enhancer-promoter circuits -> kinetic calibration, Sobol UQ & 8-point audit.
    """
    tf_lib = build_canonical_tf_library()
    locus = generate_synthetic_locus(length=locus_length, seed=seed, tf_library=tf_lib)

    # 1. Nucleosome positioning & ATAC-seq chromatin accessibility
    nuc = compute_locus_nucleosomes(locus, chemical_potential=2.2)
    nrl_bp, _, _ = compute_nucleosome_periodicity_spectrum(nuc.dyad_prob)
    atac = simulate_atac_seq(locus, nuc, n_fragments=n_atac_fragments, seed=seed)
    peaks = call_atac_peaks(atac, chrom=locus.chrom)
    atac_qc = compute_atac_qc(atac, peaks)
    hmm_seg = segment_chromatin_hmm(locus, atac, nuc, bin_size=25, n_em_iters=8 if quick else 12)

    # 2. Motif scanning, cooperative occupancy, ZOOPS EM discovery & TF footprinting
    motif_hits = scan_locus_motifs(locus, tf_lib, nuc_profile=nuc, p_threshold=1e-3)
    ap1_centers = [h.start + (h.end - h.start) // 2 for h in motif_hits if h.tf_name == "AP1"]
    if not ap1_centers:
        ap1_centers = [pos + 4 for name, pos, _ in locus.planted_motifs if name == "AP1"]
    ap1_fp = score_tf_footprint(
        "AP1", ap1_centers, tf_lib["AP1"].width, locus.sequence, atac.cuts_shifted, peaks=peaks
    )

    peak_seqs = [locus.sequence[pk.interval.start : pk.interval.end] for pk in peaks if pk.interval.length >= 20]
    if peak_seqs:
        denovo_pwm, em_ll, _ = discover_motif_zoops_em(peak_seqs, motif_width=7, n_iters=18, seed=seed)
        denovo_matches = match_motif_against_library(denovo_pwm, tf_lib)[:3]
    else:
        denovo_pwm, em_ll, denovo_matches = None, [], []

    # 3. Chromatin-aware CRISPRi/a/off guide design & pooled RRA screen
    ot_index = OffTargetIndex(locus, nucleosome_profile=nuc)
    primary_prom = locus.promoters()[0]
    guides = design_guides_for_element(
        locus,
        primary_prom,
        modality=modality,
        nucleosome_profile=nuc,
        atac_signal=atac.cuts_shifted,
        offtarget_scorer=ot_index,
        top_k=10,
    )
    screen_elems, ctrl_c, treat_c = simulate_pooled_screen(
        {"PROM_MYC": -2.4, "ENH_PROX": -1.5, "ENH_DIST": -0.9, "ENH_FAR": -0.25},
        guides_per_element=6,
        n_negative_controls=10,
        seed=seed,
    )
    screen_hits = analyze_pooled_crispri_screen(screen_elems, ctrl_c, treat_c)

    # 4. Chromatin mark spreading & heritability kinetics
    traj_off = simulate_chromatin_spreading(
        locus=locus,
        modality="crisproff",
        total_days=14.0 if quick else 20.0,
        washout_day=4.0,
        n_nucleosomes=40 if quick else 55,
    )
    traj_i = simulate_chromatin_spreading(
        locus=locus,
        modality="crispri",
        total_days=14.0 if quick else 20.0,
        washout_day=4.0,
        n_nucleosomes=40 if quick else 55,
    )

    # 5. WGBS Beta-Binomial DMRs, cell-type deconvolution & epigenetic clock
    wgbs = simulate_wgbs_dataset(locus=locus, n_cpgs=120 if quick else 160, seed=seed)
    cpg_sites, est_rho = detect_differential_methylation_loci(
        wgbs["positions"],  # type: ignore[arg-type]
        wgbs["ctrl_meth"],  # type: ignore[arg-type]
        wgbs["ctrl_total"],  # type: ignore[arg-type]
        wgbs["treat_meth"],  # type: ignore[arg-type]
        wgbs["treat_total"],  # type: ignore[arg-type]
    )
    dmrs = call_dmr_regions(cpg_sites)
    ref_mat, bulk_vec, true_mix = simulate_methylation_deconvolution_benchmark(seed=seed)
    deconv = deconvolve_cell_types_simplex(
        ref_mat, bulk_vec, ["CD4_T", "CD8_T", "B_Cell", "Monocyte", "NK_Cell"]
    )
    x_clk, y_age, _ = simulate_epigenetic_clock_cohort(n_samples=60 if quick else 80, seed=seed)
    clock_model = fit_epigenetic_clock(x_clk, y_age, seed=seed)

    # 6. ABC enhancer-promoter links & coupled circuit perturbation
    abc_links = compute_abc_links(locus, atac=atac)
    redundancy = compute_shadow_enhancer_redundancy(abc_links)
    circuit = simulate_cis_regulatory_circuit(
        locus,
        atac=atac,
        abc_links=abc_links,
        perturbations={"ENH_PROX": 0.10},
        hours=48.0,
    )

    # 7. Calibration, Sobol sensitivity & 8-point invariant audit
    calib = calibrate_chromatin_kinetics(seed=seed, max_nfev=18 if quick else 35)
    sobol = run_global_sensitivity_analysis(
        n_sobol_base=8 if quick else 16,
        n_morris_trajectories=4 if quick else 6,
        seed=seed,
    )
    invariants = run_invariant_suite(seed=seed)

    return {
        "locus": locus,
        "nucleosome": nuc,
        "nrl_bp": nrl_bp,
        "atac": atac,
        "peaks": peaks,
        "atac_qc": atac_qc,
        "hmm": hmm_seg,
        "motif_hits": motif_hits,
        "ap1_footprint": ap1_fp,
        "denovo_pwm": denovo_pwm,
        "denovo_ll": em_ll,
        "denovo_matches": denovo_matches,
        "guides": guides,
        "screen_hits": screen_hits,
        "traj_crisproff": traj_off,
        "traj_crispri": traj_i,
        "cpg_sites": cpg_sites,
        "wgbs_rho": est_rho,
        "dmrs": dmrs,
        "deconvolution": deconv,
        "true_mix": true_mix,
        "clock_model": clock_model,
        "abc_links": abc_links,
        "redundancy": redundancy,
        "circuit": circuit,
        "calibration": calib,
        "sobol": sobol,
        "invariants": invariants,
    }


def export_summary_json(results: Dict[str, Any], output_path: Path) -> Path:
    """Serialize structured telemetry summary from a pipeline run to JSON."""
    payload: Dict[str, Any] = {
        "locus_name": results["locus"].name,
        "locus_length_bp": results["locus"].length,
        "n_cpg_islands": len(results["locus"].cpg_islands),
        "expected_nucleosomes": results["nucleosome"].expected_nucleosomes,
        "dominant_nrl_bp": results["nrl_bp"],
        "atac_qc": results["atac_qc"],
        "n_motif_hits": len(results["motif_hits"]),
        "ap1_footprint_depth": results["ap1_footprint"].footprint_depth,
        "top_guides": [
            {
                "guide_id": g.guide_id,
                "modality": g.modality,
                "spacer": g.spacer,
                "pam": g.pam,
                "position": g.position,
                "tss_distance": g.tss_distance,
                "on_target_score": g.on_target_score,
                "chromatin_weighted_specificity": g.chromatin_weighted_specificity,
                "composite_score": g.composite_score,
            }
            for g in results["guides"][:5]
        ],
        "crisproff_memory_half_life_days": results["traj_crisproff"].memory_half_life_days,
        "crispri_memory_half_life_days": results["traj_crispri"].memory_half_life_days,
        "wgbs_estimated_rho": results["wgbs_rho"],
        "n_dmrs": len(results["dmrs"]),
        "deconvolution_proportions": results["deconvolution"].estimated_proportions,
        "clock_cv_r2": results["clock_model"].cv_r2,
        "clock_cv_mae": results["clock_model"].cv_mae,
        "circuit_relative_expression": results["circuit"].relative_expression,
        "calibration_r2": results["calibration"].r_squared,
        "sobol_st": results["sobol"].sobol_st,
        "invariants_passed": sum(1 for c in results["invariants"] if c.passed),
        "invariants_total": len(results["invariants"]),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")
    return output_path


def export_guides_csv(guides: Sequence[GuideCandidate], output_path: Path) -> Path:
    """Export ranked CRISPR guide candidates to a flat CSV table."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "guide_id",
        "modality",
        "target_element",
        "position",
        "strand",
        "tss_distance",
        "spacer",
        "pam",
        "gc_content",
        "delta_g_hybrid",
        "sequence_score",
        "position_score",
        "chromatin_score",
        "cpg_durability_score",
        "on_target_score",
        "mit_specificity",
        "cfd_specificity",
        "chromatin_weighted_specificity",
        "composite_score",
        "off_target_count",
    ]
    with output_path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for g in guides:
            writer.writerow(
                {
                    "guide_id": g.guide_id,
                    "modality": g.modality,
                    "target_element": g.target_element,
                    "position": g.position,
                    "strand": g.strand,
                    "tss_distance": g.tss_distance,
                    "spacer": g.spacer,
                    "pam": g.pam,
                    "gc_content": f"{g.gc_content:.4f}",
                    "delta_g_hybrid": f"{g.delta_g_hybrid:.3f}",
                    "sequence_score": f"{g.sequence_score:.4f}",
                    "position_score": f"{g.position_score:.4f}",
                    "chromatin_score": f"{g.chromatin_score:.4f}",
                    "cpg_durability_score": f"{g.cpg_durability_score:.4f}",
                    "on_target_score": f"{g.on_target_score:.4f}",
                    "mit_specificity": f"{g.mit_specificity:.2f}",
                    "cfd_specificity": f"{g.cfd_specificity:.2f}",
                    "chromatin_weighted_specificity": f"{g.chromatin_weighted_specificity:.2f}",
                    "composite_score": f"{g.composite_score:.4f}",
                    "off_target_count": g.off_target_count,
                }
            )
    return output_path


def _ensure_numpy_used() -> float:
    return float(np.finfo(np.float64).eps)
