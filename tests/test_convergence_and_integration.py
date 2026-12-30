"""Numerical convergence, reproducibility, and cross-subsystem coupling tests."""

from __future__ import annotations

import numpy as np

from cistroma.abc_model import compute_abc_links
from cistroma.atac import call_atac_peaks, simulate_atac_seq
from cistroma.chromatin_kinetics import simulate_chromatin_spreading
from cistroma.circuits import simulate_cis_regulatory_circuit
from cistroma.genome import build_canonical_tf_library, generate_synthetic_locus
from cistroma.guides import design_guides_for_element
from cistroma.motifs import scan_locus_motifs
from cistroma.nucleosome import compute_locus_nucleosomes
from cistroma.offtarget import OffTargetIndex


def test_deterministic_seeded_reproducibility_end_to_end() -> None:
    l1 = generate_synthetic_locus(length=5000, seed=123)
    l2 = generate_synthetic_locus(length=5000, seed=123)
    assert l1.sequence == l2.sequence
    assert l1.planted_motifs == l2.planted_motifs

    n1 = compute_locus_nucleosomes(l1)
    n2 = compute_locus_nucleosomes(l2)
    assert np.allclose(n1.occupancy, n2.occupancy, atol=1e-12)

    a1 = simulate_atac_seq(l1, n1, n_fragments=5000, seed=123)
    a2 = simulate_atac_seq(l2, n2, n_fragments=5000, seed=123)
    assert np.array_equal(a1.cuts_shifted, a2.cuts_shifted)


def test_coupled_chromatin_repression_reduces_abc_activity_and_expression() -> None:
    locus = generate_synthetic_locus(length=8000, seed=127)
    nuc = compute_locus_nucleosomes(locus)
    atac = simulate_atac_seq(locus, nuc, n_fragments=8000, seed=127)

    # Compute wild-type vs ENH_PROX-silenced ABC scores
    abc_wt = compute_abc_links(locus, atac=atac)
    abc_kd = compute_abc_links(locus, atac=atac, silenced_elements={"ENH_PROX": 0.90})
    wt_share = next(lk.abc_score for lk in abc_wt if lk.enhancer_id == "ENH_PROX" and lk.gene_name == "MYC")
    kd_share = next(lk.abc_score for lk in abc_kd if lk.enhancer_id == "ENH_PROX" and lk.gene_name == "MYC")
    assert kd_share < wt_share * 0.25

    # Coupled ODE reflects strong target gene reduction when promoter + proximal enhancer silenced
    sim = simulate_cis_regulatory_circuit(
        locus, atac=atac, abc_links=abc_wt, perturbations={"PROM_MYC": 0.10, "ENH_PROX": 0.10}, hours=48.0
    )
    assert sim.relative_expression["MYC"] < 0.50


def test_ode_timegrid_convergence_chromatin_spreading() -> None:
    # Verify spatial trajectory convergence across time-grid resolutions
    t_coarse = simulate_chromatin_spreading(
        locus=None, modality="crisproff", total_days=10.0, washout_day=4.0, n_nucleosomes=24, n_timepoints=21
    )
    t_fine = simulate_chromatin_spreading(
        locus=None, modality="crisproff", total_days=10.0, washout_day=4.0, n_nucleosomes=24, n_timepoints=81
    )
    assert abs(t_coarse.silenced_fraction_end - t_fine.silenced_fraction_end) < 1e-3
    assert np.allclose(t_coarse.repressed[-1], t_fine.repressed[-1], atol=1e-3)


def test_all_four_crispr_modalities_design_valid_guides() -> None:
    locus = generate_synthetic_locus(length=7000, seed=131)
    nuc = compute_locus_nucleosomes(locus)
    atac = simulate_atac_seq(locus, nuc, n_fragments=7000, seed=131)
    peaks = call_atac_peaks(atac, chrom=locus.chrom)
    assert len(peaks) >= 2

    ot_idx = OffTargetIndex(locus, nucleosome_profile=nuc)
    prom = locus.promoters()[0]
    for mod in ("crispri", "crispra", "crisproff", "crispron"):
        guides = design_guides_for_element(
            locus,
            prom,
            modality=mod,
            nucleosome_profile=nuc,
            atac_signal=atac.cuts_shifted,
            offtarget_scorer=ot_idx,
            top_k=5,
        )
        assert len(guides) >= 1
        for g in guides:
            assert 0.0 <= g.on_target_score <= 1.0
            assert 0.0 <= g.composite_score <= 1.0
            assert 0.0 < g.chromatin_weighted_specificity <= 100.0

    # Motif scanner recovers planted CTCF insulator sites cleanly
    tf_lib = build_canonical_tf_library()
    hits = scan_locus_motifs(locus, tf_lib, nuc_profile=nuc, p_threshold=1e-3)
    ctcf_hits = [h for h in hits if h.tf_name == "CTCF"]
    assert len(ctcf_hits) >= 2


def test_cpg_durability_scoring_distinguishes_cgi_vs_desert() -> None:
    from cistroma.guides import score_cpg_durability

    locus = generate_synthetic_locus(length=8000, seed=137)
    cgi_pos = locus.cpg_islands[0].interval.midpoint
    desert_pos = 400
    assert score_cpg_durability(locus, cgi_pos, "crisproff") > score_cpg_durability(
        locus, desert_pos, "crisproff"
    )
    high_meth = np.full(locus.length, 0.90, dtype=np.float64)
    low_meth = np.full(locus.length, 0.05, dtype=np.float64)
    assert score_cpg_durability(locus, cgi_pos, "crispron", high_meth) > score_cpg_durability(
        locus, cgi_pos, "crispron", low_meth
    )


def test_element_activity_attenuated_by_chromatin_repression_profile() -> None:
    from cistroma.abc_model import compute_element_activity

    locus = generate_synthetic_locus(length=8000, seed=139)
    prom = locus.promoters()[0]
    positions = np.linspace(100.0, 7900.0, 40)
    low_rep = np.full(40, 0.05, dtype=np.float64)
    high_rep = np.full(40, 0.85, dtype=np.float64)
    act_open = compute_element_activity(prom, chromatin_repression=low_rep, lattice_positions=positions)
    act_rep = compute_element_activity(prom, chromatin_repression=high_rep, lattice_positions=positions)
    assert act_rep < act_open * 0.30


def test_custom_dmr_block_injection_and_recovery() -> None:
    from cistroma.methylation import (
        call_dmr_regions,
        detect_differential_methylation_loci,
        simulate_wgbs_dataset,
    )

    wgbs = simulate_wgbs_dataset(
        locus=None,
        n_cpgs=120,
        mean_coverage=45.0,
        overdispersion=0.02,
        dmr_blocks=[(1500, 3200, 0.65)],
        seed=141,
    )
    sites, _ = detect_differential_methylation_loci(
        wgbs["positions"],  # type: ignore[arg-type]
        wgbs["ctrl_meth"],  # type: ignore[arg-type]
        wgbs["ctrl_total"],  # type: ignore[arg-type]
        wgbs["treat_meth"],  # type: ignore[arg-type]
        wgbs["treat_total"],  # type: ignore[arg-type]
    )
    dmrs = call_dmr_regions(sites)
    assert any(d.direction == "hypermethylated" and d.q_value < 1e-3 for d in dmrs)


def test_bed_comments_and_ascii_guard_rejects_unicode() -> None:
    import pytest
    from cistroma.genome import parse_bed
    from cistroma.viz import assert_pure_ascii

    bed_with_comments = "# header\ntrack name=test\nchr8\t100\t250\tPEAK1\t5.0\t+\n"
    parsed = parse_bed(bed_with_comments)
    assert len(parsed) == 1 and parsed[0].name == "PEAK1"
    with pytest.raises(ValueError):
        assert_pure_ascii("valid ascii \u2500 box")


def test_crispra_spreading_activates_silenced_promoter() -> None:
    traj_a = simulate_chromatin_spreading(
        locus=None, modality="crispra", total_days=12.0, washout_day=5.0, n_nucleosomes=30
    )
    core = slice(13, 18)
    assert float(np.mean(traj_a.active[-1, core])) > float(np.mean(traj_a.active[0, core])) + 0.35
    assert np.allclose(traj_a.active + traj_a.unmodified + traj_a.repressed, 1.0, atol=1e-9)
