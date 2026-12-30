"""Tests for ATAC-seq simulation, MACS peak calling, Tn5 footprinting, and chromatin HMM."""

from __future__ import annotations

import numpy as np

from cistroma.atac import (
    benjamini_hochberg,
    call_atac_peaks,
    compute_atac_qc,
    compute_tn5_sequence_bias,
    simulate_atac_seq,
)
from cistroma.footprinting import (
    CHROMATIN_STATES,
    compute_bias_corrected_cuts,
    compute_differential_footprints,
    score_tf_footprint,
    segment_chromatin_hmm,
)
from cistroma.genome import build_canonical_tf_library, generate_synthetic_locus
from cistroma.nucleosome import compute_locus_nucleosomes


def test_tn5_sequence_bias_normalized_and_palindromic_preference() -> None:
    locus = generate_synthetic_locus(length=4000, seed=31)
    bias = compute_tn5_sequence_bias(locus.sequence)
    assert len(bias) == locus.length
    assert abs(float(np.mean(bias)) - 1.0) < 1e-6
    assert np.all(bias > 0.0)
    # Preferred Tn5 9-mer motif (G-A-C-C-A-G-G-T-C) should exceed disfavored sequence
    b_pref = compute_tn5_sequence_bias("AAAAAGACCAGGTCAAAAA")
    b_weak = compute_tn5_sequence_bias("AAAAACTTTATTTTAAAAA")
    assert float(b_pref[9]) > float(b_weak[9])


def test_atac_simulation_fragment_ladder_and_peak_recovery() -> None:
    locus = generate_synthetic_locus(length=8000, seed=33)
    nuc = compute_locus_nucleosomes(locus, chemical_potential=2.2)
    atac = simulate_atac_seq(locus, nuc, n_fragments=15000, seed=33)

    assert atac.total_fragments == 15000
    assert 0.35 <= atac.nfr_fraction <= 0.70
    assert 0.18 <= atac.mono_nuc_fraction <= 0.50
    assert atac.tss_enrichment > 1.8

    peaks = call_atac_peaks(atac, chrom=locus.chrom, q_threshold=0.01)
    assert len(peaks) >= 3
    qc = compute_atac_qc(atac, peaks)
    assert 0.0 < qc["frip"] <= 1.0

    # Primary promoter must overlap at least one called ATAC-seq peak
    prom = locus.promoters()[0]
    assert any(pk.interval.overlaps(prom.interval) for pk in peaks)


def test_benjamini_hochberg_monotonicity_and_bounds() -> None:
    p = np.array([0.0001, 0.01, 0.04, 0.20, 0.80], dtype=np.float64)
    q = benjamini_hochberg(p)
    assert np.all(q >= p - 1e-12)
    assert np.all((q >= 0.0) & (q <= 1.0))
    assert np.all(np.diff(q) >= -1e-12)


def test_tobias_footprint_recovery_and_differential_comparison() -> None:
    tf_lib = build_canonical_tf_library()
    locus = generate_synthetic_locus(length=8000, seed=37)
    nuc = compute_locus_nucleosomes(locus)

    ap1_sites = [(pos, pos + tf_lib["AP1"].width, 0.90) for name, pos, _ in locus.planted_motifs if name == "AP1"]
    ap1_centers = [s + (e - s) // 2 for s, e, _ in ap1_sites]

    # Condition A: strongly bound AP1
    atac_bound = simulate_atac_seq(locus, nuc, n_fragments=18000, seed=37, bound_tf_sites=ap1_sites)
    # Condition B: depleted AP1 (0% occupancy)
    atac_free = simulate_atac_seq(locus, nuc, n_fragments=18000, seed=38, bound_tf_sites=[])

    exp_c, cor_c = compute_bias_corrected_cuts(locus.sequence, atac_bound.cuts_shifted)
    assert len(exp_c) == locus.length and len(cor_c) == locus.length

    fp_bound = score_tf_footprint("AP1", ap1_centers, tf_lib["AP1"].width, locus.sequence, atac_bound.cuts_shifted)
    fp_free = score_tf_footprint("AP1", ap1_centers, tf_lib["AP1"].width, locus.sequence, atac_free.cuts_shifted)

    assert fp_bound.n_sites == len(ap1_centers)
    assert fp_bound.footprint_depth > fp_free.footprint_depth + 0.15

    diff = compute_differential_footprints({"AP1": fp_bound}, {"AP1": fp_free})
    assert diff["AP1"]["delta_footprint_depth"] < -0.15


def test_4state_chromatin_hmm_posterior_simplex_and_convergence() -> None:
    locus = generate_synthetic_locus(length=6000, seed=41)
    nuc = compute_locus_nucleosomes(locus)
    atac = simulate_atac_seq(locus, nuc, n_fragments=10000, seed=41)
    seg = segment_chromatin_hmm(locus, atac, nuc, bin_size=25, n_em_iters=10)

    assert seg.state_names == CHROMATIN_STATES
    assert seg.posteriors.shape[1] == 4
    assert np.allclose(np.sum(seg.posteriors, axis=1), 1.0, atol=1e-9)
    assert np.allclose(np.sum(seg.transition_matrix, axis=1), 1.0, atol=1e-9)
    assert len(seg.log_likelihood_trace) >= 2
    # Baum-Welch EM must increase (or preserve) data log-likelihood
    assert seg.log_likelihood_trace[-1] >= seg.log_likelihood_trace[0] - 1e-3
    assert set(int(s) for s in seg.viterbi_states) <= {0, 1, 2, 3}
