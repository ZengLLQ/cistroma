"""Tests for exact PWM DP, cooperativity, ZOOPS EM, CRISPRi/a/off guides, off-targets & RRA."""

from __future__ import annotations

import numpy as np

from cistroma.atac import simulate_atac_seq
from cistroma.genome import build_canonical_tf_library, generate_synthetic_locus
from cistroma.guides import (
    compute_sgrna_self_fold_penalty,
    design_guides_for_element,
    rna_dna_hybrid_dg,
    score_chromatin_gating,
    score_positional_activity,
    score_spacer_sequence,
)
from cistroma.motifs import (
    compare_pwms_pearson,
    discover_motif_zoops_em,
    exact_pwm_score_distribution,
    pwm_score_to_pvalue,
    scan_locus_motifs,
    scan_pwm_hits,
    solve_cooperative_tf_occupancy,
)
from cistroma.nucleosome import compute_locus_nucleosomes
from cistroma.offtarget import (
    OffTargetIndex,
    alpha_rra_score,
    analyze_pooled_crispri_screen,
    compute_cfd_score,
    compute_mit_score,
    simulate_pooled_screen,
)


def test_exact_pwm_dp_distribution_and_methylation_sensitivity() -> None:
    lib = build_canonical_tf_library()
    ctcf = lib["CTCF"]
    grid, surv = exact_pwm_score_distribution(ctcf)
    assert abs(float(surv[0]) - 1.0) < 1e-9
    assert np.all(np.diff(surv) <= 1e-12)
    assert pwm_score_to_pvalue(float(grid[-1]), grid, surv) < 1e-5

    # CTCF is methyl-sensitive (+2.8 k_B T per mCpG): methylating its consensus lowers occupancy
    dna = "A" * 40 + ctcf.consensus + "T" * 40
    unmeth = np.zeros(len(dna), dtype=np.float64)
    meth = np.ones(len(dna), dtype=np.float64)
    h_un = scan_pwm_hits(dna, ctcf, p_threshold=1e-2, cpg_methylation=unmeth)
    h_me = scan_pwm_hits(dna, ctcf, p_threshold=1e-2, cpg_methylation=meth)
    assert len(h_un) >= 1 and len(h_me) >= 1
    assert h_un[0].occupancy > h_me[0].occupancy + 0.10


def test_cooperative_tf_occupancy_boosts_paired_sites() -> None:
    lib = build_canonical_tf_library()
    ap1 = lib["AP1"]
    nfkb = lib["NFKB"]
    # Plant two non-overlapping sites 15 bp apart
    dna = "C" * 30 + ap1.consensus + "A" * 15 + nfkb.consensus + "G" * 30
    hits = scan_pwm_hits(dna, ap1, p_threshold=1e-2, tf_concentration_nm=3.0) + scan_pwm_hits(
        dna, nfkb, p_threshold=1e-2, tf_concentration_nm=3.0
    )
    refined = solve_cooperative_tf_occupancy(hits, cooperativity_distance_bp=40, cooperativity_kt=2.0)
    assert len(refined) == len(hits)
    assert float(np.mean([h.occupancy for h in refined])) > float(np.mean([h.occupancy for h in hits]))


def test_zoops_em_recovers_planted_motif() -> None:
    rng = np.random.default_rng(51)
    motif = "TGACTCA"
    bases = np.array(list("ACGT"))
    seqs = []
    for _ in range(30):
        bg = list("".join(rng.choice(bases, size=60)))
        pos = int(rng.integers(5, 45))
        bg[pos : pos + len(motif)] = list(motif)
        seqs.append("".join(bg))

    discovered, ll_hist, post = discover_motif_zoops_em(seqs, motif_width=7, n_iters=25, seed=51)
    assert len(ll_hist) >= 2
    assert ll_hist[-1] >= ll_hist[0] - 1e-4
    assert float(np.mean(post)) > 0.65

    lib = build_canonical_tf_library()
    r_val, _, _ = compare_pwms_pearson(discovered, lib["AP1"])
    assert r_val > 0.85


def test_crispri_crispra_crisproff_positional_and_chromatin_biophysics() -> None:
    # CRISPRi peaks downstream (+45 bp), CRISPRa peaks upstream (-170 bp)
    assert score_positional_activity(45, "crispri", "+") > score_positional_activity(-200, "crispri", "+")
    assert score_positional_activity(-170, "crispra", "+") > score_positional_activity(80, "crispra", "+")

    # Pol III TTTT terminator strongly penalizes sgRNA sequence score
    good_sc, dg_good, pen_good = score_spacer_sequence("GCGTACGTAGCTGACTCGAG", "AGG")
    bad_sc, _, pen_bad = score_spacer_sequence("GCTTTTGTAGCTGACTCGAG", "AGG")
    assert dg_good < -15.0
    assert pen_bad > pen_good
    assert good_sc > bad_sc
    assert compute_sgrna_self_fold_penalty("GCGCATCGATGCGCAAAAAA") > 0.10
    assert rna_dna_hybrid_dg("GGGGGGGGGG") < rna_dna_hybrid_dg("TTTTTTTTTT")

    # Chromatin accessibility gates CRISPRi efficacy
    locus = generate_synthetic_locus(length=6000, seed=53)
    nuc = compute_locus_nucleosomes(locus)
    open_pos = int(np.argmax(nuc.accessibility[500:-500])) + 500
    closed_pos = int(np.argmin(nuc.accessibility[500:-500])) + 500
    assert score_chromatin_gating(open_pos, 20, "crispri", nuc) > score_chromatin_gating(
        closed_pos, 20, "crispri", nuc
    )


def test_pigeonhole_offtarget_index_exact_recall_vs_bruteforce() -> None:
    locus = generate_synthetic_locus(length=5000, seed=59)
    nuc = compute_locus_nucleosomes(locus)
    atac = simulate_atac_seq(locus, nuc, n_fragments=6000, seed=59)
    idx = OffTargetIndex(locus, nucleosome_profile=nuc)

    # Plant an exact 2-mismatch near-duplicate spacer search test against all indexed sites
    query = idx.sites[10][2]
    indexed_hits = idx.search(
        query,
        max_mismatches=3,
        on_target_pos=idx.sites[10][0],
        on_target_strand=idx.sites[10][1],
    )

    brute_positions = {
        (pos, strand)
        for pos, strand, proto, _ in idx.sites
        if not (pos == idx.sites[10][0] and strand == idx.sites[10][1])
        and sum(1 for a, b in zip(query, proto) if a != b) <= 3
    }
    indexed_positions = {(h.position, h.strand) for h in indexed_hits}
    assert indexed_positions == brute_positions

    # Monotonicity of CFD and MIT under added seed mismatches
    c0, mm0 = compute_cfd_score(query, query, "AGG")
    mut1 = query[:18] + ("A" if query[18] != "A" else "C") + query[19:]
    mut2 = mut1[:16] + ("A" if mut1[16] != "A" else "C") + mut1[17:]
    c1, mm1 = compute_cfd_score(query, mut1, "AGG")
    c2, mm2 = compute_cfd_score(query, mut2, "AGG")
    assert mm0 == () and len(mm1) == 1 and len(mm2) == 2
    assert c0 > c1 > c2
    m0 = compute_mit_score(query, query, "AGG")
    m1 = compute_mit_score(query, mut1, "AGG")
    m2 = compute_mit_score(query, mut2, "AGG")
    assert m0 > m1 > m2

    # End-to-end guide design on primary promoter
    prom = locus.promoters()[0]
    guides = design_guides_for_element(
        locus,
        prom,
        modality="crisproff",
        nucleosome_profile=nuc,
        atac_signal=atac.cuts_shifted,
        offtarget_scorer=idx,
        top_k=8,
    )
    assert len(guides) > 0
    assert all(guides[i].composite_score >= guides[i + 1].composite_score for i in range(len(guides) - 1))


def test_pooled_crispri_alpha_rra_identifies_true_hits() -> None:
    # Strong uniform-top guides yield tiny RRA p-value; uniform null ranks yield high p-value
    _, p_sig = alpha_rra_score([0.005, 0.01, 0.02, 0.04, 0.09])
    _, p_null = alpha_rra_score([0.28, 0.45, 0.62, 0.77, 0.91])
    assert p_sig < 1e-4
    assert p_null > 0.25

    elems, ctrl_c, treat_c = simulate_pooled_screen(
        {"PROM_MYC": -2.6, "ENH_PROX": -1.8},
        guides_per_element=6,
        n_negative_controls=15,
        seed=61,
    )
    hits = analyze_pooled_crispri_screen(elems, ctrl_c, treat_c)
    top_ids = {h.element_id for h in hits[:2]}
    assert top_ids == {"PROM_MYC", "ENH_PROX"}
    assert hits[0].fdr_q < 0.05
    assert hits[0].direction == "depleted"

    locus = generate_synthetic_locus(length=5000, seed=61)
    all_hits = scan_locus_motifs(locus, build_canonical_tf_library())
    assert len(all_hits) >= 5
