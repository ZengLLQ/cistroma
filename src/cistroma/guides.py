"""Chromatin-aware CRISPRi, CRISPRa, CRISPRoff, and CRISPRon guide-RNA scoring engine.

Combines nucleic-acid thermodynamics and Horlbeck/Nuñez-style chromatin biophysics:
1. Sugimoto et al. (1995) RNA:DNA hybrid nearest-neighbor free energy (kcal/mol)
   for the 20 nt sgRNA spacer-target R-loop duplex,
2. sgRNA intrinsic quality features (GC optimality, seed-region stability, Pol III
   TTTT terminator, homopolymer runs, G-quadruplex, and intramolecular stem-loop
   self-complementarity penalty),
3. Effector-specific TSS-relative positional activity kernels:
   - ``crispri`` (dCas9-KRAB / Zim3-dCas9): optimal window [-50, +300] bp with
     peak near +45 bp and RNA Pol II non-template strand roadblock preference,
   - ``crispra`` (dCas9-VPR / SAM): optimal upstream activation window [-400, -50] bp
     peaking near -170 bp,
   - ``crisproff`` (dCas9-DNMT3A-3L-KRAB): promoter CpG-island proximity and
     durable methylation establishment potential across [-300, +400] bp,
   - ``crispron`` (dCas9-TET1-VP64): hypermethylated CpG demethylation and
     transcriptional reactivation window across [-350, +150] bp,
4. Chromatin accessibility / nucleosome dyad steric barrier gating (Horlbeck et al.)
   so nucleosome-occluded spacers receive realistic activity attenuation.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

from .genome import gc_content, reverse_complement
from .models import (
    FloatArray,
    GuideCandidate,
    Locus,
    NucleosomeProfile,
    OffTargetHit,
    RegulatoryElement,
)


# Sugimoto et al. (1995) Biochemistry 34:11211 RNA:DNA hybrid nearest-neighbor
# free energy parameters dG_37 (kcal/mol) indexed by 5'-DNA-3' dinucleotide
# paired with its complementary RNA spacer.
SUGIMOTO_RNA_DNA_DG37: Dict[str, float] = {
    "AA": -1.0,
    "AC": -2.1,
    "AG": -1.8,
    "AT": -0.9,
    "CA": -0.9,
    "CC": -2.1,
    "CG": -1.7,
    "CT": -0.9,
    "GA": -1.3,
    "GC": -2.7,
    "GG": -2.9,
    "GT": -1.1,
    "TA": -0.6,
    "TC": -1.5,
    "TG": -1.6,
    "TT": -0.2,
}
SUGIMOTO_INITIATION_DG37: float = 1.9

# Position-specific spacer nucleotide preference weights (positions 0..19, 5'->3' PAM-proximal)
# reflecting Horlbeck / Doench CRISPRi/a empirical preferences (e.g. G favored at pos 19, T disfavored).
SPACER_POS_WEIGHTS: Dict[Tuple[int, str], float] = {
    (19, "G"): 0.22,
    (19, "C"): 0.08,
    (19, "T"): -0.25,
    (18, "C"): 0.14,
    (18, "G"): 0.10,
    (17, "A"): 0.10,
    (17, "C"): 0.08,
    (16, "G"): 0.12,
    (15, "C"): 0.10,
    (14, "G"): 0.08,
    (13, "T"): -0.10,
    (12, "G"): 0.08,
    (10, "A"): 0.06,
    (3, "G"): 0.06,
    (0, "G"): 0.10,  # U6 Pol III +1 transcription start favors 5' G
}

VALID_MODALITIES = ("crispri", "crispra", "crisproff", "crispron")


def rna_dna_hybrid_dg(spacer: str) -> float:
    """Calculate Sugimoto RNA:DNA hybrid free energy dG_37 (kcal/mol) for a spacer."""
    seq = spacer.upper()
    if len(seq) < 2:
        return 0.0
    dg = SUGIMOTO_INITIATION_DG37
    for i in range(len(seq) - 1):
        dinuc = seq[i : i + 2]
        dg += SUGIMOTO_RNA_DNA_DG37.get(dinuc, -1.2)
    return float(dg)


def compute_sgrna_self_fold_penalty(spacer: str) -> float:
    """Estimate intramolecular stem-loop and scaffold interaction penalty in [0, 1].

    Detects:
    - Internal inverted repeats (self-complementary hairpins >= 4 bp inside spacer),
    - Complementarity to the conserved SpCas9 sgRNA direct-repeat stem (``GTTTTAGAGC``),
    - Pol III termination motifs (``TTTT``), homopolymers (``AAAA``/``GGGG``/``CCCC``),
      and G-quadruplex-prone runs.
    """
    seq = spacer.upper()
    n = len(seq)
    penalty = 0.0

    # Pol III terminator (TTTT) strongly aborts U6-driven sgRNA transcription
    if "TTTT" in seq:
        penalty += 0.55
    elif "TTT" in seq[-6:]:
        penalty += 0.20

    # Homopolymers and G-quadruplex tracts
    for homo in ("GGGG", "CCCC", "AAAA"):
        if homo in seq:
            penalty += 0.22

    # Internal hairpin scan (stem >= 4 bp with loop >= 3 nt)
    max_stem = 0
    for i in range(n - 10):
        sub = seq[i : i + 4]
        rc = reverse_complement(sub)
        if rc in seq[i + 7 :]:
            max_stem = max(max_stem, 4)
            if i + 5 <= n - 8:
                rc5 = reverse_complement(seq[i : i + 5])
                if rc5 in seq[i + 8 :]:
                    max_stem = max(max_stem, 5)
    if max_stem >= 5:
        penalty += 0.28
    elif max_stem == 4:
        penalty += 0.12

    # Complementarity with SpCas9 scaffold repeat stem (5'-GTTTTAGAGCTA-3')
    scaffold_stem = "GTTTTAGAGCTA"
    for i in range(0, n - 4):
        rc5 = reverse_complement(seq[i : i + 5])
        if rc5 in scaffold_stem:
            penalty += 0.15
            break

    return float(np.clip(penalty, 0.0, 1.0))


def score_spacer_sequence(spacer: str, pam: str = "NGG") -> Tuple[float, float, float]:
    """Compute intrinsic sgRNA sequence activity score in [0, 1].

    Returns:
        Tuple ``(sequence_score, delta_g_hybrid_kcal, self_fold_penalty)``.
    """
    seq = spacer.upper()
    gc = gc_content(seq)
    dg_hyb = rna_dna_hybrid_dg(seq)
    dg_seed = rna_dna_hybrid_dg(seq[-10:])
    fold_pen = compute_sgrna_self_fold_penalty(seq)

    # Optimal GC range centered at 55% (symmetric Gaussian falloff outside 40-70%)
    gc_term = float(np.exp(-0.5 * ((gc - 0.55) / 0.18) ** 2))

    # Optimal hybrid stability around -24 kcal/mol (too weak fails R-loop; too strong stalls)
    hyb_term = float(np.exp(-0.5 * ((dg_hyb - (-24.5)) / 7.5) ** 2))
    seed_term = float(np.exp(-0.5 * ((dg_seed - (-12.0)) / 4.8) ** 2))

    # Position-specific empirical weights
    pos_bonus = 0.0
    for pos, ch in enumerate(seq):
        pos_bonus += SPACER_POS_WEIGHTS.get((pos, ch), 0.0)
    pos_term = float(1.0 / (1.0 + np.exp(-2.2 * pos_bonus)))

    # PAM efficiency factor (canonical NGG = 1.0, NAG = 0.35, NGA = 0.25)
    pam_u = pam.upper()
    if len(pam_u) == 3 and pam_u[1:] == "GG":
        pam_factor = 1.0
    elif len(pam_u) == 3 and pam_u[1:] == "AG":
        pam_factor = 0.35
    elif len(pam_u) == 3 and pam_u[1:] == "GA":
        pam_factor = 0.25
    else:
        pam_factor = 0.10

    raw = (0.28 * gc_term + 0.26 * hyb_term + 0.20 * seed_term + 0.26 * pos_term) * pam_factor
    score = float(np.clip(raw * (1.0 - 0.85 * fold_pen), 0.0, 1.0))
    return score, dg_hyb, fold_pen


def score_positional_activity(
    tss_distance: int,
    modality: str,
    strand: str,
    gene_strand: str = "+",
    element_kind: str = "promoter",
    element_center_distance: int = 0,
) -> float:
    """Evaluate effector-specific positional efficacy score in [0, 1].

    For promoter targets:
    - ``crispri``: bimodal/asymmetric Horlbeck kernel peaking at TSS + 45 bp over
      [-50, +300] bp with a +8% bonus on the non-template strand for downstream
      RNA Pol II steric roadblock.
    - ``crispra``: upstream activation kernel peaking at TSS - 170 bp over [-420, -40] bp.
    - ``crisproff``: broad epigenetic silencing window [-300, +400] bp peaking near TSS + 30 bp.
    - ``crispron``: reactivation window [-350, +180] bp peaking near TSS - 90 bp.

    For distal enhancers, scores peak directly over the enhancer nucleosome-free core
    (``element_center_distance == 0``) with Gaussian half-width 150 bp.
    """
    mod = modality.lower()
    if mod not in VALID_MODALITIES:
        raise ValueError(f"Unsupported modality {modality!r}; expected one of {VALID_MODALITIES}")

    if element_kind != "promoter":
        # Distal enhancer targeting peaks at enhancer NFR center
        sigma = 140.0 if mod in ("crispri", "crisproff") else 160.0
        return float(np.clip(np.exp(-0.5 * (float(element_center_distance) / sigma) ** 2), 0.02, 1.0))

    d = float(tss_distance)
    if mod == "crispri":
        # Peak at +45 bp, sharper drop upstream of -50 bp, broader tail to +300 bp
        sigma = 65.0 if d < 45.0 else 135.0
        base = float(np.exp(-0.5 * ((d - 45.0) / sigma) ** 2))
        # Non-template strand steric roadblock bonus downstream of TSS
        is_nontemplate = strand == gene_strand
        if d > 0.0 and is_nontemplate:
            base = min(1.0, base * 1.08)
        return float(np.clip(base, 0.01, 1.0))

    if mod == "crispra":
        # Upstream activation window [-420, -40] bp peaking at -170 bp; downstream steric block hurts activation
        if d > -20.0:
            return float(np.clip(0.15 * np.exp(-((d + 20.0) / 80.0) ** 2), 0.01, 0.20))
        sigma = 115.0 if d < -170.0 else 72.0
        return float(np.clip(np.exp(-0.5 * ((d - (-170.0)) / sigma) ** 2), 0.01, 1.0))

    if mod == "crisproff":
        # Broad promoter CGI nucleation window [-300, +400] bp
        sigma = 150.0 if d < 30.0 else 210.0
        return float(np.clip(np.exp(-0.5 * ((d - 30.0) / sigma) ** 2), 0.02, 1.0))

    # crispron (dCas9-TET1-VP64): upstream + core promoter demethylation window
    sigma = 145.0 if d < -90.0 else 120.0
    return float(np.clip(np.exp(-0.5 * ((d - (-90.0)) / sigma) ** 2), 0.02, 1.0))


def score_chromatin_gating(
    position: int,
    spacer_len: int,
    modality: str,
    nucleosome_profile: Optional[NucleosomeProfile] = None,
    atac_signal: Optional[FloatArray] = None,
) -> float:
    """Compute chromatin accessibility / nucleosome barrier gating factor in [0, 1].

    Horlbeck et al. (eLife 2016) demonstrated that dCas9 binding is strongly
    impeded by positioned nucleosomes (high occupancy ``O(x)``), with CRISPRi
    especially sensitive to nucleosome occlusion while CRISPRa retains partial
    pioneer-like activity at moderately occupied upstream sites.
    """
    if nucleosome_profile is None and atac_signal is None:
        return 0.75

    lo = max(0, position)
    if nucleosome_profile is not None:
        hi = min(len(nucleosome_profile.accessibility), position + spacer_len)
        acc = float(np.mean(nucleosome_profile.accessibility[lo:hi])) if hi > lo else 0.5
        nuc_occ = 1.0 - acc
    else:
        acc = 0.5
        nuc_occ = 0.5

    if atac_signal is not None and len(atac_signal) > 0:
        hi_a = min(len(atac_signal), position + spacer_len)
        p95 = max(1e-6, float(np.quantile(atac_signal, 0.95)))
        local_atac = float(np.mean(atac_signal[lo:hi_a])) if hi_a > lo else 0.0
        atac_norm = float(np.clip(np.log1p(local_atac) / np.log1p(p95), 0.0, 1.0))
    else:
        atac_norm = acc

    mod = modality.lower()
    if mod in ("crispri", "crisproff"):
        # Strong Horlbeck nucleosome barrier: high nucleosome occupancy suppresses dCas9 engagement
        barrier = float(np.exp(-1.65 * (nuc_occ ** 1.4)))
        return float(np.clip(0.55 * barrier + 0.45 * atac_norm, 0.05, 1.0))
    if mod == "crispra":
        # CRISPRa works best in accessible or mildly poised upstream chromatin
        barrier = float(np.exp(-0.95 * (nuc_occ ** 1.3)))
        return float(np.clip(0.60 * barrier + 0.40 * atac_norm, 0.08, 1.0))
    # crispron must engage silenced heterochromatin so it has milder baseline chromatin penalty
    barrier = float(np.exp(-0.75 * (nuc_occ ** 1.2)))
    return float(np.clip(0.65 * barrier + 0.35 * atac_norm, 0.12, 1.0))


def score_cpg_durability(
    locus: Locus,
    position: int,
    modality: str,
    cpg_methylation: Optional[FloatArray] = None,
    window_bp: int = 300,
) -> float:
    """Compute CpG-density epigenetic heritability (CRISPRoff) or reactivation (CRISPRon) score.

    For ``crisproff``, durable mitotic silencing requires sufficient CpG dinucleotide
    density near the nucleation site (Nuñez et al., Cell 2021) so DNMT3A-3L can
    seed heritable 5mC islands. For ``crispron``, effective TET1 reactivation
    requires preexisting methylated CpGs.
    """
    lo = max(0, position - window_bp)
    hi = min(locus.length, position + window_bp)
    sub = locus.sequence[lo:hi]
    if len(sub) < 20:
        return 0.5
    cpg_count = sum(1 for i in range(len(sub) - 1) if sub[i : i + 2] == "CG")
    cpg_density = cpg_count / (len(sub) / 100.0)  # CpGs per 100 bp
    in_cgi = any(cgi.interval.start <= position < cgi.interval.end for cgi in locus.cpg_islands)

    mod = modality.lower()
    if mod == "crisproff":
        # Sigmoid saturation around 4.5 CpGs / 100 bp + CGI membership bonus
        sig = float(1.0 / (1.0 + np.exp(-0.9 * (cpg_density - 3.5))))
        return float(np.clip(0.80 * sig + (0.20 if in_cgi else 0.0), 0.05, 1.0))
    if mod == "crispron":
        if cpg_methylation is not None and len(cpg_methylation) >= hi:
            mean_m = float(np.mean(cpg_methylation[lo:hi]))
        else:
            mean_m = 0.70 if in_cgi else 0.30
        density_term = float(1.0 / (1.0 + np.exp(-0.8 * (cpg_density - 2.5))))
        return float(np.clip(0.50 * density_term + 0.50 * mean_m, 0.05, 1.0))
    # For standard CRISPRi/CRISPRa, CpG density is neutral/weakly supportive
    return float(np.clip(0.70 + 0.15 * (1.0 if in_cgi else 0.0), 0.5, 1.0))


def enumerate_pam_spacers(
    sequence: str,
    window_start: int,
    window_end: int,
    spacer_length: int = 20,
    allow_nag: bool = False,
) -> List[Tuple[int, str, str, str]]:
    """Enumerate all canonical SpCas9 NGG (and optionally NAG) spacers in a window.

    Returns:
        List of ``(genomic_start_pos, strand, spacer_5to3, pam_5to3)`` tuples.
    """
    n = len(sequence)
    lo = max(0, window_start)
    hi = min(n, window_end)
    seq_u = sequence.upper()
    valid_pams = {"GG", "AG"} if allow_nag else {"GG"}
    candidates: List[Tuple[int, str, str, str]] = []

    # '+' strand: [pos .. pos+spacer_length) spacer followed by [pos+spacer_length .. pos+spacer_length+3) PAM
    for pos in range(lo, max(lo, hi - spacer_length - 2)):
        pam = seq_u[pos + spacer_length : pos + spacer_length + 3]
        if len(pam) == 3 and pam[1:] in valid_pams:
            spacer = seq_u[pos : pos + spacer_length]
            if set(spacer) <= {"A", "C", "G", "T"}:
                candidates.append((pos, "+", spacer, pam))

    # '-' strand: PAM is CCN at [pos .. pos+3), spacer is revcomp of [pos+3 .. pos+3+spacer_length)
    valid_rev = {"CC", "CT"} if allow_nag else {"CC"}
    for pos in range(lo, max(lo, hi - spacer_length - 2)):
        rev_pam_region = seq_u[pos : pos + 3]
        if len(rev_pam_region) == 3 and rev_pam_region[:2] in valid_rev:
            raw_spacer = seq_u[pos + 3 : pos + 3 + spacer_length]
            if set(raw_spacer) <= {"A", "C", "G", "T"}:
                spacer = reverse_complement(raw_spacer)
                pam = reverse_complement(rev_pam_region)
                candidates.append((pos + 3, "-", spacer, pam))

    return candidates


def design_guides_for_element(
    locus: Locus,
    element: RegulatoryElement,
    modality: str = "crispri",
    nucleosome_profile: Optional[NucleosomeProfile] = None,
    atac_signal: Optional[FloatArray] = None,
    cpg_methylation: Optional[FloatArray] = None,
    offtarget_scorer: Optional[object] = None,
    top_k: int = 12,
    allow_nag: bool = False,
) -> List[GuideCandidate]:
    """Design and rank chromatin-aware epigenetic CRISPR guides for a regulatory element.

    Args:
        locus: Chromosomal ``Locus``.
        element: Target ``RegulatoryElement`` (promoter or enhancer).
        modality: One of ``'crispri'``, ``'crispra'``, ``'crisproff'``, ``'crispron'``.
        nucleosome_profile: Optional equilibrium nucleosome profile for barrier gating.
        atac_signal: Optional ATAC-seq shifted cut track for accessibility gating.
        cpg_methylation: Optional per-bp methylation track in [0, 1].
        offtarget_scorer: Optional ``OffTargetIndex`` providing genome-wide specificity.
        top_k: Maximum top-ranked guides to return.
        allow_nag: Whether to include lower-efficiency NAG PAM sites.

    Returns:
        Sorted list of ``GuideCandidate`` ranked descending by ``composite_score``.
    """
    mod = modality.lower()
    if mod not in VALID_MODALITIES:
        raise ValueError(f"Unsupported modality {modality!r}")

    if element.kind == "promoter" and element.tss is not None:
        anchor = element.tss
        if mod == "crispra":
            win_lo, win_hi = max(0, anchor - 450), min(locus.length, anchor - 20)
        elif mod == "crisproff":
            win_lo, win_hi = max(0, anchor - 320), min(locus.length, anchor + 400)
        elif mod == "crispron":
            win_lo, win_hi = max(0, anchor - 380), min(locus.length, anchor + 180)
        else:
            win_lo, win_hi = max(0, anchor - 80), min(locus.length, anchor + 320)
    else:
        anchor = element.interval.midpoint
        win_lo = max(0, element.interval.start - 40)
        win_hi = min(locus.length, element.interval.end + 40)

    raw_cands = enumerate_pam_spacers(locus.sequence, win_lo, win_hi, allow_nag=allow_nag)
    gene_strand = element.interval.strand if element.interval.strand in ("+", "-") else "+"

    results: List[GuideCandidate] = []
    for idx, (pos, strand, spacer, pam) in enumerate(raw_cands, start=1):
        center = pos + 10
        if element.kind == "promoter" and element.tss is not None:
            tss_dist = (center - element.tss) if gene_strand == "+" else (element.tss - center)
            elem_dist = 0
        else:
            tss_dist = center - anchor
            elem_dist = center - element.interval.midpoint

        seq_score, dg_hyb, fold_pen = score_spacer_sequence(spacer, pam=pam)
        pos_score = score_positional_activity(
            tss_distance=tss_dist,
            modality=mod,
            strand=strand,
            gene_strand=gene_strand,
            element_kind=element.kind,
            element_center_distance=elem_dist,
        )
        chrom_score = score_chromatin_gating(
            position=pos,
            spacer_len=len(spacer),
            modality=mod,
            nucleosome_profile=nucleosome_profile,
            atac_signal=atac_signal,
        )
        cpg_score = score_cpg_durability(
            locus=locus,
            position=pos,
            modality=mod,
            cpg_methylation=cpg_methylation,
        )

        # Modality-specific on-target weighting
        if mod in ("crisproff", "crispron"):
            on_target = (
                0.30 * seq_score
                + 0.25 * pos_score
                + 0.20 * chrom_score
                + 0.25 * cpg_score
            )
        else:
            on_target = (
                0.34 * seq_score
                + 0.34 * pos_score
                + 0.27 * chrom_score
                + 0.05 * cpg_score
            )

        # Off-target specificity evaluation (optional index)
        mit_spec = 100.0
        cfd_spec = 100.0
        cw_spec = 100.0
        ot_hits: Tuple[OffTargetHit, ...] = ()
        ot_count = 0
        if offtarget_scorer is not None and hasattr(offtarget_scorer, "evaluate_guide"):
            mit_spec, cfd_spec, cw_spec, hits_list = offtarget_scorer.evaluate_guide(
                spacer=spacer,
                on_target_pos=pos,
                on_target_strand=strand,
            )
            ot_count = len(hits_list)
            ot_hits = tuple(hits_list[:5])

        # Composite score merges on-target efficacy with chromatin-weighted specificity
        spec_factor = float(np.clip(cw_spec / 100.0, 0.05, 1.0))
        composite = float(np.clip(0.68 * on_target + 0.32 * spec_factor, 0.0, 1.0))

        results.append(
            GuideCandidate(
                guide_id=f"{element.element_id}_{mod.upper()}_{idx:03d}",
                modality=mod,
                spacer=spacer,
                pam=pam,
                position=pos,
                strand=strand,
                target_element=element.element_id,
                tss_distance=int(tss_dist),
                gc_content=gc_content(spacer),
                delta_g_hybrid=dg_hyb,
                self_fold_penalty=fold_pen,
                sequence_score=seq_score,
                position_score=pos_score,
                chromatin_score=chrom_score,
                cpg_durability_score=cpg_score,
                on_target_score=float(np.clip(on_target, 0.0, 1.0)),
                mit_specificity=mit_spec,
                cfd_specificity=cfd_spec,
                chromatin_weighted_specificity=cw_spec,
                composite_score=composite,
                off_target_count=ot_count,
                top_off_targets=ot_hits,
            )
        )

    results.sort(key=lambda g: (-g.composite_score, -g.on_target_score, g.position))
    return results[:top_k] if top_k > 0 else results
