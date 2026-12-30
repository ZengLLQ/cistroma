"""Transcription factor PWM thermodynamics, exact p-values, cooperativity, and ZOOPS EM.

Implements:
1. Exact discrete PWM score probability mass function (PMF) dynamic programming
   for analytical p-value lookup without Monte Carlo variance,
2. Methylation-sensitive Berg-von Hippel binding free-energy evaluation,
3. Cooperative Hill-Ising & nucleosome-coupled equilibrium TF occupancy solver
   for closely spaced cis-regulatory motif clusters, and
4. MEME-style Zero-Or-One-Occurrence-Per-Sequence (ZOOPS) Expectation-Maximization
   de novo motif discovery + Tomtom-style Pearson PWM alignment against known TFs.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from .genome import (
    INT_TO_BASE,
    build_pwm_from_pfm,
    encode_sequence,
    reverse_complement,
)
from .models import FloatArray, Locus, MotifHit, NucleosomeProfile, PWM


def exact_pwm_score_distribution(
    pwm: PWM,
    background: Tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25),
    scale: int = 20,
) -> Tuple[FloatArray, FloatArray]:
    """Compute exact discrete PWM log-odds score distribution via DP convolution.

    Discretizes each matrix entry ``round(score * scale)`` and convolves exact
    single-column probability mass functions across all ``W`` motif positions.

    Returns:
        Tuple ``(score_grid, survival_cdf)`` where ``survival_cdf[i] = P(S >= score_grid[i])``
        under the i.i.d. background nucleotide model, satisfying ``sum(pmf) == 1.0``.
    """
    bg = np.asarray(background, dtype=np.float64)
    bg = bg / np.sum(bg)
    int_scores = np.rint(pwm.log_odds * float(scale)).astype(np.int64)
    col_mins = np.min(int_scores, axis=1)
    col_maxs = np.max(int_scores, axis=1)

    total_min = int(np.sum(col_mins))
    total_max = int(np.sum(col_maxs))
    span = total_max - total_min + 1
    pmf = np.zeros(span, dtype=np.float64)
    pmf[0] = 1.0
    cur_max_offset = 0

    for pos in range(pwm.width):
        shifted = int_scores[pos] - col_mins[pos]
        col_span = int(col_maxs[pos] - col_mins[pos])
        next_max = cur_max_offset + col_span
        next_pmf = np.zeros(next_max + 1, dtype=np.float64)
        active = pmf[: cur_max_offset + 1]
        for b in range(4):
            sh = int(shifted[b])
            next_pmf[sh : sh + cur_max_offset + 1] += active * float(bg[b])
        pmf[: next_max + 1] = next_pmf
        cur_max_offset = next_max

    # Normalize tiny floating drift and compute exact upper-tail survival probability
    pmf = pmf / float(np.sum(pmf))
    survival = np.cumsum(pmf[::-1])[::-1]
    survival = np.clip(survival, 0.0, 1.0)
    score_grid = (np.arange(span, dtype=np.float64) + float(total_min)) / float(scale)
    return score_grid, survival


def pwm_score_to_pvalue(
    score: float,
    score_grid: FloatArray,
    survival_cdf: FloatArray,
) -> float:
    """Look up exact upper-tail p-value ``P(S >= score)`` from precomputed DP table."""
    idx = int(np.searchsorted(score_grid, score, side="left"))
    if idx >= len(survival_cdf):
        return float(survival_cdf[-1])
    return float(survival_cdf[idx])


def scan_pwm_hits(
    sequence: str,
    pwm: PWM,
    p_threshold: float = 1e-3,
    cpg_methylation: Optional[FloatArray] = None,
    tf_concentration_nm: float = 25.0,
    accessibility: Optional[FloatArray] = None,
) -> List[MotifHit]:
    """Scan both strands of ``sequence`` for significant TF motif instances.

    Evaluates exact DP p-values, Berg-von Hippel binding free energies with CpG
    methylation affinity shifts, and Fermi-Dirac single-site occupancy gated by
    local chromatin accessibility:

    .. math::
        \\Delta G_{\\text{eff}} = \\Delta G_{\\text{seq}} + s_{\\text{meth}} \\sum_{c \\in \\text{CpG}} m_c,
        \\qquad
        \\theta = \\frac{A(x)([\\text{TF}]/K_d) e^{-\\Delta G_{\\text{eff}}}}
                      {1 + ([\\text{TF}]/K_d) e^{-\\Delta G_{\\text{eff}}}}
    """
    encoded = encode_sequence(sequence)
    n = len(encoded)
    w = pwm.width
    if n < w:
        return []

    score_grid, survival = exact_pwm_score_distribution(pwm)
    # Find minimum log-odds score meeting p_threshold
    valid_idx = np.flatnonzero(survival <= p_threshold)
    min_score = float(score_grid[valid_idx[0]]) if len(valid_idx) > 0 else float(score_grid[-1])

    # Reverse-complement matrices for '-' strand scoring
    rc_idx = np.array([3, 2, 1, 0], dtype=np.int64)
    lo_fwd = pwm.log_odds
    lo_rev = pwm.log_odds[::-1, :][:, rc_idx]
    en_fwd = pwm.energy_matrix
    en_rev = pwm.energy_matrix[::-1, :][:, rc_idx]

    # Vectorized sliding-window scoring across all n - w + 1 positions
    n_win = n - w + 1
    fwd_scores = np.zeros(n_win, dtype=np.float64)
    rev_scores = np.zeros(n_win, dtype=np.float64)
    fwd_energy = np.zeros(n_win, dtype=np.float64)
    rev_energy = np.zeros(n_win, dtype=np.float64)
    for k in range(w):
        col_bases = encoded[k : k + n_win]
        fwd_scores += lo_fwd[k, col_bases]
        rev_scores += lo_rev[k, col_bases]
        fwd_energy += en_fwd[k, col_bases]
        rev_energy += en_rev[k, col_bases]

    meth = np.zeros(n, dtype=np.float64) if cpg_methylation is None else np.asarray(cpg_methylation, dtype=np.float64)
    acc = np.ones(n, dtype=np.float64) if accessibility is None else np.asarray(accessibility, dtype=np.float64)
    conc_ratio = max(1e-6, tf_concentration_nm / max(1e-6, pwm.kd_consensus_nm))

    hits: List[MotifHit] = []
    for strand, scores, energies in (("+", fwd_scores, fwd_energy), ("-", rev_scores, rev_energy)):
        cand_positions = np.flatnonzero(scores >= min_score)
        for pos_i in cand_positions:
            pos = int(pos_i)
            sc = float(scores[pos])
            p_val = pwm_score_to_pvalue(sc, score_grid, survival)
            if p_val > p_threshold:
                continue
            sub_enc = encoded[pos : pos + w]
            # Count CpGs inside motif and sum local methylation level
            cpg_rel = np.flatnonzero((sub_enc[:-1] == 1) & (sub_enc[1:] == 2))
            if len(cpg_rel) > 0:
                site_meth = float(np.mean(meth[pos + cpg_rel]))
                meth_shift = pwm.methyl_sensitivity * float(np.sum(meth[pos + cpg_rel]))
            else:
                site_meth = 0.0
                meth_shift = 0.0

            dg = float(energies[pos]) + meth_shift
            local_acc = float(np.mean(acc[pos : pos + w]))
            boltz = conc_ratio * float(np.exp(np.clip(-dg, -40.0, 40.0)))
            occ = local_acc * (boltz / (1.0 + boltz))
            subseq = sequence[pos : pos + w]
            if strand == "-":
                subseq = reverse_complement(subseq)
            hits.append(
                MotifHit(
                    tf_name=pwm.name,
                    start=pos,
                    end=pos + w,
                    strand=strand,
                    sequence=subseq,
                    log_odds_score=sc,
                    p_value=p_val,
                    delta_g_kt=dg,
                    occupancy=float(np.clip(occ, 0.0, 1.0)),
                    cpg_methylation=site_meth,
                )
            )

    hits.sort(key=lambda h: (h.start, -h.log_odds_score))
    return hits


def solve_cooperative_tf_occupancy(
    hits: Sequence[MotifHit],
    cooperativity_distance_bp: int = 55,
    cooperativity_kt: float = 1.6,
    max_iters: int = 40,
    tol: float = 1e-6,
) -> List[MotifHit]:
    """Refine equilibrium TF occupancies with pairwise cis-regulatory cooperativity.

    Applies damped mean-field Ising / Shea-Ackers fixed-point iteration across
    non-overlapping nearby TF binding sites within ``cooperativity_distance_bp``:

    .. math::
        \\Delta G_i^{\\text{coop}} = \\Delta G_i - \\sum_{j \\ne i} J_{ij} \\theta_j,
        \\qquad
        J_{ij} = J_0 \\exp\\left(-\\frac{|x_i - x_j|}{d_0}\\right)

    Non-overlapping pairs within ``cooperativity_distance_bp`` mutually stabilize
    binding (lowering effective free energy), while sterically overlapping sites
    compete mutually exclusively.
    """
    n = len(hits)
    if n == 0:
        return []

    theta = np.array([h.occupancy for h in hits], dtype=np.float64)
    # Recover base Boltzmann odds factor from initial accessibility-scaled occupancy
    base_odds = np.array([h.occupancy / max(1e-6, 1.0 - h.occupancy) for h in hits], dtype=np.float64)
    centers = np.array([0.5 * (h.start + h.end) for h in hits], dtype=np.float64)

    coop_mat = np.zeros((n, n), dtype=np.float64)
    overlap_mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            ov = (hits[i].start < hits[j].end) and (hits[j].start < hits[i].end)
            if ov:
                overlap_mat[i, j] = 1.0
                overlap_mat[j, i] = 1.0
            else:
                dist = abs(centers[i] - centers[j])
                if dist <= cooperativity_distance_bp:
                    j_val = cooperativity_kt * float(np.exp(-dist / max(10.0, 0.5 * cooperativity_distance_bp)))
                    coop_mat[i, j] = j_val
                    coop_mat[j, i] = j_val

    for _ in range(max_iters):
        coop_boost = np.exp(np.clip(coop_mat @ theta, -10.0, 10.0))
        eff_odds = base_odds * coop_boost
        comp_denom = 1.0 + eff_odds + (overlap_mat @ eff_odds)
        next_theta = eff_odds / np.maximum(1e-9, comp_denom)
        # Damped update guarantees smooth contraction
        updated = 0.65 * next_theta + 0.35 * theta
        if float(np.max(np.abs(updated - theta))) < tol:
            theta = updated
            break
        theta = updated

    refined: List[MotifHit] = []
    for h, new_occ in zip(hits, theta):
        refined.append(
            MotifHit(
                tf_name=h.tf_name,
                start=h.start,
                end=h.end,
                strand=h.strand,
                sequence=h.sequence,
                log_odds_score=h.log_odds_score,
                p_value=h.p_value,
                delta_g_kt=h.delta_g_kt,
                occupancy=float(np.clip(new_occ, 0.0, 1.0)),
                cpg_methylation=h.cpg_methylation,
            )
        )
    return refined


def scan_locus_motifs(
    locus: Locus,
    tf_library: Dict[str, PWM],
    nuc_profile: Optional[NucleosomeProfile] = None,
    cpg_methylation: Optional[FloatArray] = None,
    p_threshold: float = 1e-3,
    apply_cooperativity: bool = True,
) -> List[MotifHit]:
    """Scan an entire locus across all TFs in ``tf_library`` with cooperative coupling."""
    acc = nuc_profile.accessibility if nuc_profile is not None else None
    all_hits: List[MotifHit] = []
    for pwm in tf_library.values():
        all_hits.extend(
            scan_pwm_hits(
                locus.sequence,
                pwm,
                p_threshold=p_threshold,
                cpg_methylation=cpg_methylation,
                accessibility=acc,
            )
        )
    if apply_cooperativity and all_hits:
        all_hits = solve_cooperative_tf_occupancy(all_hits)
    all_hits.sort(key=lambda h: (h.start, -h.occupancy))
    return all_hits


def discover_motif_zoops_em(
    sequences: Sequence[str],
    motif_width: int = 8,
    n_iters: int = 35,
    prior_occurrence: float = 0.75,
    pseudocount: float = 0.25,
    seed: int = 42,
) -> Tuple[PWM, List[float], FloatArray]:
    """Discover a de novo regulatory motif using MEME-style ZOOPS EM.

    Implements the Zero-Or-One-Occurrence-Per-Sequence (ZOOPS) Expectation-Maximization
    model over a collection of open-chromatin peak sequences. Initializes seeds
    from the highest-enrichment k-mer across input sequences, then alternates:
    - E-step: posterior responsibilities ``Z_{i,j} = P(motif starts at j in seq i)``
      and null probability ``Z_{i,0} = P(no motif in seq i)``,
    - M-step: updates the PFM and prior occurrence rate ``gamma``.

    Returns:
        Tuple ``(discovered_pwm, log_likelihood_history, site_posteriors_max)``.
    """
    if not sequences:
        raise ValueError("discover_motif_zoops_em requires at least one sequence")
    encoded_seqs = [encode_sequence(s) for s in sequences if len(s) >= motif_width]
    if not encoded_seqs:
        raise ValueError(f"No input sequences have length >= motif_width ({motif_width})")

    rng = np.random.default_rng(seed)
    all_bases = np.concatenate(encoded_seqs)
    bg = np.bincount(all_bases, minlength=4).astype(np.float64) + 1.0
    bg = bg / float(np.sum(bg))
    log_bg = np.log(bg)

    # Seed selection: find k-mer occurring in the most distinct input sequences
    kmer_seq_counts: Dict[str, int] = {}
    for seq in sequences:
        if len(seq) < motif_width:
            continue
        seen = {seq[j : j + motif_width] for j in range(len(seq) - motif_width + 1)}
        for kmer in seen:
            kmer_seq_counts[kmer] = kmer_seq_counts.get(kmer, 0) + 1

    if kmer_seq_counts:
        top_kmer = max(kmer_seq_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
        seed_enc = encode_sequence(top_kmer)
        pfm = np.full((motif_width, 4), 0.08, dtype=np.float64)
        for pos, b in enumerate(seed_enc):
            pfm[pos, b] = 0.76
    else:
        pfm = rng.dirichlet(np.ones(4), size=motif_width)

    gamma = float(np.clip(prior_occurrence, 0.05, 0.95))
    ll_history: List[float] = []
    max_posteriors = np.zeros(len(encoded_seqs), dtype=np.float64)

    for _ in range(max(1, n_iters)):
        log_pfm = np.log(np.clip(pfm, 1e-9, 1.0))
        counts = np.full((motif_width, 4), pseudocount, dtype=np.float64)
        total_ll = 0.0
        sum_has_motif = 0.0

        for idx, enc in enumerate(encoded_seqs):
            n_pos = len(enc) - motif_width + 1
            bg_total = float(np.sum(log_bg[enc]))

            # Log-likelihood ratio at each candidate position j
            llr = np.zeros(n_pos, dtype=np.float64)
            for k in range(motif_width):
                col = enc[k : k + n_pos]
                llr += log_pfm[k, col] - log_bg[col]

            log_p_sites = np.log(gamma / float(n_pos)) + llr
            log_p_null = np.log(1.0 - gamma)

            max_val = max(float(np.max(log_p_sites)), log_p_null)
            w_sites = np.exp(log_p_sites - max_val)
            w_null = float(np.exp(log_p_null - max_val))
            denom = w_null + float(np.sum(w_sites))

            total_ll += bg_total + max_val + float(np.log(denom))
            z_sites = w_sites / denom
            max_posteriors[idx] = float(np.max(z_sites))
            sum_has_motif += float(np.sum(z_sites))

            for k in range(motif_width):
                col = enc[k : k + n_pos]
                for b in range(4):
                    counts[k, b] += float(np.sum(z_sites[col == b]))

        ll_history.append(total_ll)
        pfm = counts / np.sum(counts, axis=1, keepdims=True)
        gamma = float(np.clip(sum_has_motif / float(len(encoded_seqs)), 0.05, 0.95))
        if len(ll_history) >= 2 and abs(ll_history[-1] - ll_history[-2]) < 1e-5:
            break

    pwm = build_pwm_from_pfm(
        name="DENOVO_EM",
        pfm=pfm,
        family="DE_NOVO",
        background=(float(bg[0]), float(bg[1]), float(bg[2]), float(bg[3])),
        pseudocount=0.01,
    )
    return pwm, ll_history, max_posteriors


def compare_pwms_pearson(query: PWM, target: PWM) -> Tuple[float, int, str]:
    """Compare two PWMs via Tomtom-style sliding maximum mean Pearson correlation.

    Evaluates all ungapped alignments with overlap >= ``min(4, min_width)`` across
    both forward and reverse-complement orientations.

    Returns:
        Tuple ``(best_pearson_r, best_offset, best_strand)``.
    """
    q_mat = query.pfm
    t_fwd = target.pfm
    rc_idx = np.array([3, 2, 1, 0], dtype=np.int64)
    t_rev = target.pfm[::-1, :][:, rc_idx]

    w_q = q_mat.shape[0]
    w_t = t_fwd.shape[0]
    min_ov = min(4, w_q, w_t)

    best_r = -1.0
    best_off = 0
    best_strand = "+"

    for strand, t_mat in (("+", t_fwd), ("-", t_rev)):
        for offset in range(-(w_t - min_ov), w_q - min_ov + 1):
            q_start = max(0, offset)
            t_start = max(0, -offset)
            ov = min(w_q - q_start, w_t - t_start)
            if ov < min_ov:
                continue
            q_sub = q_mat[q_start : q_start + ov].ravel()
            t_sub = t_mat[t_start : t_start + ov].ravel()
            q_c = q_sub - np.mean(q_sub)
            t_c = t_sub - np.mean(t_sub)
            denom = float(np.linalg.norm(q_c) * np.linalg.norm(t_c))
            r_val = float(np.dot(q_c, t_c) / denom) if denom > 1e-12 else 0.0
            if r_val > best_r:
                best_r = r_val
                best_off = offset
                best_strand = strand

    return best_r, best_off, best_strand


def match_motif_against_library(
    query: PWM,
    tf_library: Dict[str, PWM],
) -> List[Tuple[str, float, int, str]]:
    """Rank canonical TF library motifs by Tomtom-style Pearson similarity to ``query``."""
    ranked: List[Tuple[str, float, int, str]] = []
    for name, ref_pwm in tf_library.items():
        r_val, off, strand = compare_pwms_pearson(query, ref_pwm)
        ranked.append((name, r_val, off, strand))
    ranked.sort(key=lambda item: -item[1])
    return ranked


def _consensus_from_pfm(pfm: FloatArray) -> str:
    """Derive consensus DNA string from a PFM array."""
    return "".join(INT_TO_BASE[int(i)] for i in np.argmax(pfm, axis=1))
