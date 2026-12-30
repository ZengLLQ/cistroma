"""Biophysical paired-end ATAC-seq simulator and MACS2-style local-Poisson peak caller.

Models Tn5 dimeric transposase cleavage with:
- Nucleosome accessibility gating (from statistical-mechanical linker probability),
- Sequence-specific 9 bp Tn5 dimeric insertion bias matrix (Goryshin-Reznikoff / Buenrostro),
- Steric protection shadows at bound transcription factor footprints,
- Canonical paired-end fragment-length mixture (NFR <100 bp + mono/di/tri-nucleosome ladder),
- +4 bp (forward) / -5 bp (reverse) Tn5 stagger shift correction, and
- Dynamic local-lambda Poisson peak calling (1 kb & 5 kb background scales) with
  Benjamini-Hochberg FDR q-values, summit refinement, FRiP, and TSS enrichment QC.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.stats import poisson

from .genome import encode_sequence
from .models import ATACDataset, FloatArray, GenomicInterval, Locus, NucleosomeProfile, Peak


# Empirical 9 bp palindromic Tn5 dimeric insertion sequence preference matrix
# Rows: positions -4..+4 relative to cut center; Cols: A, C, G, T probabilities.
TN5_DIMER_PFM: FloatArray = np.array(
    [
        [0.14, 0.21, 0.45, 0.20],  # -4 (G-enriched)
        [0.34, 0.16, 0.18, 0.32],  # -3 (A/T)
        [0.24, 0.28, 0.24, 0.24],  # -2
        [0.22, 0.30, 0.23, 0.25],  # -1
        [0.31, 0.19, 0.19, 0.31],  # 0 (center A/T)
        [0.25, 0.23, 0.30, 0.22],  # +1
        [0.24, 0.24, 0.28, 0.24],  # +2
        [0.32, 0.18, 0.16, 0.34],  # +3 (A/T)
        [0.20, 0.45, 0.21, 0.14],  # +4 (C-enriched, palindromic to -4 G)
    ],
    dtype=np.float64,
)


def compute_tn5_sequence_bias(sequence: str, pfm: Optional[FloatArray] = None) -> FloatArray:
    """Compute per-base-pair relative Tn5 transposase sequence insertion preference.

    Evaluates the 9 bp dimeric Tn5 likelihood ratio ``prod_k P(k, b_{i+k}) / 0.25^9``
    tempered by an exponent (0.45) to match empirical naked-DNA ATAC-seq bias
    variance, then normalizes to mean 1.0 across the sequence.
    """
    encoded = encode_sequence(sequence)
    n = len(encoded)
    mat = TN5_DIMER_PFM if pfm is None else np.asarray(pfm, dtype=np.float64)
    w = mat.shape[0]
    half = w // 2
    log_ratio = np.log(np.clip(mat, 1e-6, 1.0) / 0.25)

    log_bias = np.zeros(n, dtype=np.float64)
    if n >= w:
        for offset in range(w):
            log_bias[half : n - (w - 1 - half)] += log_ratio[
                offset, encoded[offset : n - (w - 1 - offset)]
            ]
    bias = np.exp(0.45 * log_bias)
    mean_b = float(np.mean(bias))
    return (bias / mean_b if mean_b > 0.0 else np.ones(n, dtype=np.float64)).astype(np.float64)


def benjamini_hochberg(p_values: FloatArray) -> FloatArray:
    """Compute Benjamini-Hochberg FDR-adjusted q-values preserving input order."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.zeros(0, dtype=np.float64)
    order = np.argsort(p)
    sorted_p = p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    q_sorted = sorted_p * (float(m) / ranks)
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    q = np.empty(m, dtype=np.float64)
    q[order] = q_sorted
    return q


def _build_footprint_protection_mask(
    length: int,
    bound_intervals: Sequence[Tuple[int, int, float]],
) -> FloatArray:
    """Construct steric cleavage attenuation mask in (0, 1] from bound TF sites."""
    mask = np.ones(length, dtype=np.float64)
    for start, end, occupancy in bound_intervals:
        lo = max(0, start)
        hi = min(length, end)
        if lo >= hi:
            continue
        occ = float(np.clip(occupancy, 0.0, 0.95))
        # Sharp steric protection over TF core + modest flanking shoulder boost
        mask[lo:hi] *= 1.0 - 0.85 * occ
        flank_l0 = max(0, lo - 18)
        flank_r1 = min(length, hi + 18)
        mask[flank_l0:lo] *= 1.0 + 0.35 * occ
        mask[hi:flank_r1] *= 1.0 + 0.35 * occ
    return mask


def simulate_atac_seq(
    locus: Locus,
    nucleosome_profile: NucleosomeProfile,
    n_fragments: int = 18000,
    seed: int = 42,
    bound_tf_sites: Optional[Sequence[Tuple[int, int, float]]] = None,
    background_rate: float = 0.04,
) -> ATACDataset:
    """Simulate paired-end ATAC-seq transposition cuts and fragment coverage.

    Combines linker accessibility ``A(x) = 1 - O(x)`` with regulatory chromatin
    openness, 9 bp Tn5 insertion sequence bias, steric TF footprint protection,
    and canonical multi-modal nucleosomal fragment lengths (NFR + 1N + 2N + 3N).
    Applies the physical +4 bp / -5 bp Tn5 dimeric stagger during fragment creation
    so strand-shifted cuts recover the true cleavage profile.

    Args:
        locus: Annotated chromosomal ``Locus``.
        nucleosome_profile: Equilibrium nucleosome occupancy profile.
        n_fragments: Number of paired-end ATAC-seq fragments to simulate.
        seed: Random generator seed.
        bound_tf_sites: Optional list of ``(start, end, occupancy)`` tuples for
            sterically bound TFs that create cleavage footprints.
        background_rate: Baseline closed-chromatin transposition floor.

    Returns:
        ``ATACDataset`` with raw/shifted cuts, fragment coverage, length ladder, and QC.
    """
    rng = np.random.default_rng(seed)
    n = locus.length
    tn5_bias = compute_tn5_sequence_bias(locus.sequence)

    # Regulatory openness enhancement at active promoters, enhancers, and insulators
    reg_boost = np.ones(n, dtype=np.float64)
    coords = np.arange(n, dtype=np.float64)
    for elem in locus.elements:
        center = (
            float(elem.tss - 30)
            if (elem.kind == "promoter" and elem.tss is not None)
            else float(elem.interval.midpoint)
        )
        width = 160.0 if elem.kind == "promoter" else (140.0 if elem.kind == "enhancer" else 75.0)
        gain = 14.0 * elem.activity if elem.kind != "insulator" else 8.5 * elem.activity
        reg_boost += gain * np.exp(-0.5 * ((coords - center) / width) ** 2)

    # Build TF steric protection mask (default to planted motifs if not supplied)
    if bound_tf_sites is None:
        tf_intervals = [(pos, pos + 10, 0.80) for _, pos, _ in locus.planted_motifs]
    else:
        tf_intervals = list(bound_tf_sites)
    fp_mask = _build_footprint_protection_mask(n, tf_intervals)

    # True transposition cleavage propensity per base pair
    propensity = (background_rate + (nucleosome_profile.accessibility ** 1.8) * reg_boost) * tn5_bias * fp_mask
    propensity = np.clip(propensity, 1e-9, None)
    probs = propensity / float(np.sum(propensity))

    # Sample fragment lengths from realistic 4-component ATAC-seq ladder:
    # 52% NFR (~62 bp), 32% mono-nucleosome (~195 bp), 12% di-nuc (~385 bp), 4% tri-nuc (~575 bp)
    comp = rng.choice(4, size=n_fragments, p=[0.52, 0.32, 0.12, 0.04])
    frag_lengths = np.empty(n_fragments, dtype=np.int64)
    means = (62.0, 196.0, 385.0, 575.0)
    stds = (18.0, 22.0, 28.0, 34.0)
    for k in range(4):
        idx_k = np.flatnonzero(comp == k)
        if len(idx_k) > 0:
            sampled = rng.normal(means[k], stds[k], size=len(idx_k))
            frag_lengths[idx_k] = np.clip(np.round(sampled), 30, min(900, n - 20)).astype(np.int64)

    # Sample left transposition events from cleavage propensity
    cut_left = rng.choice(n, size=n_fragments, p=probs)
    cut_right = np.clip(cut_left + frag_lengths, 0, n - 1)
    actual_lengths = np.maximum(1, cut_right - cut_left)

    # Raw mapped 5' read ends have -4 bp (fwd) and +5 bp (rev) offset relative to true Tn5 center
    raw_fwd = np.clip(cut_left - 4, 0, n - 1)
    raw_rev = np.clip(cut_right + 5, 0, n - 1)

    cuts_raw = np.zeros(n, dtype=np.float64)
    np.add.at(cuts_raw, raw_fwd, 1.0)
    np.add.at(cuts_raw, raw_rev, 1.0)

    # Strand-shifted (+4 / -5) cut sites recover exact Tn5 centers
    cuts_shifted = np.zeros(n, dtype=np.float64)
    np.add.at(cuts_shifted, np.clip(raw_fwd + 4, 0, n - 1), 1.0)
    np.add.at(cuts_shifted, np.clip(raw_rev - 5, 0, n - 1), 1.0)

    # Fragment pileup via difference array in O(L + F)
    cov_diff = np.zeros(n + 1, dtype=np.float64)
    np.add.at(cov_diff, cut_left, 1.0)
    np.add.at(cov_diff, cut_right, -1.0)
    fragment_coverage = np.cumsum(cov_diff[:-1])

    # QC metrics: NFR fraction, mono-nucleosome fraction, and TSS enrichment
    nfr_frac = float(np.mean(actual_lengths < 100))
    mono_frac = float(np.mean((actual_lengths >= 150) & (actual_lengths <= 260)))

    tss_list = [e.tss for e in locus.promoters() if e.tss is not None]
    if tss_list:
        tss_vals: List[float] = []
        flank_vals: List[float] = []
        for tss in tss_list:
            lo_c, hi_c = max(0, tss - 100), min(n, tss + 100)
            tss_vals.append(float(np.mean(cuts_shifted[lo_c:hi_c])))
            flank_l = cuts_shifted[max(0, tss - 1200) : max(1, tss - 900)]
            flank_r = cuts_shifted[min(n - 1, tss + 900) : min(n, tss + 1200)]
            flank_pool = np.concatenate([flank_l, flank_r]) if (len(flank_l) + len(flank_r)) > 0 else cuts_shifted
            flank_vals.append(max(1e-6, float(np.mean(flank_pool))))
        tss_enrichment = float(np.mean(tss_vals) / max(1e-6, float(np.mean(flank_vals))))
    else:
        tss_enrichment = 1.0

    return ATACDataset(
        cuts_raw=cuts_raw,
        cuts_shifted=cuts_shifted,
        fragment_coverage=fragment_coverage,
        fragment_lengths=actual_lengths,
        nfr_fraction=nfr_frac,
        mono_nuc_fraction=mono_frac,
        tss_enrichment=tss_enrichment,
        total_fragments=n_fragments,
    )


def _moving_mean(arr: FloatArray, window: int) -> FloatArray:
    """Fast O(L) centered sliding-window mean via cumulative sums."""
    n = len(arr)
    w = max(1, min(window, n))
    half_l = w // 2
    half_r = w - half_l
    padded = np.pad(arr, (half_l, half_r), mode="edge")
    cs = np.concatenate(([0.0], np.cumsum(padded)))
    return np.asarray((cs[w : w + n] - cs[:n]) / float(w), dtype=np.float64)


def call_atac_peaks(
    atac: ATACDataset,
    chrom: str = "chr8",
    smooth_window: int = 120,
    local_small_window: int = 1000,
    local_large_window: int = 5000,
    q_threshold: float = 0.01,
    min_peak_width: int = 80,
    merge_distance: int = 120,
) -> List[Peak]:
    """Call open-chromatin ATAC-seq peaks via MACS2-style local-lambda Poisson model.

    For each base pair ``x``, computes smoothed signal count ``k(x)`` over
    ``smooth_window`` and dynamic local background expectation:
        ``lambda_local(x) = max(lambda_global, lambda_1kb(x), lambda_5kb(x))``
    evaluating exact upper-tail Poisson survival probabilities ``P(K >= k | lambda_local)``,
    Benjamini-Hochberg FDR q-values, contiguous peak merging, and summit calling.
    """
    cuts = np.asarray(atac.cuts_shifted, dtype=np.float64)
    n = len(cuts)
    if n == 0:
        return []

    # Windowed cut counts (integer-scale Poisson counts over smooth_window)
    w = max(20, min(smooth_window, n))
    obs_rate = _moving_mean(cuts, w)
    obs_counts = np.round(obs_rate * float(w))

    bg_global = max(1e-4, float(np.mean(cuts)))
    lam_1k = _moving_mean(cuts, min(local_small_window, n))
    lam_5k = _moving_mean(cuts, min(local_large_window, n))
    # Cap local lambda so genuine wide enhancers don't completely mask themselves
    local_rate = np.maximum(bg_global, np.minimum(np.maximum(lam_1k, lam_5k), 2.5 * bg_global))
    local_lambda = np.maximum(1e-4, local_rate * float(w))

    p_vals = poisson.sf(np.maximum(0.0, obs_counts - 1.0), local_lambda)
    p_vals = np.clip(p_vals, 1e-300, 1.0)
    q_vals = benjamini_hochberg(p_vals)

    sig_mask = q_vals <= q_threshold
    if not np.any(sig_mask):
        return []

    # Segment contiguous significant regions
    raw_regions: List[Tuple[int, int]] = []
    in_seg = False
    seg_start = 0
    for i, flag in enumerate(sig_mask):
        if flag and not in_seg:
            seg_start = i
            in_seg = True
        elif not flag and in_seg:
            raw_regions.append((seg_start, i))
            in_seg = False
    if in_seg:
        raw_regions.append((seg_start, n))

    # Merge nearby regions within merge_distance
    merged: List[Tuple[int, int]] = []
    for start, end in raw_regions:
        if merged and start - merged[-1][1] <= merge_distance:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    peaks: List[Peak] = []
    peak_idx = 0
    for start, end in merged:
        if end - start < min_peak_width:
            continue
        peak_idx += 1
        seg_obs = obs_counts[start:end]
        rel_summit = int(np.argmax(seg_obs))
        summit = start + rel_summit
        summit_height = float(obs_counts[summit])
        summit_lam = float(local_lambda[summit])
        fold_enr = summit_height / max(1e-6, summit_lam)
        neg_log10_p = float(-np.log10(max(1e-300, float(p_vals[summit]))))
        neg_log10_q = float(-np.log10(max(1e-300, float(q_vals[summit]))))

        peaks.append(
            Peak(
                interval=GenomicInterval(
                    chrom=chrom,
                    start=start,
                    end=end,
                    name=f"PEAK_{peak_idx}",
                    strand=".",
                    score=round(neg_log10_q, 3),
                ),
                summit=summit,
                summit_height=summit_height,
                fold_enrichment=fold_enr,
                neg_log10_p=neg_log10_p,
                neg_log10_q=neg_log10_q,
                local_lambda=summit_lam,
            )
        )
    return peaks


def compute_atac_qc(atac: ATACDataset, peaks: Sequence[Peak]) -> Dict[str, float]:
    """Compute standard ENCODE-style ATAC-seq quality control summary metrics."""
    n = len(atac.cuts_shifted)
    in_peak = np.zeros(n, dtype=bool)
    for pk in peaks:
        in_peak[pk.interval.start : pk.interval.end] = True
    total_cuts = float(np.sum(atac.cuts_shifted))
    frip = float(np.sum(atac.cuts_shifted[in_peak]) / max(1.0, total_cuts))
    peak_bp = float(np.sum(in_peak))
    return {
        "total_fragments": float(atac.total_fragments),
        "nfr_fraction": atac.nfr_fraction,
        "mono_nucleosome_fraction": atac.mono_nuc_fraction,
        "tss_enrichment": atac.tss_enrichment,
        "n_peaks": float(len(peaks)),
        "frip": frip,
        "open_chromatin_fraction": peak_bp / max(1.0, float(n)),
    }
