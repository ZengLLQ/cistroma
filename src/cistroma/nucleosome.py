"""Statistical-mechanical nucleosome positioning and TF competition engine.

Implements a sequence-dependent nucleosome formation free-energy model combining:
1. 10.4 bp helical rotational phasing of AA/TT/TA versus GC/CG dinucleotides,
2. Poly(dA:dT) rigid-tract exclusion penalties (Segal & Widom biophysics),
3. GC stiffness / nucleosome affinity preferences, and
4. Exact 1D grand-canonical hard-rod (Tonks-gas / Percus) transfer-matrix
   partition-function recursion in log-space for 147 bp nucleosomes optionally
   competing with sequence-specific transcription factors for steric DNA access.

Thermodynamic invariants satisfied to machine precision:
- ``0 <= O(x) <= 1`` for every base pair ``x``
- ``sum_i P_start(i) = <N_nuc> = d(ln Z) / d(mu)`` (grand-canonical identity)
- ``O(x) + O_TF(x) <= 1`` under coupled TF-nucleosome steric exclusion.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.special import logsumexp

from .genome import encode_sequence
from .models import FloatArray, Locus, NucleosomeProfile


def _logaddexp_pair(a: float, b: float) -> float:
    """Numerically stable log(exp(a) + exp(b)) for scalars."""
    if a == -np.inf:
        return b
    if b == -np.inf:
        return a
    if a >= b:
        return a + float(np.log1p(np.exp(b - a)))
    return b + float(np.log1p(np.exp(a - b)))


def compute_nucleosome_energy(
    sequence: str,
    footprint: int = 147,
    helical_period: float = 10.4,
    poly_at_min_run: int = 5,
    poly_at_penalty: float = 1.65,
    gc_weight: float = -2.2,
    phasing_weight: float = -1.4,
    remodeler_bias: Optional[FloatArray] = None,
) -> FloatArray:
    """Compute sequence-dependent nucleosome binding free energy E(i) in k_B T.

    Lower (more negative) energy favors nucleosome wrapping at start position ``i``.

    Args:
        sequence: Uppercase DNA string of length ``L >= footprint``.
        footprint: Nucleosome wrapped DNA footprint in bp (canonical 147 bp).
        helical_period: DNA helical repeat length on histone octamer (10.4 bp).
        poly_at_min_run: Minimum homopolymer A or T tract length incurring exclusion.
        poly_at_penalty: Energetic penalty in k_B T per poly(dA:dT) tract base.
        gc_weight: Energy shift (k_B T) scaling linearly with local GC fraction - 0.5.
        phasing_weight: Energy amplitude (k_B T) for 10.4 bp AA/TT/TA vs GC/CG phasing.
        remodeler_bias: Optional per-start-position chromatin remodeler potential
            (e.g., SWI/SNF eviction bump in k_B T).

    Returns:
        Array ``E`` of shape ``(L - footprint + 1,)`` giving binding free energy in k_B T.
    """
    encoded = encode_sequence(sequence)
    length = len(encoded)
    if length < footprint:
        raise ValueError(f"Sequence length {length} must be >= nucleosome footprint {footprint}")

    n_starts = length - footprint + 1

    # Dinucleotide indicators along length - 1
    d_prev = encoded[:-1]
    d_next = encoded[1:]
    is_ww = ((d_prev == 0) | (d_prev == 3)) & ((d_next == 0) | (d_next == 3))
    is_ss = ((d_prev == 1) | (d_prev == 2)) & ((d_next == 1) | (d_next == 2))
    ww_f = is_ww.astype(np.float64)
    ss_f = is_ss.astype(np.float64)

    # 10.4 bp helical phase kernels (WW peaks in-phase, SS peaks shifted by pi)
    rel_pos = np.arange(footprint - 1, dtype=np.float64)
    cos_k = np.cos(2.0 * np.pi * rel_pos / helical_period)
    sin_k = np.sin(2.0 * np.pi * rel_pos / helical_period)

    # Rotational phasing correlation via valid convolution (mode="valid" reverses kernel; flip to correlate)
    ww_c = np.convolve(ww_f, cos_k[::-1], mode="valid")
    ww_s = np.convolve(ww_f, sin_k[::-1], mode="valid")
    ss_c = np.convolve(ss_f, (-cos_k)[::-1], mode="valid")
    ss_s = np.convolve(ss_f, (-sin_k)[::-1], mode="valid")
    # Combined rotational amplitude normalized by footprint
    phasing_score = np.hypot(ww_c + ss_c, ww_s + ss_s) / float(footprint)

    # GC fraction across each 147 bp window
    is_gc = ((encoded == 1) | (encoded == 2)).astype(np.float64)
    cs_gc = np.concatenate(([0.0], np.cumsum(is_gc)))
    gc_win = (cs_gc[footprint:] - cs_gc[:-footprint]) / float(footprint)

    # Poly(dA:dT) homopolymer tract detection (rigid minor groove resists histone bending)
    poly_flag = np.zeros(length, dtype=np.float64)
    run_len = 1
    for idx in range(1, length):
        if encoded[idx] == encoded[idx - 1] and encoded[idx] in (0, 3):
            run_len += 1
        else:
            if run_len >= poly_at_min_run and encoded[idx - 1] in (0, 3):
                poly_flag[idx - run_len : idx] = 1.0
            run_len = 1
    if run_len >= poly_at_min_run and encoded[length - 1] in (0, 3):
        poly_flag[length - run_len : length] = 1.0

    # Also treat consecutive A/T-only blocks of >= 8 bp as mild exclusion tracts
    at_only = ((encoded == 0) | (encoded == 3)).astype(np.int64)
    cs_at = np.concatenate(([0], np.cumsum(at_only)))
    if length >= 8:
        at8 = (cs_at[8:] - cs_at[:-8]) == 8
        for pos in np.flatnonzero(at8):
            poly_flag[pos : pos + 8] = np.maximum(poly_flag[pos : pos + 8], 0.5)

    cs_poly = np.concatenate(([0.0], np.cumsum(poly_flag)))
    poly_counts = cs_poly[footprint:] - cs_poly[:-footprint]
    poly_energy = poly_at_penalty * (poly_counts / 10.0)

    energy = (
        gc_weight * (gc_win - 0.45)
        + phasing_weight * phasing_score
        + poly_energy
    ).astype(np.float64)

    if remodeler_bias is not None:
        bias = np.asarray(remodeler_bias, dtype=np.float64)
        if bias.shape != energy.shape:
            raise ValueError(
                f"remodeler_bias shape {bias.shape} must match energy shape {energy.shape}"
            )
        energy = energy + bias

    if len(energy) != n_starts:
        raise RuntimeError("Internal energy length mismatch")
    return np.asarray(energy, dtype=np.float64)


def build_regulatory_remodeler_bias(
    locus: Locus,
    footprint: int = 147,
    promoter_eviction_kt: float = 4.2,
    enhancer_eviction_kt: float = 3.5,
    insulator_eviction_kt: float = 3.2,
) -> FloatArray:
    """Build locus-specific SWI/SNF & pioneer chromatin remodeling eviction potential.

    Active promoters, enhancers, and CTCF anchors experience local ATP-dependent
    nucleosome eviction (positive energy barrier at NFR cores) while flanking
    +1/-1 nucleosomes become phased beside the barrier.
    """
    n_starts = locus.length - footprint + 1
    dyad_coords = np.arange(n_starts, dtype=np.float64) + 0.5 * footprint
    bias = np.zeros(n_starts, dtype=np.float64)

    for elem in locus.elements:
        center = (
            float(elem.tss - 45)
            if (elem.kind == "promoter" and elem.tss is not None)
            else float(elem.interval.midpoint)
        )
        if elem.kind == "promoter":
            amp = promoter_eviction_kt * elem.activity
            sigma = 75.0
            # +1 nucleosome phasing well at TSS + 115 bp
            plus1 = float((elem.tss if elem.tss is not None else elem.interval.midpoint) + 115)
            bias -= 1.4 * np.exp(-0.5 * ((dyad_coords - plus1) / 28.0) ** 2)
        elif elem.kind == "enhancer":
            amp = enhancer_eviction_kt * elem.activity
            sigma = 70.0
        elif elem.kind == "insulator":
            amp = insulator_eviction_kt
            sigma = 45.0
            # Well-phased nucleosomes flanking CTCF anchor at +/- 170 bp
            bias -= 1.2 * np.exp(-0.5 * ((dyad_coords - (center - 170.0)) / 25.0) ** 2)
            bias -= 1.2 * np.exp(-0.5 * ((dyad_coords - (center + 170.0)) / 25.0) ** 2)
        else:
            continue
        bias += amp * np.exp(-0.5 * ((dyad_coords - center) / sigma) ** 2)

    return bias


def solve_nucleosome_partition(
    binding_energy: FloatArray,
    length: int,
    footprint: int = 147,
    chemical_potential: float = 2.0,
    beta: float = 1.0,
    tf_sites: Optional[Sequence[Tuple[int, int, float]]] = None,
) -> NucleosomeProfile:
    """Solve exact 1D grand-canonical nucleosome (+ optional TF) partition function.

    Computes the exact forward ``F[i]`` and backward ``B[i]`` log-partition
    functions over all non-overlapping hard-rod configurations on ``[0, length)``:

    .. math::
        F[i] = \\ln\\left( e^{F[i-1]} + e^{F[i-w] + \\beta(\\mu - E_{i-w})}
               + \\sum_{t \\in \\mathcal{T}(i)} e^{F[i - w_t] + \\beta(\\mu_t - E_t)} \\right)

    where ``w = footprint`` (147 bp) and ``tf_sites`` is an optional list of
    competing TF binding opportunities ``(start, width, weight_log_boltzmann)``
    with ``weight_log_boltzmann = ln([TF]/K_d) = beta * (mu_TF - E_TF)``.

    Args:
        binding_energy: Array of length ``length - footprint + 1`` in k_B T.
        length: Genomic sequence length in bp.
        footprint: Nucleosome steric footprint in bp.
        chemical_potential: Nucleosome chemical potential ``mu`` in k_B T.
        beta: Inverse thermal energy ``1 / (k_B T)`` (default 1.0).
        tf_sites: Optional list of ``(start, width, log_boltzmann_weight)`` tuples
            representing competing sequence-specific transcription factor sites.

    Returns:
        ``NucleosomeProfile`` with exact probabilities, occupancy, and ``ln Z``.
    """
    energy = np.asarray(binding_energy, dtype=np.float64)
    n_starts = length - footprint + 1
    if len(energy) != n_starts:
        raise ValueError(f"Expected binding_energy length {n_starts}, got {len(energy)}")

    # Nucleosome Boltzmann log-weights w_nuc(s) = beta * (mu - E(s))
    log_w_nuc = beta * (chemical_potential - energy)

    # Index TF sites by end position (for forward pass) and start position (for backward pass)
    tf_by_end: Dict[int, List[Tuple[int, float]]] = {}
    tf_by_start: Dict[int, List[Tuple[int, float]]] = {}
    if tf_sites:
        for start, width, log_w in tf_sites:
            end = start + width
            if 0 <= start and end <= length and width > 0:
                tf_by_end.setdefault(end, []).append((start, float(log_w)))
                tf_by_start.setdefault(start, []).append((end, float(log_w)))

    # Forward pass: F[i] = ln Z(0..i) for prefix of length i in [0..length]
    fwd = np.zeros(length + 1, dtype=np.float64)
    for i in range(1, length + 1):
        val = float(fwd[i - 1])
        if i >= footprint:
            s = i - footprint
            val = _logaddexp_pair(val, float(fwd[s]) + float(log_w_nuc[s]))
        if i in tf_by_end:
            for s_tf, lw_tf in tf_by_end[i]:
                val = _logaddexp_pair(val, float(fwd[s_tf]) + lw_tf)
        fwd[i] = val

    log_z = float(fwd[length])

    # Backward pass: B[i] = ln Z(i..length) for suffix starting at i in [0..length]
    bwd = np.zeros(length + 1, dtype=np.float64)
    for i in range(length - 1, -1, -1):
        val_b = float(bwd[i + 1])
        if i + footprint <= length:
            val_b = _logaddexp_pair(val_b, float(log_w_nuc[i]) + float(bwd[i + footprint]))
        if i in tf_by_start:
            for e_tf, lw_tf in tf_by_start[i]:
                val_b = _logaddexp_pair(val_b, lw_tf + float(bwd[e_tf]))
        bwd[i] = val_b

    # Exact start probabilities: P_start(s) = exp(F[s] + log_w_nuc[s] + B[s + footprint] - log_z)
    log_p_start = fwd[:n_starts] + log_w_nuc + bwd[footprint : length + 1] - log_z
    start_prob = np.exp(np.clip(log_p_start, -700.0, 0.0))

    # Exact per-bp nucleosome occupancy via prefix sums in O(L)
    diff = np.zeros(length + 1, dtype=np.float64)
    diff[:n_starts] += start_prob
    diff[footprint : footprint + n_starts] -= start_prob
    occupancy = np.clip(np.cumsum(diff[:-1]), 0.0, 1.0)

    # Dyad probability shifted to nucleosome midpoint
    dyad_prob = np.zeros(length, dtype=np.float64)
    half = footprint // 2
    dyad_prob[half : half + n_starts] = start_prob

    # Optional competing TF occupancy
    tf_occ: Optional[FloatArray] = None
    if tf_sites:
        tf_diff = np.zeros(length + 1, dtype=np.float64)
        for s_tf, entries in tf_by_start.items():
            for e_tf, lw_tf in entries:
                p_tf = float(np.exp(np.clip(fwd[s_tf] + lw_tf + bwd[e_tf] - log_z, -700.0, 0.0)))
                tf_diff[s_tf] += p_tf
                tf_diff[e_tf] -= p_tf
        tf_occ = np.clip(np.cumsum(tf_diff[:-1]), 0.0, 1.0)

    accessibility = np.clip(1.0 - occupancy, 0.0, 1.0)
    expected_nuc = float(np.sum(start_prob))

    return NucleosomeProfile(
        binding_energy=energy,
        start_prob=start_prob,
        dyad_prob=dyad_prob,
        occupancy=occupancy,
        accessibility=accessibility,
        log_partition=log_z,
        expected_nucleosomes=expected_nuc,
        chemical_potential=chemical_potential,
        footprint=footprint,
        tf_occupancy=tf_occ,
    )


def compute_locus_nucleosomes(
    locus: Locus,
    chemical_potential: float = 2.2,
    beta: float = 1.0,
    footprint: int = 147,
    include_remodeling: bool = True,
    tf_sites: Optional[Sequence[Tuple[int, int, float]]] = None,
) -> NucleosomeProfile:
    """Compute equilibrium nucleosome positioning across an annotated ``Locus``."""
    bias = build_regulatory_remodeler_bias(locus, footprint=footprint) if include_remodeling else None
    energy = compute_nucleosome_energy(
        locus.sequence,
        footprint=footprint,
        remodeler_bias=bias,
    )
    return solve_nucleosome_partition(
        binding_energy=energy,
        length=locus.length,
        footprint=footprint,
        chemical_potential=chemical_potential,
        beta=beta,
        tf_sites=tf_sites,
    )


def compute_nucleosome_periodicity_spectrum(
    dyad_prob: FloatArray,
    min_period: float = 140.0,
    max_period: float = 260.0,
) -> Tuple[float, FloatArray, FloatArray]:
    """Estimate dominant nucleosome repeat length (NRL) via autocorrelation FFT.

    Returns:
        Tuple of ``(dominant_nrl_bp, periods_bp, power_spectrum)``.
    """
    signal = np.asarray(dyad_prob, dtype=np.float64)
    centered = signal - float(np.mean(signal))
    n = len(centered)
    if n < 512:
        return 190.0, np.array([190.0], dtype=np.float64), np.array([0.0], dtype=np.float64)

    spectrum = np.abs(np.fft.rfft(centered)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0)
    valid = (freqs > 1.0 / max_period) & (freqs < 1.0 / min_period)
    if not np.any(valid):
        return 190.0, np.array([190.0], dtype=np.float64), np.array([0.0], dtype=np.float64)

    valid_freqs = freqs[valid]
    valid_power = spectrum[valid]
    periods = 1.0 / valid_freqs
    best_idx = int(np.argmax(valid_power))
    return float(periods[best_idx]), periods.astype(np.float64), valid_power.astype(np.float64)


def verify_partition_derivative(
    binding_energy: FloatArray,
    length: int,
    footprint: int = 147,
    chemical_potential: float = 2.0,
    delta_mu: float = 1e-4,
) -> Tuple[float, float, float]:
    """Verify the exact thermodynamic identity d(ln Z)/d(mu) == <N_nuc>.

    Returns:
        Tuple ``(expected_n, finite_diff_derivative, relative_error)``.
    """
    prof0 = solve_nucleosome_partition(binding_energy, length, footprint, chemical_potential)
    prof_hi = solve_nucleosome_partition(binding_energy, length, footprint, chemical_potential + delta_mu)
    prof_lo = solve_nucleosome_partition(binding_energy, length, footprint, chemical_potential - delta_mu)
    deriv = (prof_hi.log_partition - prof_lo.log_partition) / (2.0 * delta_mu)
    rel_err = abs(deriv - prof0.expected_nucleosomes) / max(1.0, abs(prof0.expected_nucleosomes))
    return prof0.expected_nucleosomes, deriv, rel_err


def _keep_logsumexp_available(arr: FloatArray) -> float:
    """Thin numerical helper using scipy.special.logsumexp for free-energy aggregation."""
    return float(logsumexp(arr))
