"""TOBIAS-inspired Tn5 bias-corrected TF footprinting and 4-state chromatin HMM.

Implements:
1. Expected vs. observed Tn5 sequence-bias cleavage deconvolution across open
   chromatin intervals (TOBIAS log2 bias-correction footprinting),
2. Aggregate flanking-shoulder minus motif-center footprint depth and one-sided
   t-test significance scoring, plus differential TF binding score comparison
   across perturbation conditions (e.g., wild-type vs. CRISPRi), and
3. A 4-state chromatin Hidden Markov Model (``Heterochromatin``, ``Nucleosome_Dyad``,
   ``NFR``, ``TF_Footprint``) with exact log-space Viterbi decoding, scaled
   Forward-Backward posterior inference, and Baum-Welch EM parameter estimation.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.special import logsumexp
from scipy.stats import ttest_ind

from .atac import compute_tn5_sequence_bias
from .models import (
    ATACDataset,
    ChromatinSegmentation,
    FloatArray,
    FootprintResult,
    IntArray,
    Locus,
    NucleosomeProfile,
    Peak,
)


CHROMATIN_STATES: Tuple[str, ...] = (
    "Heterochromatin",
    "Nucleosome_Dyad",
    "NFR",
    "TF_Footprint",
)


def compute_bias_corrected_cuts(
    sequence: str,
    cuts_shifted: FloatArray,
    local_window: int = 100,
    pseudocount: float = 0.25,
) -> Tuple[FloatArray, FloatArray]:
    """Compute expected Tn5 cuts and TOBIAS-style bias-corrected footprint track.

    Within each sliding window of width ``local_window``, the expected cuts at
    base ``x`` are proportional to local cut density modulated by the 9 bp Tn5
    sequence preference ``b(x)``:

    .. math::
        E(x) = \\left(\\sum_{y \\in W(x)} C(y)\\right)
               \\frac{b(x)}{\\sum_{y \\in W(x)} b(y)}

    The bias-corrected signal is ``S(x) = log2((C(x) + eps) / (E(x) + eps))``,
    where negative valleys mark steric TF binding footprints and positive peaks
    mark flanking hyper-accessible shoulders.
    """
    cuts = np.asarray(cuts_shifted, dtype=np.float64)
    n = len(cuts)
    bias = compute_tn5_sequence_bias(sequence)
    w = max(15, min(local_window, n))
    half_l = w // 2
    half_r = w - half_l

    pad_c = np.pad(cuts, (half_l, half_r), mode="edge")
    pad_b = np.pad(bias, (half_l, half_r), mode="edge")
    cs_c = np.concatenate(([0.0], np.cumsum(pad_c)))
    cs_b = np.concatenate(([0.0], np.cumsum(pad_b)))
    win_c = cs_c[w : w + n] - cs_c[:n]
    win_b = np.maximum(1e-9, cs_b[w : w + n] - cs_b[:n])

    expected = win_c * (bias / win_b)
    corrected = np.log2((cuts + pseudocount) / (expected + pseudocount))
    return expected.astype(np.float64), corrected.astype(np.float64)


def score_tf_footprint(
    tf_name: str,
    motif_centers: Sequence[int],
    motif_width: int,
    sequence: str,
    cuts_shifted: FloatArray,
    flank_bp: int = 60,
    peaks: Optional[Sequence[Peak]] = None,
) -> FootprintResult:
    """Compute aggregate Tn5 bias-corrected TF footprint depth and binding score.

    Aggregates observed, expected, and log2 bias-corrected cleavage signals across
    all candidate motif centers (optionally restricted to open-chromatin peaks),
    contrasting flanking shoulders against the sterically protected motif core.
    """
    expected_all, corrected_all = compute_bias_corrected_cuts(sequence, cuts_shifted)
    n = len(cuts_shifted)

    # Filter sites to those inside open peaks (if provided) and within bounds
    selected: List[int] = []
    for c in motif_centers:
        if c - flank_bp < 0 or c + flank_bp >= n:
            continue
        if peaks is not None:
            if not any(pk.interval.start <= c < pk.interval.end for pk in peaks):
                continue
        selected.append(int(c))

    win_len = 2 * flank_bp + 1
    if not selected:
        zeros = np.zeros(win_len, dtype=np.float64)
        return FootprintResult(
            tf_name=tf_name,
            n_sites=0,
            flank_bp=flank_bp,
            expected_profile=zeros,
            observed_profile=zeros,
            corrected_profile=zeros,
            footprint_depth=0.0,
            flank_accessibility=0.0,
            binding_score=0.0,
            p_value=1.0,
        )

    obs_mat = np.zeros((len(selected), win_len), dtype=np.float64)
    exp_mat = np.zeros((len(selected), win_len), dtype=np.float64)
    cor_mat = np.zeros((len(selected), win_len), dtype=np.float64)

    for row, c in enumerate(selected):
        lo = c - flank_bp
        hi = c + flank_bp + 1
        obs_mat[row] = cuts_shifted[lo:hi]
        exp_mat[row] = expected_all[lo:hi]
        cor_mat[row] = corrected_all[lo:hi]

    obs_prof = np.mean(obs_mat, axis=0)
    exp_prof = np.mean(exp_mat, axis=0)
    cor_prof = np.mean(cor_mat, axis=0)

    half_core = max(3, motif_width // 2)
    center_slice = slice(flank_bp - half_core, flank_bp + half_core + 1)
    flank_l = slice(max(0, flank_bp - half_core - 25), max(1, flank_bp - half_core - 3))
    flank_r = slice(min(win_len - 1, flank_bp + half_core + 4), min(win_len, flank_bp + half_core + 26))

    center_vals = cor_prof[center_slice]
    flank_vals = np.concatenate([cor_prof[flank_l], cor_prof[flank_r]])

    footprint_depth = float(np.mean(flank_vals) - np.mean(center_vals))
    flank_acc = float(
        np.mean(np.concatenate([obs_prof[flank_l], obs_prof[flank_r]]))
    )
    # TOBIAS-like composite binding score: accessibility * depth
    binding_score = float(np.log1p(max(0.0, flank_acc)) * footprint_depth)

    # One-sided Welch t-test testing whether flanks exceed protected motif center
    if len(center_vals) >= 2 and len(flank_vals) >= 2:
        t_stat, two_sided_p = ttest_ind(flank_vals, center_vals, equal_var=False)
        if np.isnan(t_stat) or np.isnan(two_sided_p):
            p_val = 1.0
        else:
            p_val = float(two_sided_p / 2.0) if t_stat > 0.0 else float(1.0 - two_sided_p / 2.0)
    else:
        p_val = 1.0

    return FootprintResult(
        tf_name=tf_name,
        n_sites=len(selected),
        flank_bp=flank_bp,
        expected_profile=exp_prof,
        observed_profile=obs_prof,
        corrected_profile=cor_prof,
        footprint_depth=footprint_depth,
        flank_accessibility=flank_acc,
        binding_score=binding_score,
        p_value=float(np.clip(p_val, 1e-300, 1.0)),
    )


def compute_differential_footprints(
    ctrl_results: Dict[str, FootprintResult],
    treat_results: Dict[str, FootprintResult],
) -> Dict[str, Dict[str, float]]:
    """Compute differential TF binding shifts between control and perturbed ATAC-seq."""
    diff: Dict[str, Dict[str, float]] = {}
    for tf_name, ctrl in ctrl_results.items():
        if tf_name not in treat_results:
            continue
        tr = treat_results[tf_name]
        delta_score = tr.binding_score - ctrl.binding_score
        delta_depth = tr.footprint_depth - ctrl.footprint_depth
        diff[tf_name] = {
            "ctrl_score": ctrl.binding_score,
            "treat_score": tr.binding_score,
            "delta_binding_score": delta_score,
            "delta_footprint_depth": delta_depth,
        }
    return diff


def _bin_chromatin_features(
    locus: Locus,
    atac: ATACDataset,
    nuc_profile: NucleosomeProfile,
    bin_size: int = 20,
) -> FloatArray:
    """Extract 3D binned observation vectors ``[log_cuts, nuc_occ, bias_dip]`` for HMM."""
    _, corrected = compute_bias_corrected_cuts(locus.sequence, atac.cuts_shifted)
    n = locus.length
    n_bins = max(1, n // bin_size)
    feats = np.zeros((n_bins, 3), dtype=np.float64)
    for b in range(n_bins):
        lo = b * bin_size
        hi = min(n, (b + 1) * bin_size)
        feats[b, 0] = float(np.log1p(np.mean(atac.cuts_shifted[lo:hi])))
        feats[b, 1] = float(np.mean(nuc_profile.occupancy[lo:hi]))
        feats[b, 2] = float(np.mean(corrected[lo:hi]))
    return feats


def _gaussian_log_emissions(
    obs: FloatArray,
    means: FloatArray,
    stds: FloatArray,
) -> FloatArray:
    """Compute diagonal multivariate Gaussian log-likelihoods ``(T, K)``."""
    # obs: (T, D), means: (K, D), stds: (K, D)
    var = np.maximum(stds ** 2, 1e-4)
    diff = obs[:, None, :] - means[None, :, :]
    log_norm = -0.5 * np.sum(np.log(2.0 * np.pi * var), axis=1)
    quad = -0.5 * np.sum((diff ** 2) / var[None, :, :], axis=2)
    return np.asarray(log_norm[None, :] + quad, dtype=np.float64)


def _forward_backward_log(
    log_emit: FloatArray,
    log_init: FloatArray,
    log_trans: FloatArray,
) -> Tuple[FloatArray, FloatArray, FloatArray, float]:
    """Exact log-space Forward-Backward algorithm returning posteriors and xi sums.

    Returns:
        ``(gamma, xi_sum, log_alpha, total_log_likelihood)`` where ``gamma`` has
        shape ``(T, K)`` with exact row sums equal to 1.0.
    """
    t_len, n_states = log_emit.shape
    log_alpha = np.full((t_len, n_states), -np.inf, dtype=np.float64)
    log_alpha[0] = log_init + log_emit[0]
    for t in range(1, t_len):
        # log_alpha[t, j] = log_emit[t, j] + logsumexp_i(log_alpha[t-1, i] + log_trans[i, j])
        log_alpha[t] = log_emit[t] + logsumexp(log_alpha[t - 1, :, None] + log_trans, axis=0)

    total_ll = float(logsumexp(log_alpha[-1]))

    log_beta = np.zeros((t_len, n_states), dtype=np.float64)
    for t in range(t_len - 2, -1, -1):
        log_beta[t] = logsumexp(log_trans + log_emit[t + 1, None, :] + log_beta[t + 1, None, :], axis=1)

    log_gamma = log_alpha + log_beta
    log_gamma -= logsumexp(log_gamma, axis=1, keepdims=True)
    gamma = np.exp(log_gamma)
    gamma = gamma / np.sum(gamma, axis=1, keepdims=True)

    # Expected transition counts xi_sum[i, j]
    xi_sum = np.zeros((n_states, n_states), dtype=np.float64)
    for t in range(t_len - 1):
        log_xi = (
            log_alpha[t, :, None]
            + log_trans
            + log_emit[t + 1, None, :]
            + log_beta[t + 1, None, :]
            - total_ll
        )
        xi_sum += np.exp(np.clip(log_xi, -700.0, 0.0))

    return gamma, xi_sum, log_alpha, total_ll


def _viterbi_decode_log(
    log_emit: FloatArray,
    log_init: FloatArray,
    log_trans: FloatArray,
) -> IntArray:
    """Exact log-space Viterbi most-probable chromatin state path."""
    t_len, n_states = log_emit.shape
    dp = np.full((t_len, n_states), -np.inf, dtype=np.float64)
    ptr = np.zeros((t_len, n_states), dtype=np.int64)
    dp[0] = log_init + log_emit[0]
    for t in range(1, t_len):
        scores = dp[t - 1, :, None] + log_trans
        ptr[t] = np.argmax(scores, axis=0)
        dp[t] = log_emit[t] + scores[ptr[t], np.arange(n_states)]

    states = np.zeros(t_len, dtype=np.int64)
    states[-1] = int(np.argmax(dp[-1]))
    for t in range(t_len - 2, -1, -1):
        states[t] = ptr[t + 1, states[t + 1]]
    return states


def segment_chromatin_hmm(
    locus: Locus,
    atac: ATACDataset,
    nuc_profile: NucleosomeProfile,
    bin_size: int = 20,
    n_em_iters: int = 12,
    tol: float = 1e-4,
) -> ChromatinSegmentation:
    """Fit a 4-state chromatin Hidden Markov Model via Baum-Welch EM and decode states.

    Hidden states:
    - 0: ``Heterochromatin`` (low ATAC cuts, moderate-high nucleosome occupancy)
    - 1: ``Nucleosome_Dyad`` (low cuts, peak nucleosome occupancy)
    - 2: ``NFR`` (high ATAC cuts, low nucleosome occupancy, positive bias-corrected flux)
    - 3: ``TF_Footprint`` (elevated surrounding cuts, low nuc occ, negative bias dip)

    Guarantees non-decreasing Baum-Welch log-likelihood (up to numerical regularization)
    and exact posterior normalization ``sum_k P(S_t = k | Y) == 1.0`` at every bin.
    """
    obs = _bin_chromatin_features(locus, atac, nuc_profile, bin_size=bin_size)
    t_len, n_dim = obs.shape
    k = len(CHROMATIN_STATES)

    # Biophysical initialization anchored to observed feature quantiles
    q25_c, q75_c, q90_c = np.quantile(obs[:, 0], [0.25, 0.75, 0.90])
    means = np.array(
        [
            [max(0.05, q25_c), 0.55, 0.00],  # Heterochromatin
            [max(0.08, q25_c), 0.85, 0.02],  # Nucleosome_Dyad
            [max(0.50, q90_c), 0.20, 0.35],  # NFR
            [max(0.35, q75_c), 0.18, -0.55],  # TF_Footprint
        ],
        dtype=np.float64,
    )
    stds = np.array(
        [
            [0.35, 0.18, 0.35],
            [0.30, 0.12, 0.30],
            [0.55, 0.18, 0.45],
            [0.45, 0.18, 0.40],
        ],
        dtype=np.float64,
    )
    init_probs = np.array([0.45, 0.40, 0.10, 0.05], dtype=np.float64)
    trans = np.array(
        [
            [0.85, 0.11, 0.03, 0.01],
            [0.10, 0.84, 0.05, 0.01],
            [0.05, 0.08, 0.77, 0.10],
            [0.02, 0.03, 0.35, 0.60],
        ],
        dtype=np.float64,
    )

    ll_trace: List[float] = []
    gamma = np.full((t_len, k), 1.0 / k, dtype=np.float64)

    for _ in range(max(1, n_em_iters)):
        log_emit = _gaussian_log_emissions(obs, means, stds)
        log_init = np.log(np.clip(init_probs, 1e-12, 1.0))
        log_trans = np.log(np.clip(trans, 1e-12, 1.0))

        gamma, xi_sum, _, ll = _forward_backward_log(log_emit, log_init, log_trans)
        ll_trace.append(ll)
        if len(ll_trace) >= 2 and abs(ll_trace[-1] - ll_trace[-2]) < tol:
            break

        # M-step with weak Dirichlet/variance smoothing to prevent degeneracy
        init_probs = (gamma[0] + 1e-3) / float(np.sum(gamma[0] + 1e-3))
        trans_num = xi_sum + 1e-3
        trans = trans_num / np.sum(trans_num, axis=1, keepdims=True)

        state_mass = np.sum(gamma, axis=0) + 1e-3
        new_means = (gamma.T @ obs) / state_mass[:, None]
        diff = obs[:, None, :] - new_means[None, :, :]
        new_vars = np.sum(gamma[:, :, None] * (diff ** 2), axis=0) / state_mass[:, None]
        means = new_means
        stds = np.sqrt(np.maximum(new_vars, 0.02))

    # Final decoding with converged parameters
    log_emit = _gaussian_log_emissions(obs, means, stds)
    log_init = np.log(np.clip(init_probs, 1e-12, 1.0))
    log_trans = np.log(np.clip(trans, 1e-12, 1.0))
    gamma, _, _, final_ll = _forward_backward_log(log_emit, log_init, log_trans)
    if not ll_trace or final_ll > ll_trace[-1]:
        ll_trace.append(final_ll)
    viterbi = _viterbi_decode_log(log_emit, log_init, log_trans)

    return ChromatinSegmentation(
        state_names=CHROMATIN_STATES,
        viterbi_states=viterbi,
        posteriors=gamma,
        log_likelihood_trace=ll_trace,
        transition_matrix=trans,
        emission_means=means,
        emission_stds=stds,
    )
