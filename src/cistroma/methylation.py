"""Whole-Genome Bisulfite Sequencing (WGBS) Beta-Binomial DML and DMR analysis.

Implements:
1. Overdispersed Beta-Binomial WGBS/EM-seq count simulator modeling bisulfite
   conversion efficiency (e.g. 99.5%), variable CpG sequencing depth, biological
   overdispersion (intra-class correlation ``rho``), and CRISPRoff/CRISPRon
   differential methylation blocks,
2. Empirical-Bayes Beta-Binomial dispersion shrinkage (DSS / methylKit pattern)
   with exact log-likelihood ratio test (LRT) for single-CpG differential
   methylation loci (DML),
3. Gaussian kernel-smoothed methylation trajectories along chromosomal coordinates,
4. Contiguous Differentially Methylated Region (DMR) segmentation with Stouffer
   Z-score combination, exact two-sided region p-values, and BH FDR q-values.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import betaln
from scipy.stats import chi2, norm

from .atac import benjamini_hochberg
from .genome import find_cpg_positions
from .models import CpGSite, DMRRegion, FloatArray, IntArray, Locus


def _beta_binomial_loglik(
    k: FloatArray,
    n: FloatArray,
    mu: float,
    rho: float,
) -> float:
    """Exact log-likelihood of independent Beta-Binomial observations ``(k_i, n_i)``.

    Parameterized by mean methylation ``mu in (0, 1)`` and overdispersion
    ``rho in (0, 1)``, where concentration ``M = (1 - rho) / rho`` and
    ``alpha = mu * M``, ``beta = (1 - mu) * M``.
    """
    mu_c = float(np.clip(mu, 1e-6, 1.0 - 1e-6))
    rho_c = float(np.clip(rho, 1e-5, 0.95))
    m_conc = (1.0 - rho_c) / rho_c
    a = mu_c * m_conc
    b = (1.0 - mu_c) * m_conc
    # Omit binomial coefficient ln C(n, k) since it cancels across hypotheses
    ll = betaln(k + a, (n - k) + b) - betaln(a, b)
    return float(np.sum(ll))


def estimate_beta_binomial_dispersion(
    k_ctrl: FloatArray,
    n_ctrl: FloatArray,
    k_treat: FloatArray,
    n_treat: FloatArray,
) -> float:
    """Estimate global empirical-Bayes Beta-Binomial overdispersion ``rho`` via MLE.

    Pools replicate/window variance residuals around local smoothed means across
    CpG sites to yield a stable global prior dispersion ``rho in [1e-4, 0.45]``.
    """
    n_c = np.maximum(1.0, np.asarray(n_ctrl, dtype=np.float64))
    n_t = np.maximum(1.0, np.asarray(n_treat, dtype=np.float64))
    k_c = np.asarray(k_ctrl, dtype=np.float64)
    k_t = np.asarray(k_treat, dtype=np.float64)

    # Local 5-CpG smoothed mean estimates to separate true biology from overdispersion
    def local_mu(k_arr: FloatArray, n_arr: FloatArray) -> FloatArray:
        if len(k_arr) < 5:
            return np.full_like(k_arr, float(np.sum(k_arr) / max(1.0, np.sum(n_arr))))
        ker = np.ones(5, dtype=np.float64)
        ks = np.convolve(k_arr, ker, mode="same")
        ns = np.convolve(n_arr, ker, mode="same")
        return np.clip((ks + 0.5) / (ns + 1.0), 0.01, 0.99)

    mu_c = local_mu(k_c, n_c)
    mu_t = local_mu(k_t, n_t)

    # Method-of-moments dispersion estimate: Var(p_hat) = mu*(1-mu)/n * (1 + (n-1)*rho)
    p_c = k_c / n_c
    p_t = k_t / n_t
    expected_bin_c = mu_c * (1.0 - mu_c) / n_c
    expected_bin_t = mu_t * (1.0 - mu_t) / n_t
    obs_var_c = (p_c - mu_c) ** 2
    obs_var_t = (p_t - mu_t) ** 2

    excess_c = np.maximum(0.0, obs_var_c - expected_bin_c)
    excess_t = np.maximum(0.0, obs_var_t - expected_bin_t)
    denom_c = np.maximum(1e-6, mu_c * (1.0 - mu_c) * (n_c - 1.0) / n_c)
    denom_t = np.maximum(1e-6, mu_t * (1.0 - mu_t) * (n_t - 1.0) / n_t)

    rho_mom = float(np.median(np.concatenate([excess_c / denom_c, excess_t / denom_t])))
    rho_mom = float(np.clip(rho_mom, 0.002, 0.35))

    # Refine with bounded scalar MLE over pooled likelihood
    def neg_ll(rho_val: float) -> float:
        m_c = (1.0 - rho_val) / rho_val
        a_c, b_c = mu_c * m_c, (1.0 - mu_c) * m_c
        a_t, b_t = mu_t * m_c, (1.0 - mu_t) * m_c
        ll1 = np.sum(betaln(k_c + a_c, (n_c - k_c) + b_c) - betaln(a_c, b_c))
        ll2 = np.sum(betaln(k_t + a_t, (n_t - k_t) + b_t) - betaln(a_t, b_t))
        return -float(ll1 + ll2)

    res = minimize_scalar(neg_ll, bounds=(1e-4, 0.45), method="bounded")
    if res.success and np.isfinite(res.x):
        return float(0.75 * float(res.x) + 0.25 * rho_mom)
    return rho_mom


def simulate_wgbs_dataset(
    locus: Optional[Locus] = None,
    n_cpgs: int = 180,
    mean_coverage: float = 35.0,
    overdispersion: float = 0.035,
    bisulfite_conversion: float = 0.995,
    dmr_blocks: Optional[Sequence[Tuple[int, int, float]]] = None,
    seed: int = 42,
) -> Dict[str, object]:
    """Simulate two-condition WGBS CpG methylation counts with planted DMRs.

    Models realistic vertebrate methylation topology:
    - Promoter CpG islands start hypomethylated (~0.08),
    - Distal enhancers start partially methylated (~0.32),
    - Intergenic background starts hypermethylated (~0.78),
    - Planted CRISPRoff hypermethylation / CRISPRon hypomethylation DMRs shift
      treatment methylation ``beta_treat`` by ``delta_beta``,
    - Incomplete bisulfite conversion ``1 - bisulfite_conversion`` creates
      unconverted false-positive methylated calls on unmethylated cytosines.

    Returns:
        Dictionary containing ``positions``, ``ctrl_meth``, ``ctrl_total``,
        ``treat_meth``, ``treat_total``, ``true_ctrl_beta``, ``true_treat_beta``,
        and ``planted_dmrs``.
    """
    rng = np.random.default_rng(seed)

    if locus is not None:
        all_cpgs = find_cpg_positions(locus.sequence)
        if len(all_cpgs) > n_cpgs:
            idx = np.linspace(0, len(all_cpgs) - 1, n_cpgs).astype(np.int64)
            positions = all_cpgs[idx]
        elif len(all_cpgs) >= 20:
            positions = all_cpgs
        else:
            positions = np.linspace(50, locus.length - 50, n_cpgs).astype(np.int64)
    else:
        positions = np.cumsum(rng.integers(25, 110, size=n_cpgs)).astype(np.int64)

    n_sites = len(positions)
    true_ctrl = np.full(n_sites, 0.78, dtype=np.float64)

    # Apply realistic CGI and enhancer baseline methylation topology
    if locus is not None:
        for i, pos in enumerate(positions):
            in_cgi = any(cgi.interval.start <= pos < cgi.interval.end for cgi in locus.cpg_islands)
            in_enh = any(e.interval.start <= pos < e.interval.end for e in locus.enhancers())
            if in_cgi:
                true_ctrl[i] = 0.08
            elif in_enh:
                true_ctrl[i] = 0.30
    else:
        # Synthetic promoter CGI in middle third
        cgi_lo, cgi_hi = n_sites // 3, (n_sites * 2) // 3
        true_ctrl[cgi_lo:cgi_hi] = 0.10

    # Smooth biological variability
    true_ctrl = np.clip(true_ctrl + rng.normal(0.0, 0.03, size=n_sites), 0.02, 0.96)
    true_treat = true_ctrl.copy()

    planted: List[Tuple[int, int, float]] = []
    if dmr_blocks is not None:
        for start, end, delta in dmr_blocks:
            mask = (positions >= start) & (positions <= end)
            true_treat[mask] = np.clip(true_treat[mask] + delta, 0.02, 0.97)
            planted.append((int(start), int(end), float(delta)))
    else:
        # Plant a CRISPRoff hypermethylated promoter DMR and a hypomethylated distal CGI/enhancer DMR
        p1_start_idx = max(0, n_sites // 3)
        p1_end_idx = min(n_sites - 1, p1_start_idx + max(12, n_sites // 8))
        p1_lo, p1_hi = int(positions[p1_start_idx]), int(positions[p1_end_idx])
        mask1 = (positions >= p1_lo) & (positions <= p1_hi)
        true_treat[mask1] = np.clip(true_ctrl[mask1] + 0.58, 0.02, 0.97)
        planted.append((p1_lo, p1_hi, 0.58))

        # Place hypomethylated DMR over a contiguous dense block in the final quarter
        p2_start_idx = max(p1_end_idx + 5, (3 * n_sites) // 4)
        p2_end_idx = min(n_sites - 1, p2_start_idx + max(10, n_sites // 10))
        # Ensure high baseline methylation in that block so -0.52 hypomethylation is clearly identifiable
        p2_lo, p2_hi = int(positions[p2_start_idx]), int(positions[p2_end_idx])
        mask2 = (positions >= p2_lo) & (positions <= p2_hi)
        true_ctrl[mask2] = np.maximum(true_ctrl[mask2], 0.72)
        true_treat[mask2] = np.clip(true_ctrl[mask2] - 0.55, 0.04, 0.97)
        planted.append((p2_lo, p2_hi, -0.55))

    # Draw sequencing depth from Negative Binomial
    def draw_counts(true_beta: FloatArray) -> Tuple[IntArray, IntArray]:
        totals = np.maximum(8, rng.poisson(mean_coverage, size=n_sites)).astype(np.int64)
        # Observed methylation includes bisulfite non-conversion error on unmethylated C
        obs_mu = true_beta + (1.0 - true_beta) * (1.0 - bisulfite_conversion)
        obs_mu = np.clip(obs_mu, 1e-4, 1.0 - 1e-4)
        m_conc = (1.0 - overdispersion) / max(1e-5, overdispersion)
        a = obs_mu * m_conc
        b = (1.0 - obs_mu) * m_conc
        p_draw = rng.beta(a, b)
        meth = rng.binomial(totals, np.clip(p_draw, 0.0, 1.0)).astype(np.int64)
        return meth, totals

    ctrl_m, ctrl_n = draw_counts(true_ctrl)
    treat_m, treat_n = draw_counts(true_treat)

    return {
        "positions": positions,
        "ctrl_meth": ctrl_m,
        "ctrl_total": ctrl_n,
        "treat_meth": treat_m,
        "treat_total": treat_n,
        "true_ctrl_beta": true_ctrl,
        "true_treat_beta": true_treat,
        "planted_dmrs": planted,
    }


def detect_differential_methylation_loci(
    positions: IntArray,
    ctrl_meth: IntArray,
    ctrl_total: IntArray,
    treat_meth: IntArray,
    treat_total: IntArray,
    dispersion: Optional[float] = None,
) -> Tuple[List[CpGSite], float]:
    """Run Beta-Binomial Likelihood-Ratio Tests (LRT) at every CpG site.

    Compares the null shared-methylation Beta-Binomial model ``H0: mu_ctrl = mu_treat``
    against the unconstrained alternative ``H1: mu_ctrl != mu_treat`` using the
    empirical-Bayes dispersion ``rho``. Returns ``(cpg_sites, estimated_rho)``.
    """
    pos_arr = np.asarray(positions, dtype=np.int64)
    kc = np.asarray(ctrl_meth, dtype=np.float64)
    nc = np.maximum(1.0, np.asarray(ctrl_total, dtype=np.float64))
    kt = np.asarray(treat_meth, dtype=np.float64)
    nt = np.maximum(1.0, np.asarray(treat_total, dtype=np.float64))

    rho = (
        float(dispersion)
        if dispersion is not None
        else estimate_beta_binomial_dispersion(kc, nc, kt, nt)
    )
    rho = float(np.clip(rho, 1e-4, 0.45))

    n_sites = len(pos_arr)
    p_vals = np.ones(n_sites, dtype=np.float64)
    deltas = np.zeros(n_sites, dtype=np.float64)

    for i in range(n_sites):
        mu_c = float(np.clip((kc[i] + 0.25) / (nc[i] + 0.5), 1e-4, 1.0 - 1e-4))
        mu_t = float(np.clip((kt[i] + 0.25) / (nt[i] + 0.5), 1e-4, 1.0 - 1e-4))
        mu_0 = float(np.clip((kc[i] + kt[i] + 0.25) / (nc[i] + nt[i] + 0.5), 1e-4, 1.0 - 1e-4))

        ll_null = _beta_binomial_loglik(
            np.array([kc[i], kt[i]]), np.array([nc[i], nt[i]]), mu_0, rho
        )
        ll_alt = _beta_binomial_loglik(
            np.array([kc[i]]), np.array([nc[i]]), mu_c, rho
        ) + _beta_binomial_loglik(
            np.array([kt[i]]), np.array([nt[i]]), mu_t, rho
        )
        lrt_stat = max(0.0, 2.0 * (ll_alt - ll_null))
        p_vals[i] = float(np.clip(chi2.sf(lrt_stat, df=1), 1e-300, 1.0))
        deltas[i] = (kt[i] / nt[i]) - (kc[i] / nc[i])

    q_vals = benjamini_hochberg(p_vals)
    sites: List[CpGSite] = []
    for i in range(n_sites):
        sites.append(
            CpGSite(
                position=int(pos_arr[i]),
                ctrl_meth=int(ctrl_meth[i]),
                ctrl_total=int(ctrl_total[i]),
                treat_meth=int(treat_meth[i]),
                treat_total=int(treat_total[i]),
                delta_beta=float(deltas[i]),
                p_value=float(p_vals[i]),
                q_value=float(q_vals[i]),
            )
        )
    return sites, rho


def smooth_methylation_profile(
    positions: IntArray,
    betas: FloatArray,
    weights: Optional[FloatArray] = None,
    bandwidth_bp: float = 180.0,
) -> FloatArray:
    """Nadaraya-Watson Gaussian kernel smoothing of CpG methylation beta values."""
    pos = np.asarray(positions, dtype=np.float64)
    val = np.asarray(betas, dtype=np.float64)
    w = np.ones_like(val) if weights is None else np.maximum(1.0, np.asarray(weights, dtype=np.float64))
    if len(pos) == 0:
        return np.zeros(0, dtype=np.float64)
    diff = pos[:, None] - pos[None, :]
    ker = np.exp(-0.5 * (diff / max(10.0, bandwidth_bp)) ** 2) * w[None, :]
    denom = np.maximum(1e-12, np.sum(ker, axis=1))
    return np.asarray(np.clip((ker @ val) / denom, 0.0, 1.0), dtype=np.float64)


def call_dmr_regions(
    sites: Sequence[CpGSite],
    p_seed_threshold: float = 0.05,
    min_abs_delta: float = 0.15,
    max_cpg_gap_bp: int = 650,
    min_cpgs: int = 4,
) -> List[DMRRegion]:
    """Segment contiguous Differentially Methylated Regions (DMRs) with Stouffer Z-scores.

    Groups directionally concordant significant CpGs within ``max_cpg_gap_bp``,
    computes signed Stouffer combined Z-scores ``Z = sum(sign_i * Phi^-1(1 - p_i/2)) / sqrt(k)``,
    two-sided region p-values, and Benjamini-Hochberg region q-values.
    """
    if not sites:
        return []

    ordered = sorted(sites, key=lambda s: s.position)
    ctrl_betas = np.array([s.ctrl_meth / max(1, s.ctrl_total) for s in ordered], dtype=np.float64)
    treat_betas = np.array([s.treat_meth / max(1, s.treat_total) for s in ordered], dtype=np.float64)
    pos_arr = np.array([s.position for s in ordered], dtype=np.int64)
    smooth_delta = smooth_methylation_profile(pos_arr, treat_betas - ctrl_betas, bandwidth_bp=160.0)

    segments: List[List[int]] = []
    cur: List[int] = []
    cur_sign = 0

    for i, site in enumerate(ordered):
        sd = float(smooth_delta[i])
        qualifies = (site.p_value <= p_seed_threshold or abs(sd) >= min_abs_delta) and abs(site.delta_beta) >= 0.08
        sign = 1 if sd >= 0.0 else -1
        if qualifies:
            if (
                cur
                and sign == cur_sign
                and (site.position - ordered[cur[-1]].position) <= max_cpg_gap_bp
            ):
                cur.append(i)
            else:
                if len(cur) >= min_cpgs:
                    segments.append(cur)
                cur = [i]
                cur_sign = sign
        else:
            if len(cur) >= min_cpgs:
                segments.append(cur)
            cur = []
            cur_sign = 0

    if len(cur) >= min_cpgs:
        segments.append(cur)

    if not segments:
        return []

    raw_dmrs: List[Tuple[int, int, int, float, float, float, float, float, str]] = []
    for seg in segments:
        sub_sites = [ordered[i] for i in seg]
        mean_c = float(np.mean([s.ctrl_meth / max(1, s.ctrl_total) for s in sub_sites]))
        mean_t = float(np.mean([s.treat_meth / max(1, s.treat_total) for s in sub_sites]))
        mean_d = mean_t - mean_c
        if abs(mean_d) < min_abs_delta:
            continue

        z_list = [
            float(np.sign(s.delta_beta) * norm.isf(max(1e-15, min(0.5, s.p_value / 2.0))))
            for s in sub_sites
        ]
        stouffer_z = float(np.sum(z_list) / np.sqrt(float(len(z_list))))
        p_reg = float(np.clip(2.0 * norm.sf(abs(stouffer_z)), 1e-300, 1.0))
        direction = "hypermethylated" if mean_d > 0.0 else "hypomethylated"
        raw_dmrs.append(
            (
                sub_sites[0].position,
                sub_sites[-1].position,
                len(sub_sites),
                mean_c,
                mean_t,
                mean_d,
                stouffer_z,
                p_reg,
                direction,
            )
        )

    if not raw_dmrs:
        return []

    p_arr = np.array([item[7] for item in raw_dmrs], dtype=np.float64)
    q_arr = benjamini_hochberg(p_arr)

    dmrs: List[DMRRegion] = []
    for item, q_val in zip(raw_dmrs, q_arr):
        dmrs.append(
            DMRRegion(
                start=item[0],
                end=item[1],
                n_cpgs=item[2],
                mean_ctrl_beta=item[3],
                mean_treat_beta=item[4],
                mean_delta_beta=item[5],
                stouffer_z=item[6],
                p_value=item[7],
                q_value=float(q_val),
                direction=item[8],
            )
        )
    dmrs.sort(key=lambda d: (d.q_value, -abs(d.mean_delta_beta)))
    return dmrs
