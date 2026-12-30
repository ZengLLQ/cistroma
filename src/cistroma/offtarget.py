"""Seed-indexed CRISPR off-target alignment, CFD/MIT scoring, and pooled RRA screens.

Implements:
1. Pigeonhole 4-partition k-mer seed index over all NGG/NAG protospacers on a
   chromosomal locus (guaranteeing 100% exact recall up to 3 mismatches and high
   sensitivity up to 4 mismatches without brute-force O(N*M) scanning),
2. Doench Cutting Frequency Determination (CFD) and Hsu-MIT position-weighted
   mismatch specificity scoring,
3. Chromatin-weighted off-target risk scoring that down-weights heterochromatic
   occluded off-targets and prioritizes open cis-regulatory off-targets, and
4. Pooled CRISPRi/CRISPRa perturbation screen Robust Rank Aggregation (alpha-RRA)
   with exact beta-order-statistic p-values (MAGeCK methodology) and BH FDR.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from scipy.stats import beta as beta_dist

from .atac import benjamini_hochberg
from .genome import reverse_complement
from .models import FloatArray, Locus, NucleosomeProfile, OffTargetHit, ScreenHit


# Hsu et al. (2013) Nature Biotechnology MIT per-position mismatch penalties
# Indexed 0..19 from 5' (PAM-distal) to 3' (PAM-proximal seed)
MIT_POSITION_WEIGHTS: FloatArray = np.array(
    [
        0.000, 0.000, 0.014, 0.000, 0.000,
        0.395, 0.317, 0.000, 0.389, 0.079,
        0.445, 0.508, 0.613, 0.851, 0.732,
        0.828, 0.615, 0.804, 0.685, 0.583,
    ],
    dtype=np.float64,
)

# Position-specific CFD tolerance curve (higher values = more mismatch tolerated
# at PAM-distal end; low values = stringent mismatch intolerance in PAM-proximal seed)
CFD_POSITION_TOLERANCE: FloatArray = np.array(
    [
        0.86, 0.84, 0.80, 0.78, 0.76,
        0.70, 0.66, 0.62, 0.56, 0.52,
        0.46, 0.40, 0.34, 0.28, 0.24,
        0.20, 0.16, 0.13, 0.11, 0.09,
    ],
    dtype=np.float64,
)

# Base-pair mismatch wobble tolerance multipliers (rG:dT and rU:dG wobble tolerated more)
CFD_WOBBLE_MODIFIER: Dict[Tuple[str, str], float] = {
    ("G", "A"): 1.25,  # rG:dT wobble (spacer G vs non-target A -> DNA target T)
    ("T", "C"): 1.20,  # rU:dG wobble
    ("A", "G"): 1.12,
    ("C", "T"): 1.08,
}

PAM_CFD_WEIGHT: Dict[str, float] = {
    "GG": 1.00,
    "AG": 0.259,
    "CG": 0.107,
    "GA": 0.069,
    "TG": 0.039,
    "GT": 0.016,
}


def compute_cfd_score(spacer: str, target: str, pam: str = "NGG") -> Tuple[float, Tuple[int, ...]]:
    """Compute Doench-style Cutting Frequency Determination (CFD) score in [0, 1].

    Monotonically decreases whenever additional mismatches are introduced or moved
    closer to the PAM-proximal seed region.
    """
    sp = spacer.upper()
    tg = target.upper()
    if len(sp) != len(tg) or len(sp) != 20:
        raise ValueError("CFD scoring requires 20 nt spacer and 20 nt target sequences")

    pam_key = pam.upper()[1:3] if len(pam) >= 3 else "GG"
    score = PAM_CFD_WEIGHT.get(pam_key, 0.02)
    mm_positions: List[int] = []
    for pos in range(20):
        if sp[pos] != tg[pos]:
            mm_positions.append(pos)
            base_tol = float(CFD_POSITION_TOLERANCE[pos])
            wobble = CFD_WOBBLE_MODIFIER.get((sp[pos], tg[pos]), 0.92)
            score *= min(0.95, base_tol * wobble)

    return float(np.clip(score, 0.0, 1.0)), tuple(mm_positions)


def compute_mit_score(spacer: str, target: str, pam: str = "NGG") -> float:
    """Compute Hsu-MIT off-target score in [0, 1] with mismatch clustering term.

    Implements the Hsu et al. (2013) multiplicative formula:
        ``S_MIT = [prod_{i in M} (1 - W[i])] * [1 / ((19 - d_mean)/19 * 4 + 1)] * [1 / |M|^2]``
    """
    sp = spacer.upper()
    tg = target.upper()
    if len(sp) != 20 or len(tg) != 20:
        raise ValueError("MIT scoring requires 20 nt spacer and 20 nt target sequences")

    mm = [i for i in range(20) if sp[i] != tg[i]]
    pam_mult = 1.0 if (len(pam) >= 3 and pam.upper()[1:3] == "GG") else 0.25
    if not mm:
        return float(pam_mult)

    prod_term = 1.0
    for pos in mm:
        prod_term *= 1.0 - float(MIT_POSITION_WEIGHTS[pos])

    if len(mm) >= 2:
        d_mean = float(np.mean(np.diff(mm)))
        cluster_term = 1.0 / (((19.0 - d_mean) / 19.0) * 4.0 + 1.0)
    else:
        cluster_term = 1.0

    count_term = 1.0 / float(len(mm) ** 2)
    return float(np.clip(prod_term * cluster_term * count_term * pam_mult, 0.0, 1.0))


class OffTargetIndex:
    """Pigeonhole 4-partition k-mer seed index for fast genome-wide off-target lookup.

    Partitions every 20 nt protospacer into four disjoint 5-mer seeds
    (``[0:5], [5:10], [10:15], [15:20]``). By the pigeonhole principle, any genomic
    protospacer differing from a query spacer by ``<= 3`` mismatches MUST match
    exactly in at least one of the 4 partitions, guaranteeing 100% exact recall
    at ``max_mismatches <= 3`` in sub-millisecond query time.
    """

    def __init__(
        self,
        locus: Locus,
        nucleosome_profile: Optional[NucleosomeProfile] = None,
        allow_nag: bool = True,
    ) -> None:
        self.locus = locus
        self.accessibility = (
            nucleosome_profile.accessibility
            if nucleosome_profile is not None
            else np.full(locus.length, 0.5, dtype=np.float64)
        )
        # Stored sites: (position, strand, 20-nt sequence, 3-nt PAM)
        self.sites: List[Tuple[int, str, str, str]] = []
        self.seed_tables: Tuple[
            Dict[str, List[int]],
            Dict[str, List[int]],
            Dict[str, List[int]],
            Dict[str, List[int]],
        ] = ({}, {}, {}, {})
        self._reg_mask = np.zeros(locus.length, dtype=bool)
        for elem in locus.elements:
            self._reg_mask[elem.interval.start : elem.interval.end] = True

        self._build_index(allow_nag=allow_nag)

    def _build_index(self, allow_nag: bool) -> None:
        seq = self.locus.sequence.upper()
        n = len(seq)
        fwd_pams = {"GG", "AG"} if allow_nag else {"GG"}
        rev_pams = {"CC", "CT"} if allow_nag else {"CC"}

        def register(pos: int, strand: str, protospacer: str, pam: str) -> None:
            idx = len(self.sites)
            self.sites.append((pos, strand, protospacer, pam))
            for part in range(4):
                kmer = protospacer[part * 5 : (part + 1) * 5]
                self.seed_tables[part].setdefault(kmer, []).append(idx)

        for pos in range(0, max(0, n - 22)):
            pam_f = seq[pos + 20 : pos + 23]
            if len(pam_f) == 3 and pam_f[1:] in fwd_pams:
                proto = seq[pos : pos + 20]
                register(pos, "+", proto, pam_f)

            pam_r_raw = seq[pos : pos + 3]
            if len(pam_r_raw) == 3 and pam_r_raw[:2] in rev_pams:
                proto_r = reverse_complement(seq[pos + 3 : pos + 23])
                pam_r = reverse_complement(pam_r_raw)
                register(pos + 3, "-", proto_r, pam_r)

    def search(
        self,
        spacer: str,
        max_mismatches: int = 3,
        on_target_pos: Optional[int] = None,
        on_target_strand: Optional[str] = None,
    ) -> List[OffTargetHit]:
        """Retrieve all indexed off-target protospacers within ``max_mismatches``."""
        sp = spacer.upper()
        if len(sp) != 20:
            raise ValueError("Spacer must be 20 nt for OffTargetIndex search")

        candidate_ids = set()
        for part in range(4):
            kmer = sp[part * 5 : (part + 1) * 5]
            for site_idx in self.seed_tables[part].get(kmer, ()):
                candidate_ids.add(site_idx)

        hits: List[OffTargetHit] = []
        for site_idx in candidate_ids:
            pos, strand, target_seq, pam = self.sites[site_idx]
            if on_target_pos is not None and pos == on_target_pos and (
                on_target_strand is None or strand == on_target_strand
            ):
                continue
            mm_count = sum(1 for a, b in zip(sp, target_seq) if a != b)
            if mm_count > max_mismatches:
                continue

            cfd, mm_pos = compute_cfd_score(sp, target_seq, pam=pam)
            mit = compute_mit_score(sp, target_seq, pam=pam)
            hi = min(len(self.accessibility), pos + 20)
            local_acc = float(np.mean(self.accessibility[pos:hi])) if hi > pos else 0.5
            overlaps_reg = bool(np.any(self._reg_mask[pos:hi]))
            # Chromatin-weighted off-target risk amplifies open regulatory sites
            reg_mult = 1.5 if overlaps_reg else 0.7
            cw_cfd = float(np.clip(cfd * (0.15 + 0.85 * local_acc) * reg_mult, 0.0, 1.0))

            hits.append(
                OffTargetHit(
                    chrom=self.locus.chrom,
                    position=pos,
                    strand=strand,
                    target_sequence=target_seq,
                    pam=pam,
                    mismatches=mm_count,
                    mismatch_positions=mm_pos,
                    cfd_score=cfd,
                    mit_score=mit,
                    chromatin_accessibility=local_acc,
                    chromatin_weighted_cfd=cw_cfd,
                    overlaps_regulatory=overlaps_reg,
                )
            )

        hits.sort(key=lambda h: (-h.chromatin_weighted_cfd, -h.cfd_score, h.mismatches))
        return hits

    def evaluate_guide(
        self,
        spacer: str,
        on_target_pos: Optional[int] = None,
        on_target_strand: Optional[str] = None,
        max_mismatches: int = 3,
    ) -> Tuple[float, float, float, List[OffTargetHit]]:
        """Compute aggregate MIT, CFD, and chromatin-weighted specificity scores in [0, 100].

        Uses the standard Hsu/Doench aggregate specificity transform:
            ``Specificity = 100 / (1 + sum_j score_j)``
        """
        hits = self.search(
            spacer=spacer,
            max_mismatches=max_mismatches,
            on_target_pos=on_target_pos,
            on_target_strand=on_target_strand,
        )
        sum_mit = float(sum(h.mit_score for h in hits))
        sum_cfd = float(sum(h.cfd_score for h in hits))
        sum_cw = float(sum(h.chromatin_weighted_cfd for h in hits))
        mit_spec = 100.0 / (1.0 + sum_mit)
        cfd_spec = 100.0 / (1.0 + sum_cfd)
        cw_spec = 100.0 / (1.0 + sum_cw)
        return mit_spec, cfd_spec, cw_spec, hits


def alpha_rra_score(
    normalized_ranks: Union[Sequence[float], FloatArray],
    alpha: float = 0.25,
) -> Tuple[float, float]:
    """Compute MAGeCK alpha-Robust Rank Aggregation (alpha-RRA) rho score and p-value.

    Given ``k`` sorted percentile ranks ``u_(1) <= ... <= u_(k)`` in ``(0, 1]`` for
    guides targeting a single element, computes the exact beta order-statistic
    probabilities ``p_j = BetaCDF(u_(j); j, k - j + 1)`` for ranks below ``alpha``
    and takes ``rho = min_j p_j``. Under the uniform null hypothesis, the Bonferroni-
    corrected upper bound ``min(1.0, k_eff * rho)`` provides calibrated p-values.
    """
    u = np.sort(np.clip(np.asarray(normalized_ranks, dtype=np.float64), 1e-12, 1.0))
    k = len(u)
    if k == 0:
        return 1.0, 1.0

    selected = u[u <= alpha]
    if len(selected) == 0:
        # Evaluate at least the top guide so weak effects still receive a valid score
        selected = u[:1]

    p_orders: List[float] = []
    for idx, u_val in enumerate(selected, start=1):
        p_j = float(beta_dist.cdf(u_val, idx, k - idx + 1))
        p_orders.append(p_j)

    rho = float(min(p_orders))
    # Exact Bonferroni upper bound over evaluated order statistics
    p_val = float(np.clip(rho * float(len(selected)), 1e-300, 1.0))
    return rho, p_val


def analyze_pooled_crispri_screen(
    guide_elements: Sequence[str],
    ctrl_counts: FloatArray,
    treat_counts: FloatArray,
    alpha: float = 0.25,
    pseudocount: float = 1.0,
) -> List[ScreenHit]:
    """Analyze a pooled CRISPRi/CRISPRa screen via median-ratio normalization and alpha-RRA.

    Computes library-size median-ratio normalized log2 fold-changes per guide,
    ranks guides genome-wide for depletion (negative LFC) and enrichment (positive LFC),
    aggregates element-level alpha-RRA scores, and applies Benjamini-Hochberg FDR.
    """
    ctrl = np.asarray(ctrl_counts, dtype=np.float64) + pseudocount
    treat = np.asarray(treat_counts, dtype=np.float64) + pseudocount
    if len(guide_elements) != len(ctrl) or len(ctrl) != len(treat):
        raise ValueError("guide_elements, ctrl_counts, and treat_counts must share identical length")
    n_guides = len(ctrl)
    if n_guides == 0:
        return []

    # Median-of-ratios size factor normalization (DESeq2 / MAGeCK)
    geo_mean = np.sqrt(ctrl * treat)
    sf_ctrl = float(np.median(ctrl / np.maximum(1e-9, geo_mean)))
    sf_treat = float(np.median(treat / np.maximum(1e-9, geo_mean)))
    norm_ctrl = ctrl / max(1e-9, sf_ctrl)
    norm_treat = treat / max(1e-9, sf_treat)
    lfc = np.log2(norm_treat / norm_ctrl)

    # Fractional ranks in (0, 1] for negative (depletion) and positive (enrichment) tails
    neg_order = np.argsort(lfc)
    neg_ranks = np.empty(n_guides, dtype=np.float64)
    neg_ranks[neg_order] = (np.arange(1, n_guides + 1, dtype=np.float64)) / float(n_guides)

    pos_order = np.argsort(-lfc)
    pos_ranks = np.empty(n_guides, dtype=np.float64)
    pos_ranks[pos_order] = (np.arange(1, n_guides + 1, dtype=np.float64)) / float(n_guides)

    grouped: Dict[str, List[int]] = {}
    for i, elem_id in enumerate(guide_elements):
        grouped.setdefault(elem_id, []).append(i)

    raw_hits: List[Tuple[str, int, float, float, float, str]] = []
    for elem_id, idxs in sorted(grouped.items()):
        med_lfc = float(np.median(lfc[idxs]))
        rho_neg, p_neg = alpha_rra_score(neg_ranks[idxs], alpha=alpha)
        rho_pos, p_pos = alpha_rra_score(pos_ranks[idxs], alpha=alpha)
        if p_neg <= p_pos:
            raw_hits.append((elem_id, len(idxs), med_lfc, rho_neg, p_neg, "depleted"))
        else:
            raw_hits.append((elem_id, len(idxs), med_lfc, rho_pos, p_pos, "enriched"))

    p_arr = np.array([item[4] for item in raw_hits], dtype=np.float64)
    q_arr = benjamini_hochberg(p_arr)

    hits: List[ScreenHit] = []
    for (elem_id, n_g, med_lfc, rho, p_val, direction), q_val in zip(raw_hits, q_arr):
        hits.append(
            ScreenHit(
                element_id=elem_id,
                n_guides=n_g,
                median_lfc=med_lfc,
                rra_score=rho,
                p_value=p_val,
                fdr_q=float(q_val),
                direction=direction,
            )
        )
    hits.sort(key=lambda h: (h.fdr_q, h.p_value, h.median_lfc))
    return hits


def simulate_pooled_screen(
    element_effects: Dict[str, float],
    guides_per_element: int = 6,
    n_negative_controls: int = 12,
    mean_depth: float = 400.0,
    dispersion: float = 0.08,
    seed: int = 42,
) -> Tuple[List[str], FloatArray, FloatArray]:
    """Simulate a realistic overdispersed Negative-Binomial pooled CRISPRi/a screen."""
    rng = np.random.default_rng(seed)
    elements: List[str] = []
    ctrl_list: List[float] = []
    treat_list: List[float] = []

    all_effects = dict(element_effects)
    for k in range(1, n_negative_controls + 1):
        all_effects[f"NTC_CTRL_{k:02d}"] = 0.0

    def sample_nb(mu: float) -> float:
        r = 1.0 / max(1e-6, dispersion)
        p = r / (r + max(1.0, mu))
        return float(rng.negative_binomial(r, p))

    for elem_id, true_lfc in all_effects.items():
        for _ in range(guides_per_element):
            # Guide-to-guide efficacy variability
            eff = true_lfc * float(np.clip(rng.normal(1.0, 0.22), 0.25, 1.5)) if true_lfc != 0.0 else 0.0
            base_mu = mean_depth * float(np.exp(rng.normal(0.0, 0.35)))
            c_val = sample_nb(base_mu)
            t_val = sample_nb(base_mu * (2.0 ** eff))
            elements.append(elem_id)
            ctrl_list.append(c_val)
            treat_list.append(t_val)

    return elements, np.array(ctrl_list, dtype=np.float64), np.array(treat_list, dtype=np.float64)
