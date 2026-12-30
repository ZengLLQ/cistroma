"""Enhancer-Promoter Activity-by-Contact (ABC) modeling and redundancy analysis.

Implements the Fulco / Nasser (Nature Genetics 2019 / Nature 2021) Activity-by-
Contact (ABC) model of cis-regulatory enhancer-gene targeting:

.. math::
    A_e = \\sqrt{\\text{ATAC}_e \\cdot \\text{H3K27ac}_e}, \\qquad
    C_{e,g} = \\left(\\max(d_{e,g}, d_0)\\right)^{-\\gamma}
              \\prod_{b \\in \\text{CTCF}(e, g)} (1 - \\eta_b),

.. math::
    \\text{ABC}_{e,g} = \\frac{A_e \\cdot C_{e,g}}{\\sum_{e' \\in \\mathcal{W}(g)} A_{e'} \\cdot C_{e',g}}

Guarantees exact per-promoter normalization ``sum_e ABC_{e,g} == 1.0`` across
all active regulatory elements within the promoter window, predicts quantitative
CRISPRi enhancer-silencing log2 fold changes, and computes a Shannon-entropy
shadow-enhancer redundancy index per gene.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from .models import ABCLink, ATACDataset, FloatArray, Locus, RegulatoryElement


def compute_element_activity(
    element: RegulatoryElement,
    atac: Optional[ATACDataset] = None,
    chromatin_repression: Optional[FloatArray] = None,
    lattice_positions: Optional[FloatArray] = None,
) -> float:
    """Compute geometric-mean enhancer/promoter activity ``A_e = sqrt(ATAC * H3K27ac)``.

    If a chromatin repression profile ``R(x)`` (e.g. post-CRISPRi/CRISPRoff H3K9me3
    spreading) is supplied, scales effective activity by ``(1 - R_e)``.
    """
    if atac is not None:
        lo, hi = element.interval.start, element.interval.end
        mean_cuts = float(np.mean(atac.cuts_shifted[lo:hi])) if hi > lo else 0.0
        global_mean = max(1e-6, float(np.mean(atac.cuts_shifted)))
        atac_score = max(0.05, mean_cuts / global_mean)
    else:
        atac_score = max(0.05, 3.0 * element.activity)

    h3k27ac = max(0.05, element.h3k27ac)
    activity = float(np.sqrt(atac_score * h3k27ac))

    if chromatin_repression is not None and lattice_positions is not None and len(lattice_positions) > 0:
        in_elem = (lattice_positions >= element.interval.start) & (lattice_positions <= element.interval.end)
        if np.any(in_elem):
            rep = float(np.mean(chromatin_repression[in_elem]))
        else:
            nearest = int(np.argmin(np.abs(lattice_positions - element.interval.midpoint)))
            rep = float(chromatin_repression[nearest])
        activity *= float(np.clip(1.0 - rep, 0.02, 1.0))

    return float(max(1e-6, activity))


def compute_3d_contact_probability(
    pos_a: int,
    pos_b: int,
    insulators: Sequence[RegulatoryElement],
    contact_exponent: float = 0.87,
    min_distance_bp: float = 500.0,
) -> Tuple[float, float]:
    """Compute power-law 3D contact probability attenuated by intervening CTCF insulators.

    Returns:
        Tuple ``(contact_probability, cumulative_insulation_factor)`` where
        ``cumulative_insulation_factor`` lies in ``(0, 1]`` (1.0 when uninsulated).
    """
    dist = max(min_distance_bp, float(abs(pos_a - pos_b)))
    base_contact = float((dist / 1000.0) ** (-contact_exponent))

    lo, hi = (pos_a, pos_b) if pos_a <= pos_b else (pos_b, pos_a)
    ins_factor = 1.0
    for ins in insulators:
        mid = ins.interval.midpoint
        if lo < mid < hi:
            ins_factor *= float(np.clip(1.0 - ins.insulation_strength, 0.05, 1.0))

    return float(base_contact * ins_factor), float(ins_factor)


def compute_abc_links(
    locus: Locus,
    atac: Optional[ATACDataset] = None,
    contact_exponent: float = 0.87,
    min_distance_bp: float = 500.0,
    include_promoter_self: bool = True,
    silenced_elements: Optional[Dict[str, float]] = None,
    # Scale promoter self-activity so distal enhancers drive the majority of ABC weight
    promoter_self_weight: float = 0.30,
) -> List[ABCLink]:
    """Compute normalized Activity-by-Contact (ABC) scores for every enhancer-promoter pair.

    Args:
        locus: Annotated cis-regulatory ``Locus``.
        atac: Optional ``ATACDataset`` for empirical ATAC openness.
        contact_exponent: Polymer 3D contact decay exponent ``gamma`` (default 0.87).
        min_distance_bp: Distance floor preventing singularity at self-promoter contact.
        include_promoter_self: Whether each promoter contributes basal self-activity
            to the ABC denominator.
        silenced_elements: Optional map ``element_id -> fractional_silencing in [0, 1]``
            to model enhancer CRISPRi/CRISPRoff knockdown.

    Returns:
        List of ``ABCLink`` sorted by ``(gene_name, -abc_score)``. For every gene,
        the sum of ``abc_score`` across all candidate elements equals exactly 1.0.
    """
    promoters = locus.promoters()
    enhancers = locus.enhancers()
    insulators = locus.insulators()
    knockdown = silenced_elements if silenced_elements is not None else {}

    all_links: List[ABCLink] = []
    for prom in promoters:
        gene = prom.target_gene or prom.element_id
        prom_anchor = prom.tss if prom.tss is not None else prom.interval.midpoint
        candidates: List[RegulatoryElement] = list(enhancers)
        if include_promoter_self:
            candidates.append(prom)

        raw_rows: List[Tuple[RegulatoryElement, int, float, float, float, float]] = []
        denom = 0.0
        for elem in candidates:
            act = compute_element_activity(elem, atac=atac)
            if elem.kind == "promoter":
                act *= promoter_self_weight
            kd = float(np.clip(knockdown.get(elem.element_id, 0.0), 0.0, 0.99))
            act_eff = act * (1.0 - kd)
            elem_anchor = elem.tss if (elem.kind == "promoter" and elem.tss is not None) else elem.interval.midpoint
            dist = abs(elem_anchor - prom_anchor)
            contact, ins_factor = compute_3d_contact_probability(
                elem_anchor,
                prom_anchor,
                insulators=insulators,
                contact_exponent=contact_exponent,
                min_distance_bp=min_distance_bp,
            )
            num = act_eff * contact
            denom += num
            raw_rows.append((elem, dist, act_eff, contact, ins_factor, num))

        denom = max(1e-12, denom)
        gene_links: List[ABCLink] = []
        for elem, dist, act_eff, contact, ins_factor, num in raw_rows:
            abc = float(num / denom)
            # Predicted log2 fold change upon 90% CRISPRi silencing of this single element
            rem_frac = max(0.05, 1.0 - 0.90 * abc)
            pred_lfc = float(np.log2(rem_frac))
            gene_links.append(
                ABCLink(
                    enhancer_id=elem.element_id,
                    promoter_id=prom.element_id,
                    gene_name=gene,
                    distance_bp=int(dist),
                    activity=act_eff,
                    contact=contact,
                    insulation_factor=ins_factor,
                    abc_score=abc,
                    predicted_lfc_crispri=pred_lfc,
                )
            )
        gene_links.sort(key=lambda lk: -lk.abc_score)
        all_links.extend(gene_links)

    return all_links


def compute_shadow_enhancer_redundancy(abc_links: Sequence[ABCLink]) -> Dict[str, Dict[str, float]]:
    """Quantify enhancer redundancy per gene via normalized Shannon entropy and effective N.

    A gene controlled by a single dominant enhancer has redundancy index near 0
    (effective enhancers ~ 1), whereas a gene buffered by multiple co-equal
    shadow enhancers exhibits normalized entropy near 1 and higher effective N.
    """
    by_gene: Dict[str, List[ABCLink]] = {}
    for link in abc_links:
        if link.enhancer_id == link.promoter_id:
            continue
        by_gene.setdefault(link.gene_name, []).append(link)

    summary: Dict[str, Dict[str, float]] = {}
    for gene, links in by_gene.items():
        weights = np.array([lk.abc_score for lk in links], dtype=np.float64)
        total = float(np.sum(weights))
        if total <= 1e-12 or len(weights) == 0:
            summary[gene] = {"effective_enhancers": 0.0, "redundancy_entropy": 0.0, "top_enhancer_share": 0.0}
            continue
        p = weights / total
        p_nz = p[p > 1e-12]
        entropy = float(-np.sum(p_nz * np.log(p_nz)))
        eff_n = float(np.exp(entropy))
        norm_ent = entropy / float(np.log(len(weights))) if len(weights) > 1 else 0.0
        summary[gene] = {
            "effective_enhancers": eff_n,
            "redundancy_entropy": float(np.clip(norm_ent, 0.0, 1.0)),
            "top_enhancer_share": float(np.max(p)),
        }
    return summary
