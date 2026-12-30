"""Example 2: Chromatin-aware CRISPRi/CRISPRa/CRISPRoff guide design & pooled RRA screen.

Demonstrates:
1. Tiling candidate SpCas9 spacers across an active promoter across three
   epigenetic modalities (CRISPRi, CRISPRa, CRISPRoff),
2. Pigeonhole 4-partition k-mer off-target indexing with CFD, MIT, and
   chromatin-weighted specificity scoring,
3. Contrasting optimal TSS targeting windows across effectors, and
4. Pooled CRISPRi perturbation screen analysis using median-ratio normalization
   and exact beta-order-statistic alpha-RRA hit calling.
"""

from __future__ import annotations

from cistroma.atac import simulate_atac_seq
from cistroma.genome import generate_synthetic_locus
from cistroma.guides import design_guides_for_element
from cistroma.nucleosome import compute_locus_nucleosomes
from cistroma.offtarget import (
    OffTargetIndex,
    analyze_pooled_crispri_screen,
    simulate_pooled_screen,
)
from cistroma.viz import render_guide_tiling_table


def main() -> None:
    locus = generate_synthetic_locus(length=10000, seed=202)
    nuc = compute_locus_nucleosomes(locus, chemical_potential=2.2)
    atac = simulate_atac_seq(locus, nuc, n_fragments=14000, seed=202)
    ot_index = OffTargetIndex(locus, nucleosome_profile=nuc)
    prom = locus.promoters()[0]

    for modality in ("crispri", "crispra", "crisproff"):
        guides = design_guides_for_element(
            locus,
            prom,
            modality=modality,
            nucleosome_profile=nuc,
            atac_signal=atac.cuts_shifted,
            offtarget_scorer=ot_index,
            top_k=5,
        )
        print(render_guide_tiling_table(guides, max_rows=5))
        if guides:
            top = guides[0]
            print(
                f"  -> Top {modality.upper()} guide: {top.spacer}-{top.pam} "
                f"(dTSS={top.tss_distance:+d} bp, dG_hyb={top.delta_g_hybrid:.1f} kcal/mol, "
                f"CpG_dur={top.cpg_durability_score:.3f}, off_targets={top.off_target_count})\n"
            )

    elems, ctrl_c, treat_c = simulate_pooled_screen(
        {
            "PROM_MYC": -2.6,
            "ENH_PROX": -1.7,
            "ENH_DIST": -1.0,
            "ENH_FAR": -0.3,
        },
        guides_per_element=6,
        n_negative_controls=12,
        seed=202,
    )
    screen_hits = analyze_pooled_crispri_screen(elems, ctrl_c, treat_c)
    print("=== POOLED CRISPRI ALPHA-RRA SCREEN RESULTS ===")
    for hit in screen_hits[:8]:
        print(
            f"  {hit.element_id:<14} | guides={hit.n_guides:2d} | medLFC={hit.median_lfc:+6.2f} | "
            f"RRA={hit.rra_score:.2e} | FDR_q={hit.fdr_q:.2e} | {hit.direction}"
        )


if __name__ == "__main__":
    main()
