"""Example 1: Statistical-mechanical nucleosome positioning, ATAC-seq & TF footprinting.

Demonstrates:
1. Synthetic cis-regulatory locus generation with CpG islands and planted TF motifs,
2. Exact 1D grand-canonical Tonks-gas nucleosome partition function & derivative check,
3. Biophysical paired-end ATAC-seq simulation, MACS2-style peak calling, and QC,
4. 4-state chromatin Hidden Markov Model segmentation (Baum-Welch + Viterbi),
5. TOBIAS-style Tn5 bias-corrected TF footprinting and ZOOPS EM de novo motif discovery.
"""

from __future__ import annotations

from cistroma.atac import call_atac_peaks, compute_atac_qc, simulate_atac_seq
from cistroma.footprinting import score_tf_footprint, segment_chromatin_hmm
from cistroma.genome import build_canonical_tf_library, generate_synthetic_locus
from cistroma.motifs import (
    discover_motif_zoops_em,
    match_motif_against_library,
    scan_locus_motifs,
)
from cistroma.nucleosome import (
    compute_locus_nucleosomes,
    compute_nucleosome_periodicity_spectrum,
    verify_partition_derivative,
)
from cistroma.viz import render_footprint_profile, render_genome_browser


def main() -> None:
    tf_lib = build_canonical_tf_library()
    locus = generate_synthetic_locus(length=10000, seed=101, tf_library=tf_lib)

    nuc = compute_locus_nucleosomes(locus, chemical_potential=2.2)
    exp_n, deriv_n, rel_err = verify_partition_derivative(
        nuc.binding_energy, locus.length, footprint=nuc.footprint, chemical_potential=2.2
    )
    nrl, _, _ = compute_nucleosome_periodicity_spectrum(nuc.dyad_prob)

    atac = simulate_atac_seq(locus, nuc, n_fragments=15000, seed=101)
    peaks = call_atac_peaks(atac, chrom=locus.chrom)
    qc = compute_atac_qc(atac, peaks)
    hmm = segment_chromatin_hmm(locus, atac, nuc, bin_size=25, n_em_iters=10)

    print(render_genome_browser(locus, nuc, atac, peaks))
    print(
        f"\nPartition Identity Check: <N>={exp_n:.3f} vs d(lnZ)/dmu={deriv_n:.3f} "
        f"(rel_err={rel_err:.2e}), Dominant NRL={nrl:.1f} bp"
    )
    print(
        f"ATAC-seq QC: NFR={qc['nfr_fraction']:.3f}, MonoNuc={qc['mono_nucleosome_fraction']:.3f}, "
        f"TSS_Enr={qc['tss_enrichment']:.2f}, FRiP={qc['frip']:.3f}, Peaks={int(qc['n_peaks'])}"
    )
    print(f"HMM EM converged in {len(hmm.log_likelihood_trace)} steps (LL={hmm.log_likelihood_trace[-1]:.2f})")

    hits = scan_locus_motifs(locus, tf_lib, nuc_profile=nuc, p_threshold=1e-3)
    ap1_centers = [h.start + (h.end - h.start) // 2 for h in hits if h.tf_name == "AP1"]
    fp = score_tf_footprint("AP1", ap1_centers, tf_lib["AP1"].width, locus.sequence, atac.cuts_shifted, peaks=peaks)
    print()
    print(render_footprint_profile(fp))

    peak_seqs = [locus.sequence[pk.interval.start : pk.interval.end] for pk in peaks if pk.interval.length >= 30]
    if peak_seqs:
        denovo, _, _ = discover_motif_zoops_em(peak_seqs, motif_width=7, n_iters=20, seed=101)
        top_tf, best_r, off, strand = match_motif_against_library(denovo, tf_lib)[0]
        print(
            f"\nZOOPS EM De Novo Motif: {denovo.consensus} (IC={denovo.information_content:.2f} bits) "
            f"-> Top Library Match: {top_tf} (r={best_r:.3f}, offset={off:+d}, strand={strand})"
        )


if __name__ == "__main__":
    main()
