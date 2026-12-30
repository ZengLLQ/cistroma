"""Command-line interface for the Cistroma cis-regulatory epigenomics suite.

Provides 8 operational subcommands:
- ``demo``: End-to-end cis-regulatory epigenomics, CRISPRi/off, and audit showcase.
- ``chromatin``: Nucleosome partition mechanics, ATAC-seq peak calling, and HMM.
- ``motifs``: Exact PWM DP scanning, cooperative occupancy, ZOOPS EM, and footprints.
- ``design``: Chromatin-aware CRISPRi/a/off/on guide tiling, off-targets, and RRA screen.
- ``spread``: 1D chromatin mark spreading PDE + Gillespie SSA memory simulation.
- ``methylation``: WGBS Beta-Binomial DMRs, cell-type deconvolution, and epigenetic clock.
- ``circuit``: Activity-by-Contact wiring, dual-enhancer epistasis, and GRN ODEs.
- ``calibrate``: Bounded TRF + FIM calibration, Morris/Sobol UQ, and 8-point audit.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from .abc_model import compute_abc_links, compute_shadow_enhancer_redundancy
from .atac import call_atac_peaks, compute_atac_qc, simulate_atac_seq
from .calibration import calibrate_chromatin_kinetics, run_global_sensitivity_analysis
from .chromatin_kinetics import simulate_chromatin_gillespie_ssa, simulate_chromatin_spreading
from .circuits import simulate_cis_regulatory_circuit
from .epigenetic_clock import (
    deconvolve_cell_types_simplex,
    fit_epigenetic_clock,
    simulate_epigenetic_clock_cohort,
    simulate_methylation_deconvolution_benchmark,
)
from .footprinting import score_tf_footprint, segment_chromatin_hmm
from .genome import build_canonical_tf_library, generate_synthetic_locus
from .guides import VALID_MODALITIES, design_guides_for_element
from .invariants import run_invariant_suite
from .methylation import (
    call_dmr_regions,
    detect_differential_methylation_loci,
    simulate_wgbs_dataset,
)
from .motifs import (
    discover_motif_zoops_em,
    match_motif_against_library,
    scan_locus_motifs,
)
from .nucleosome import compute_locus_nucleosomes, compute_nucleosome_periodicity_spectrum
from .offtarget import OffTargetIndex, analyze_pooled_crispri_screen, simulate_pooled_screen
from .pipeline import export_guides_csv, export_summary_json, run_full_epigenomics_pipeline
from .viz import (
    render_abc_and_epistasis,
    render_chromatin_kymograph,
    render_footprint_profile,
    render_genome_browser,
    render_guide_tiling_table,
    render_invariant_audit,
    render_methylation_and_deconvolution,
    render_sobol_tornado,
)


def _cmd_demo(args: argparse.Namespace) -> int:
    res = run_full_epigenomics_pipeline(
        seed=args.seed,
        locus_length=6000 if args.quick else 10000,
        n_atac_fragments=8000 if args.quick else 16000,
        modality=args.modality,
        quick=args.quick,
    )
    print(render_genome_browser(res["locus"], res["nucleosome"], res["atac"], res["peaks"]))
    print()
    print(render_guide_tiling_table(res["guides"], max_rows=6))
    print()
    print(render_chromatin_kymograph(res["traj_crisproff"], n_rows=8))
    print()
    print(render_abc_and_epistasis(res["abc_links"], res["circuit"]))
    print()
    print(render_sobol_tornado(res["sobol"]))
    print()
    print(render_invariant_audit(res["invariants"]))
    if args.export_json:
        out = export_summary_json(res, Path(args.export_json))
        print(f"\nExported JSON telemetry to {out}")
    if args.export_csv:
        out_csv = export_guides_csv(res["guides"], Path(args.export_csv))
        print(f"Exported guide CSV table to {out_csv}")
    return 0


def _cmd_chromatin(args: argparse.Namespace) -> int:
    locus = generate_synthetic_locus(length=args.length, seed=args.seed)
    nuc = compute_locus_nucleosomes(locus, chemical_potential=args.mu)
    nrl, _, _ = compute_nucleosome_periodicity_spectrum(nuc.dyad_prob)
    atac = simulate_atac_seq(locus, nuc, n_fragments=args.fragments, seed=args.seed)
    peaks = call_atac_peaks(atac, chrom=locus.chrom)
    qc = compute_atac_qc(atac, peaks)
    hmm = segment_chromatin_hmm(locus, atac, nuc, bin_size=25, n_em_iters=10)

    print(render_genome_browser(locus, nuc, atac, peaks))
    print(
        f"\nNucleosome Partition: <N>={nuc.expected_nucleosomes:.2f}, lnZ={nuc.log_partition:.2f}, "
        f"NRL={nrl:.1f} bp"
    )
    print(
        f"ATAC QC: fragments={int(qc['total_fragments'])}, NFR={qc['nfr_fraction']:.3f}, "
        f"MonoNuc={qc['mono_nucleosome_fraction']:.3f}, TSS_enr={qc['tss_enrichment']:.2f}, "
        f"FRiP={qc['frip']:.3f}, peaks={int(qc['n_peaks'])}"
    )
    counts = {name: int((hmm.viterbi_states == i).sum()) for i, name in enumerate(hmm.state_names)}
    print(f"4-State Chromatin HMM bins: {counts} (final LL={hmm.log_likelihood_trace[-1]:.2f})")
    return 0


def _cmd_motifs(args: argparse.Namespace) -> int:
    tf_lib = build_canonical_tf_library()
    locus = generate_synthetic_locus(length=args.length, seed=args.seed, tf_library=tf_lib)
    nuc = compute_locus_nucleosomes(locus)
    atac = simulate_atac_seq(locus, nuc, n_fragments=12000, seed=args.seed)
    peaks = call_atac_peaks(atac, chrom=locus.chrom)
    hits = scan_locus_motifs(locus, tf_lib, nuc_profile=nuc, p_threshold=args.p_threshold)

    print(f"=== MOTIF SCAN & COOPERATIVE OCCUPANCY ({len(hits)} hits, p <= {args.p_threshold:.1e}) ===")
    for h in sorted(hits, key=lambda x: -x.occupancy)[:10]:
        print(
            f"  {h.tf_name:<6} [{h.start:5d},{h.end:5d}) ({h.strand}) seq={h.sequence:<15} "
            f"LO={h.log_odds_score:6.2f} p={h.p_value:.2e} occ={h.occupancy:.3f}"
        )

    tf_focus = args.tf if args.tf in tf_lib else "AP1"
    centers = [h.start + (h.end - h.start) // 2 for h in hits if h.tf_name == tf_focus]
    if not centers:
        centers = [pos + tf_lib[tf_focus].width // 2 for n, pos, _ in locus.planted_motifs if n == tf_focus]
    fp = score_tf_footprint(
        tf_focus, centers, tf_lib[tf_focus].width, locus.sequence, atac.cuts_shifted, peaks=peaks
    )
    print()
    print(render_footprint_profile(fp))

    peak_seqs = [locus.sequence[pk.interval.start : pk.interval.end] for pk in peaks if pk.interval.length >= 25]
    if peak_seqs:
        denovo, ll_hist, _ = discover_motif_zoops_em(peak_seqs, motif_width=7, n_iters=20, seed=args.seed)
        top_matches = match_motif_against_library(denovo, tf_lib)[:3]
        print(
            f"\nZOOPS EM De Novo Motif: consensus={denovo.consensus} (IC={denovo.information_content:.2f} bits, "
            f"iters={len(ll_hist)}, LL={ll_hist[-1]:.1f})"
        )
        for name, r_val, off, strand in top_matches:
            print(f"  Library Match: {name:<6} Pearson_r={r_val:.3f} offset={off:+d} ({strand})")
    return 0


def _cmd_design(args: argparse.Namespace) -> int:
    locus = generate_synthetic_locus(length=args.length, seed=args.seed)
    nuc = compute_locus_nucleosomes(locus)
    atac = simulate_atac_seq(locus, nuc, n_fragments=12000, seed=args.seed)
    ot_idx = OffTargetIndex(locus, nucleosome_profile=nuc)

    target = locus.promoters()[0]
    for elem in locus.elements:
        if elem.element_id == args.element:
            target = elem
            break

    guides = design_guides_for_element(
        locus,
        target,
        modality=args.modality,
        nucleosome_profile=nuc,
        atac_signal=atac.cuts_shifted,
        offtarget_scorer=ot_idx,
        top_k=args.top_k,
    )
    print(render_guide_tiling_table(guides, max_rows=args.top_k))
    if args.export_csv:
        out = export_guides_csv(guides, Path(args.export_csv))
        print(f"\nExported guide table to {out}")

    elems, c_cnt, t_cnt = simulate_pooled_screen(
        {"PROM_MYC": -2.3, "ENH_PROX": -1.4, "ENH_DIST": -0.8, "ENH_FAR": -0.2},
        seed=args.seed,
    )
    hits = analyze_pooled_crispri_screen(elems, c_cnt, t_cnt)
    print("\n=== POOLED CRISPRI ALPHA-RRA SCREEN TOP HITS ===")
    for sh in hits[:6]:
        print(
            f"  {sh.element_id:<14} n={sh.n_guides:2d} medLFC={sh.median_lfc:+6.2f} "
            f"RRA={sh.rra_score:.2e} FDR={sh.fdr_q:.2e} ({sh.direction})"
        )
    return 0


def _cmd_spread(args: argparse.Namespace) -> int:
    locus = generate_synthetic_locus(length=10000, seed=args.seed)
    traj = simulate_chromatin_spreading(
        locus=locus,
        modality=args.modality,
        total_days=args.days,
        washout_day=args.washout,
        n_nucleosomes=50,
    )
    print(render_chromatin_kymograph(traj, n_rows=10, field="repressed"))
    print()
    print(render_chromatin_kymograph(traj, n_rows=8, field="methylation"))

    if args.ssa:
        ssa = simulate_chromatin_gillespie_ssa(
            modality=args.modality,
            total_days=min(12.0, args.days),
            washout_day=min(4.0, args.washout),
            n_cells=16,
            seed=args.seed,
        )
        mean_end = float(ssa["single_cell_repressed_end"].mean())
        std_end = float(ssa["single_cell_repressed_end"].std())
        print(
            f"\nGillespie SSA Ensemble (n=16 cells): final core repression = {mean_end:.3f} +/- {std_end:.3f}"
        )
    return 0


def _cmd_methylation(args: argparse.Namespace) -> int:
    locus = generate_synthetic_locus(length=10000, seed=args.seed)
    wgbs = simulate_wgbs_dataset(locus=locus, n_cpgs=args.n_cpgs, seed=args.seed)
    sites, rho = detect_differential_methylation_loci(
        wgbs["positions"],  # type: ignore[arg-type]
        wgbs["ctrl_meth"],  # type: ignore[arg-type]
        wgbs["ctrl_total"],  # type: ignore[arg-type]
        wgbs["treat_meth"],  # type: ignore[arg-type]
        wgbs["treat_total"],  # type: ignore[arg-type]
    )
    dmrs = call_dmr_regions(sites)
    ref, bulk, _ = simulate_methylation_deconvolution_benchmark(seed=args.seed)
    deconv = deconvolve_cell_types_simplex(
        ref, bulk, ["CD4_T", "CD8_T", "B_Cell", "Monocyte", "NK_Cell"]
    )
    print(render_methylation_and_deconvolution(sites, dmrs, deconv))
    print(f"Estimated Beta-Binomial overdispersion rho = {rho:.4f}")

    x_clk, y_age, _ = simulate_epigenetic_clock_cohort(n_samples=70, seed=args.seed)
    clock = fit_epigenetic_clock(x_clk, y_age, seed=args.seed)
    print(
        f"Elastic-Net Epigenetic Clock: nonzero_CpGs={clock.n_nonzero_cpgs}, "
        f"Train R2={clock.train_r2:.3f} (MAE={clock.train_mae:.2f} yr), "
        f"5-fold CV R2={clock.cv_r2:.3f} (MAE={clock.cv_mae:.2f} yr)"
    )
    return 0


def _cmd_circuit(args: argparse.Namespace) -> int:
    locus = generate_synthetic_locus(length=12000, seed=args.seed)
    nuc = compute_locus_nucleosomes(locus)
    atac = simulate_atac_seq(locus, nuc, n_fragments=12000, seed=args.seed)
    abc_links = compute_abc_links(locus, atac=atac)
    redundancy = compute_shadow_enhancer_redundancy(abc_links)
    pert = {args.silence: 0.10} if args.silence else {"ENH_PROX": 0.10}
    circuit = simulate_cis_regulatory_circuit(
        locus, atac=atac, abc_links=abc_links, perturbations=pert, hours=args.hours
    )
    print(render_abc_and_epistasis(abc_links, circuit))
    print("\nShadow-Enhancer Redundancy Summary:")
    for gene, stats in redundancy.items():
        print(
            f"  {gene:<8}: effective_enhancers={stats['effective_enhancers']:.2f}, "
            f"entropy={stats['redundancy_entropy']:.3f}, top_share={stats['top_enhancer_share']:.3f}"
        )
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    calib = calibrate_chromatin_kinetics(
        seed=args.seed, max_nfev=18 if args.quick else 40
    )
    print(f"=== TRF + FISHER INFORMATION CALIBRATION (RMSE={calib.rmse:.4f}, R2={calib.r_squared:.4f}) ===")
    for name in calib.parameter_names:
        print(
            f"  {name:<18}: true={calib.true_values[name]:6.3f} | "
            f"est={calib.estimated_values[name]:6.3f} +/- {calib.std_errors[name]:5.3f} | "
            f"95% CI [{calib.ci95_low[name]:6.3f}, {calib.ci95_high[name]:6.3f}]"
        )
    print(f"  FIM condition number = {calib.fim_condition_number:.2e}")

    sobol = run_global_sensitivity_analysis(
        n_sobol_base=8 if args.quick else 16,
        n_morris_trajectories=4 if args.quick else 6,
        seed=args.seed,
    )
    print()
    print(render_sobol_tornado(sobol))
    print()
    checks = run_invariant_suite(seed=args.seed)
    print(render_invariant_audit(checks))
    return 0 if all(c.passed for c in checks) else 1


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level Cistroma CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="cistroma",
        description=(
            "Cis-regulatory epigenomics, chromatin-aware CRISPRi/CRISPRa/CRISPRoff guide "
            "scoring, nucleosome footprinting, DNA methylation, and enhancer-promoter simulator."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run full multi-subsystem epigenomics & CRISPR showcase")
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.add_argument("--modality", choices=list(VALID_MODALITIES), default="crisproff")
    p_demo.add_argument("--quick", action="store_true", help="Use compact grid for rapid execution")
    p_demo.add_argument("--export-json", type=str, default=None)
    p_demo.add_argument("--export-csv", type=str, default=None)
    p_demo.set_defaults(func=_cmd_demo)

    p_chr = sub.add_parser("chromatin", help="Nucleosome partition physics, ATAC peaks, and HMM")
    p_chr.add_argument("--seed", type=int, default=42)
    p_chr.add_argument("--length", type=int, default=10000)
    p_chr.add_argument("--fragments", type=int, default=14000)
    p_chr.add_argument("--mu", type=float, default=2.2)
    p_chr.set_defaults(func=_cmd_chromatin)

    p_mot = sub.add_parser("motifs", help="Exact PWM DP scanning, ZOOPS EM, and TF footprinting")
    p_mot.add_argument("--seed", type=int, default=42)
    p_mot.add_argument("--length", type=int, default=10000)
    p_mot.add_argument("--tf", type=str, default="AP1")
    p_mot.add_argument("--p-threshold", type=float, default=1e-3)
    p_mot.set_defaults(func=_cmd_motifs)

    p_des = sub.add_parser("design", help="Chromatin-aware CRISPRi/a/off/on guide design & RRA screen")
    p_des.add_argument("--seed", type=int, default=42)
    p_des.add_argument("--length", type=int, default=10000)
    p_des.add_argument("--modality", choices=list(VALID_MODALITIES), default="crispri")
    p_des.add_argument("--element", type=str, default="PROM_MYC")
    p_des.add_argument("--top-k", type=int, default=10)
    p_des.add_argument("--export-csv", type=str, default=None)
    p_des.set_defaults(func=_cmd_design)

    p_spr = sub.add_parser("spread", help="1D chromatin mark spreading and mitotic memory kinetics")
    p_spr.add_argument("--seed", type=int, default=42)
    p_spr.add_argument("--modality", choices=list(VALID_MODALITIES), default="crisproff")
    p_spr.add_argument("--days", type=float, default=18.0)
    p_spr.add_argument("--washout", type=float, default=5.0)
    p_spr.add_argument("--ssa", action="store_true", help="Also run Gillespie SSA single-cell ensemble")
    p_spr.set_defaults(func=_cmd_spread)

    p_met = sub.add_parser("methylation", help="WGBS Beta-Binomial DMRs, deconvolution, and clock")
    p_met.add_argument("--seed", type=int, default=42)
    p_met.add_argument("--n-cpgs", type=int, default=160)
    p_met.set_defaults(func=_cmd_methylation)

    p_cir = sub.add_parser("circuit", help="ABC enhancer-promoter wiring, epistasis, and GRN ODEs")
    p_cir.add_argument("--seed", type=int, default=42)
    p_cir.add_argument("--hours", type=float, default=48.0)
    p_cir.add_argument("--silence", type=str, default="ENH_PROX")
    p_cir.set_defaults(func=_cmd_circuit)

    p_cal = sub.add_parser("calibrate", help="TRF+FIM calibration, Sobol UQ, and 8-point invariant audit")
    p_cal.add_argument("--seed", type=int, default=42)
    p_cal.add_argument("--quick", action="store_true")
    p_cal.set_defaults(func=_cmd_calibrate)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point for ``cistroma`` CLI and ``python -m cistroma``."""
    parser = build_parser()
    args: argparse.Namespace = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
