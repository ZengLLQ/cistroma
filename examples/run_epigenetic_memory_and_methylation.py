"""Example 3: Epigenetic spreading memory (CRISPRi vs CRISPRoff vs CRISPRon) & WGBS.

Demonstrates:
1. 1D cooperative H3K9me3/H3K27ac/5mC spreading ODE across mitotic divisions
   showing transient CRISPRi decay vs. durable bistable CRISPRoff silencing
   vs. TET1-driven CRISPRon reactivation,
2. Exact single-cell Gillespie SSA ensemble verification of repression memory,
3. Two-condition WGBS Beta-Binomial empirical-Bayes DML/DMR calling,
4. Simplex cell-type methylation deconvolution and Elastic-Net epigenetic clock.
"""

from __future__ import annotations

from cistroma.chromatin_kinetics import (
    simulate_chromatin_gillespie_ssa,
    simulate_chromatin_spreading,
)
from cistroma.epigenetic_clock import (
    deconvolve_cell_types_simplex,
    fit_epigenetic_clock,
    simulate_epigenetic_clock_cohort,
    simulate_methylation_deconvolution_benchmark,
)
from cistroma.genome import generate_synthetic_locus
from cistroma.methylation import (
    call_dmr_regions,
    detect_differential_methylation_loci,
    simulate_wgbs_dataset,
)
from cistroma.viz import render_chromatin_kymograph, render_methylation_and_deconvolution


def main() -> None:
    locus = generate_synthetic_locus(length=10000, seed=303)

    traj_i = simulate_chromatin_spreading(
        locus, modality="crispri", total_days=18.0, washout_day=4.5, n_nucleosomes=48
    )
    traj_off = simulate_chromatin_spreading(
        locus, modality="crisproff", total_days=18.0, washout_day=4.5, n_nucleosomes=48
    )
    traj_on = simulate_chromatin_spreading(
        locus, modality="crispron", total_days=18.0, washout_day=4.5, n_nucleosomes=48
    )

    print(render_chromatin_kymograph(traj_off, n_rows=8, field="repressed"))
    print()
    print("Epigenetic Memory Comparison (18 days, washout at day 4.5):")
    print(
        f"  CRISPRi   (KRAB only)      : final_rep={traj_i.silenced_fraction_end:.3f}, "
        f"t1/2={traj_i.memory_half_life_days:.2f} d"
    )
    print(
        f"  CRISPRoff (KRAB+DNMT3A-3L) : final_rep={traj_off.silenced_fraction_end:.3f}, "
        f"t1/2={traj_off.memory_half_life_days:.2f} d"
    )
    print(
        f"  CRISPRon  (TET1+VP64)      : final_rep={traj_on.silenced_fraction_end:.3f} "
        "(reactivated active chromatin)"
    )

    ssa = simulate_chromatin_gillespie_ssa(
        modality="crisproff", total_days=10.0, washout_day=4.0, n_cells=16, seed=303
    )
    print(
        f"  Gillespie SSA (16 cells)   : final_rep={float(ssa['single_cell_repressed_end'].mean()):.3f} "
        f"+/- {float(ssa['single_cell_repressed_end'].std()):.3f}\n"
    )

    wgbs = simulate_wgbs_dataset(locus=locus, n_cpgs=150, seed=303)
    sites, rho = detect_differential_methylation_loci(
        wgbs["positions"],  # type: ignore[arg-type]
        wgbs["ctrl_meth"],  # type: ignore[arg-type]
        wgbs["ctrl_total"],  # type: ignore[arg-type]
        wgbs["treat_meth"],  # type: ignore[arg-type]
        wgbs["treat_total"],  # type: ignore[arg-type]
    )
    dmrs = call_dmr_regions(sites)

    ref, bulk, true_mix = simulate_methylation_deconvolution_benchmark(seed=303)
    deconv = deconvolve_cell_types_simplex(ref, bulk, ["CD4_T", "CD8_T", "B_Cell", "Monocyte", "NK_Cell"])
    print(render_methylation_and_deconvolution(sites, dmrs, deconv))
    max_mix_err = max(abs(deconv.estimated_proportions[k] - true_mix[k]) for k in true_mix)
    print(f"Estimated WGBS Beta-Binomial rho={rho:.4f} | Max deconvolution error={max_mix_err:.4f}")

    x_clk, ages, _ = simulate_epigenetic_clock_cohort(n_samples=75, seed=303)
    clock = fit_epigenetic_clock(x_clk, ages, seed=303)
    print(
        f"Elastic-Net Epigenetic Clock: nonzero_CpGs={clock.n_nonzero_cpgs}, "
        f"CV_R2={clock.cv_r2:.3f}, CV_MAE={clock.cv_mae:.2f} years"
    )


if __name__ == "__main__":
    main()
