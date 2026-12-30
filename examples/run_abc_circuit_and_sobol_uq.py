"""Example 4: ABC enhancer-promoter circuits, TRF+FIM calibration, and Sobol UQ.

Demonstrates:
1. Activity-by-Contact (ABC) enhancer-gene wiring with CTCF insulation and
   shadow-enhancer redundancy Shannon entropy,
2. Coupled multi-gene Shea-Ackers ODE simulation of single and combinatorial
   dual-enhancer CRISPRi epistasis plus transcriptional bursting Fano factors,
3. Bounded TRF nonlinear least squares + Fisher Information covariance recovery,
4. Morris elementary effects + Jansen-Saltelli Sobol global sensitivity indices,
5. Full 8-point physical and statistical invariant audit.
"""

from __future__ import annotations

from cistroma.abc_model import compute_abc_links, compute_shadow_enhancer_redundancy
from cistroma.atac import simulate_atac_seq
from cistroma.calibration import calibrate_chromatin_kinetics, run_global_sensitivity_analysis
from cistroma.circuits import simulate_cis_regulatory_circuit
from cistroma.genome import generate_synthetic_locus
from cistroma.invariants import run_invariant_suite
from cistroma.nucleosome import compute_locus_nucleosomes
from cistroma.viz import (
    render_abc_and_epistasis,
    render_invariant_audit,
    render_sobol_tornado,
)


def main() -> None:
    locus = generate_synthetic_locus(length=12000, seed=404)
    nuc = compute_locus_nucleosomes(locus)
    atac = simulate_atac_seq(locus, nuc, n_fragments=12000, seed=404)
    abc_links = compute_abc_links(locus, atac=atac)
    redundancy = compute_shadow_enhancer_redundancy(abc_links)

    circuit = simulate_cis_regulatory_circuit(
        locus,
        atac=atac,
        abc_links=abc_links,
        perturbations={"ENH_PROX": 0.10, "ENH_DIST": 0.50},
        hours=48.0,
    )
    print(render_abc_and_epistasis(abc_links, circuit))
    print("\nShadow-Enhancer Redundancy:")
    for gene, st in redundancy.items():
        print(
            f"  {gene:<8}: eff_N={st['effective_enhancers']:.2f}, "
            f"entropy={st['redundancy_entropy']:.3f}, top_share={st['top_enhancer_share']:.3f}"
        )

    calib = calibrate_chromatin_kinetics(seed=404, max_nfev=25)
    print(f"\n=== TRF + FIM CALIBRATION (RMSE={calib.rmse:.4f}, R2={calib.r_squared:.4f}) ===")
    for p_name in calib.parameter_names:
        print(
            f"  {p_name:<18}: true={calib.true_values[p_name]:6.3f}, "
            f"est={calib.estimated_values[p_name]:6.3f} +/- {calib.std_errors[p_name]:5.3f}"
        )

    sobol = run_global_sensitivity_analysis(n_sobol_base=8, n_morris_trajectories=4, seed=404)
    print()
    print(render_sobol_tornado(sobol))
    print()
    checks = run_invariant_suite(seed=404)
    print(render_invariant_audit(checks))


if __name__ == "__main__":
    main()
