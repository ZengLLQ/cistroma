"""Tests for Activity-by-Contact (ABC) enhancer wiring, GRN ODEs, epistasis, and bursting."""

from __future__ import annotations

import numpy as np

from cistroma.abc_model import (
    compute_3d_contact_probability,
    compute_abc_links,
    compute_shadow_enhancer_redundancy,
)
from cistroma.atac import simulate_atac_seq
from cistroma.circuits import (
    CircuitParams,
    compute_enhancer_drive,
    compute_telegraph_fano_factor,
    simulate_cis_regulatory_circuit,
)
from cistroma.genome import generate_synthetic_locus
from cistroma.nucleosome import compute_locus_nucleosomes


def test_abc_normalization_and_ctcf_insulation() -> None:
    locus = generate_synthetic_locus(length=12000, seed=91)
    nuc = compute_locus_nucleosomes(locus)
    atac = simulate_atac_seq(locus, nuc, n_fragments=12000, seed=91)
    links = compute_abc_links(locus, atac=atac)

    # Exact per-gene probability normalization
    totals: dict[str, float] = {}
    for lk in links:
        totals[lk.gene_name] = totals.get(lk.gene_name, 0.0) + lk.abc_score
    assert len(totals) == 2
    for gene, tot in totals.items():
        assert abs(tot - 1.0) < 1e-9, f"ABC sum for {gene} = {tot}"

    # CTCF insulator between ENH_FAR and PROM_MYC must attenuate 3D contact vs same-TAD ENH_PROX
    myc_links = {lk.enhancer_id: lk for lk in links if lk.gene_name == "MYC"}
    assert myc_links["ENH_FAR"].insulation_factor < myc_links["ENH_PROX"].insulation_factor
    assert myc_links["ENH_PROX"].abc_score > myc_links["ENH_FAR"].abc_score

    # Direct contact comparison with and without insulator
    c_no_ins, f_no = compute_3d_contact_probability(2000, 6000, insulators=[])
    c_ins, f_ins = compute_3d_contact_probability(2000, 6000, insulators=locus.insulators())
    assert f_no == 1.0 and c_ins <= c_no_ins and f_ins <= 1.0


def test_shadow_enhancer_redundancy_bounds() -> None:
    locus = generate_synthetic_locus(length=12000, seed=93)
    links = compute_abc_links(locus)
    red = compute_shadow_enhancer_redundancy(links)
    assert "MYC" in red
    assert 1.0 <= red["MYC"]["effective_enhancers"] <= 3.01
    assert 0.0 <= red["MYC"]["redundancy_entropy"] <= 1.0


def test_cis_regulatory_circuit_perturbation_and_epistasis() -> None:
    locus = generate_synthetic_locus(length=12000, seed=95)
    nuc = compute_locus_nucleosomes(locus)
    atac = simulate_atac_seq(locus, nuc, n_fragments=12000, seed=95)
    links = compute_abc_links(locus, atac=atac)

    # Silencing ENH_PROX reduces MYC expression
    sim_kd = simulate_cis_regulatory_circuit(
        locus, atac=atac, abc_links=links, perturbations={"ENH_PROX": 0.05}, hours=48.0
    )
    assert sim_kd.relative_expression["MYC"] < 0.92
    assert np.all(sim_kd.mrna_perturbed >= 0.0)
    assert np.all(sim_kd.protein_perturbed >= 0.0)

    # Activating ENH_PROX via CRISPRa increases MYC expression
    sim_act = simulate_cis_regulatory_circuit(
        locus, atac=atac, abc_links=links, perturbations={"ENH_PROX": 2.0}, hours=48.0
    )
    assert sim_act.relative_expression["MYC"] > 1.03

    # Dual-enhancer epistasis matrix is symmetric with negative single-knockdown diagonals
    epi = sim_kd.epistasis_matrix
    assert epi.shape == (3, 3)
    assert np.allclose(epi, epi.T, atol=1e-12)
    assert np.all(np.diag(epi) < 0.0)

    # Telegraph Fano factor is strictly super-Poissonian (> 1.0)
    p = CircuitParams()
    assert compute_telegraph_fano_factor(0.5, p) > 1.0
    myc_links = [lk for lk in links if lk.gene_name == "MYC"]
    assert compute_enhancer_drive(myc_links, {"ENH_PROX": 0.0}) < compute_enhancer_drive(myc_links)
