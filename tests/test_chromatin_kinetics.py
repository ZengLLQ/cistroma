"""Tests for 1D chromatin mark spreading, CTCF barriers, mitotic memory, and Gillespie SSA."""

from __future__ import annotations

import numpy as np

from cistroma.chromatin_kinetics import (
    ChromatinKineticsParams,
    simulate_chromatin_gillespie_ssa,
    simulate_chromatin_spreading,
)
from cistroma.genome import generate_synthetic_locus


def test_chromatin_simplex_conservation_and_bounds() -> None:
    locus = generate_synthetic_locus(length=8000, seed=71)
    traj = simulate_chromatin_spreading(
        locus=locus,
        modality="crisproff",
        total_days=16.0,
        washout_day=4.5,
        n_nucleosomes=40,
    )
    total = traj.active + traj.unmodified + traj.repressed
    assert np.allclose(total, 1.0, atol=1e-9)
    assert np.all((traj.active >= 0.0) & (traj.active <= 1.0))
    assert np.all((traj.repressed >= 0.0) & (traj.repressed <= 1.0))
    assert np.all((traj.methylation >= 0.0) & (traj.methylation <= 1.0))
    assert traj.cell_divisions >= 10


def test_crisproff_heritable_memory_exceeds_transient_crispri() -> None:
    locus = generate_synthetic_locus(length=8000, seed=73)
    traj_i = simulate_chromatin_spreading(
        locus=locus, modality="crispri", total_days=16.0, washout_day=4.0, n_nucleosomes=36
    )
    traj_off = simulate_chromatin_spreading(
        locus=locus, modality="crisproff", total_days=16.0, washout_day=4.0, n_nucleosomes=36
    )
    # CRISPRoff couples H3K9me3 + CpG DNA methylation -> dramatically longer memory
    assert traj_off.silenced_fraction_end > traj_i.silenced_fraction_end + 0.20
    assert traj_off.memory_half_life_days > traj_i.memory_half_life_days


def test_crispron_reactivates_silenced_methylated_locus() -> None:
    locus = generate_synthetic_locus(length=8000, seed=75)
    traj_on = simulate_chromatin_spreading(
        locus=locus, modality="crispron", total_days=14.0, washout_day=5.0, n_nucleosomes=36
    )
    # Starts silenced (~0.76) and transitions to active demethylated chromatin
    core = slice(len(traj_on.positions_bp) // 2 - 2, len(traj_on.positions_bp) // 2 + 3)
    assert float(np.mean(traj_on.repressed[0, core])) > 0.65
    assert traj_on.silenced_fraction_end < 0.35
    assert float(np.mean(traj_on.active[-1, core])) > float(np.mean(traj_on.active[0, core])) + 0.30


def test_ctcf_insulator_attenuates_heterochromatin_leakage() -> None:
    p_strong = ChromatinKineticsParams(ctcf_permeability=0.04)
    p_weak = ChromatinKineticsParams(ctcf_permeability=0.85)
    traj_strong = simulate_chromatin_spreading(
        locus=None, modality="crisproff", total_days=10.0, washout_day=6.0, n_nucleosomes=36, params=p_strong
    )
    traj_weak = simulate_chromatin_spreading(
        locus=None, modality="crisproff", total_days=10.0, washout_day=6.0, n_nucleosomes=36, params=p_weak
    )
    assert traj_strong.boundary_leakage < traj_weak.boundary_leakage


def test_gillespie_ssa_ensemble_matches_mean_field_direction() -> None:
    ssa_off = simulate_chromatin_gillespie_ssa(
        n_nucleosomes=20,
        target_idx=10,
        ctcf_indices=(5, 15),
        modality="crisproff",
        total_days=10.0,
        washout_day=4.0,
        n_cells=24,
        seed=79,
    )
    ssa_i = simulate_chromatin_gillespie_ssa(
        n_nucleosomes=20,
        target_idx=10,
        ctcf_indices=(5, 15),
        modality="crispri",
        total_days=10.0,
        washout_day=4.0,
        n_cells=24,
        seed=79,
    )
    # Exact simplex conservation in SSA ensemble averages
    tot = ssa_off["active_mean"] + ssa_off["unmodified_mean"] + ssa_off["repressed_mean"]
    assert np.allclose(tot, 1.0, atol=1e-9)
    assert float(np.mean(ssa_off["single_cell_repressed_end"])) > float(
        np.mean(ssa_i["single_cell_repressed_end"])
    ) + 0.15
