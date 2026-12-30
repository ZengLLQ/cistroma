"""Tests for TRF+FIM calibration, Morris/Sobol UQ, 8 invariants, ASCII viz, and CLI."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from cistroma.calibration import calibrate_chromatin_kinetics, run_global_sensitivity_analysis
from cistroma.cli import main as cli_main
from cistroma.invariants import run_invariant_suite
from cistroma.pipeline import export_guides_csv, export_summary_json, run_full_epigenomics_pipeline
from cistroma.viz import (
    assert_pure_ascii,
    render_abc_and_epistasis,
    render_chromatin_kymograph,
    render_footprint_profile,
    render_genome_browser,
    render_guide_tiling_table,
    render_invariant_audit,
    render_methylation_and_deconvolution,
    render_sobol_tornado,
)


def test_trf_fim_calibration_recovers_kinetics() -> None:
    report = calibrate_chromatin_kinetics(noise_std=0.008, seed=111, max_nfev=30)
    assert report.r_squared > 0.90
    assert report.rmse < 0.04
    assert report.fim_condition_number > 0.0
    for name in report.parameter_names:
        assert report.std_errors[name] >= 0.0
        assert report.ci95_low[name] <= report.ci95_high[name]


def test_morris_and_sobol_global_sensitivity_bounds() -> None:
    sobol = run_global_sensitivity_analysis(n_sobol_base=8, n_morris_trajectories=4, seed=113)
    assert sobol.n_samples == 8 * (5 + 2)
    assert sobol.output_std > 0.0
    for name in sobol.parameter_names:
        assert 0.0 <= sobol.sobol_s1[name] <= 1.0
        assert 0.0 <= sobol.sobol_st[name] <= 1.0
        assert sobol.morris_mu_star[name] >= 0.0


def test_all_eight_system_invariants_pass() -> None:
    checks = run_invariant_suite(seed=42)
    assert len(checks) == 8
    failed = [c for c in checks if not c.passed]
    assert not failed, f"Failed invariants: {failed}"


def test_full_pipeline_ascii_visualizers_and_exports(tmp_path: Path) -> None:
    res = run_full_epigenomics_pipeline(seed=42, locus_length=5500, n_atac_fragments=6000, quick=True)
    renders = [
        render_genome_browser(res["locus"], res["nucleosome"], res["atac"], res["peaks"]),
        render_footprint_profile(res["ap1_footprint"]),
        render_guide_tiling_table(res["guides"]),
        render_chromatin_kymograph(res["traj_crisproff"], field="repressed"),
        render_chromatin_kymograph(res["traj_crisproff"], field="methylation"),
        render_methylation_and_deconvolution(res["cpg_sites"], res["dmrs"], res["deconvolution"]),
        render_abc_and_epistasis(res["abc_links"], res["circuit"]),
        render_sobol_tornado(res["sobol"]),
        render_invariant_audit(res["invariants"]),
    ]
    for block in renders:
        assert len(block) > 40
        assert_pure_ascii(block)

    json_path = export_summary_json(res, tmp_path / "summary.json")
    csv_path = export_guides_csv(res["guides"], tmp_path / "guides.csv")
    data = json.loads(json_path.read_text(encoding="ascii"))
    assert data["invariants_passed"] == 8
    assert csv_path.exists() and len(csv_path.read_text(encoding="ascii").splitlines()) >= 2


@pytest.mark.parametrize(
    "argv",
    [
        ["demo", "--seed", "7", "--quick"],
        ["chromatin", "--seed", "7", "--length", "5000", "--fragments", "5000"],
        ["motifs", "--seed", "7", "--length", "5000"],
        ["design", "--seed", "7", "--length", "5000", "--modality", "crispri", "--top-k", "5"],
        ["spread", "--seed", "7", "--modality", "crisproff", "--days", "12", "--ssa"],
        ["methylation", "--seed", "7", "--n-cpgs", "100"],
        ["circuit", "--seed", "7", "--hours", "36"],
        ["calibrate", "--seed", "7", "--quick"],
    ],
)
def test_cli_subcommands_pure_ascii(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(argv)
    assert rc == 0
    captured = capsys.readouterr()
    assert len(captured.out) > 50
    assert_pure_ascii(captured.out)
