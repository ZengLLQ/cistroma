"""Pure 7-bit ASCII terminal visualizers for cis-regulatory epigenomics & CRISPRi.

Every character emitted by this module is strictly 7-bit ASCII (code points 0..127)
to guarantee zero ``UnicodeEncodeError`` crashes on Windows cp1252 or headless
ASCII CI runners.
"""

from __future__ import annotations

from typing import List, Optional, Sequence
import numpy as np

from .epigenetic_clock import DeconvolutionResult
from .models import (
    ABCLink,
    ATACDataset,
    ChromatinTrajectory,
    CircuitSimulation,
    CpGSite,
    DMRRegion,
    FloatArray,
    FootprintResult,
    GuideCandidate,
    InvariantCheck,
    Locus,
    NucleosomeProfile,
    Peak,
    SobolReport,
)


ASCII_HEAT_RAMP: str = " .:-=+*#%@"
ASCII_SPARK_RAMP: str = " ._-:=+*#@"


def assert_pure_ascii(text: str) -> str:
    """Validate that a rendered string contains exclusively 7-bit ASCII bytes."""
    for idx, ch in enumerate(text):
        if ord(ch) >= 128:
            raise ValueError(f"Non-ASCII character {ch!r} (U+{ord(ch):04X}) at index {idx}")
    return text


def _downsample_bins(arr: FloatArray, width: int) -> FloatArray:
    """Average-bin a 1D array into ``width`` equal-sized display columns."""
    data = np.asarray(arr, dtype=np.float64)
    n = len(data)
    if n == 0 or width <= 0:
        return np.zeros(max(1, width), dtype=np.float64)
    edges = np.linspace(0, n, width + 1).astype(np.int64)
    out = np.zeros(width, dtype=np.float64)
    for col in range(width):
        lo, hi = int(edges[col]), int(edges[col + 1])
        if hi <= lo:
            hi = min(n, lo + 1)
        out[col] = float(np.mean(data[lo:hi]))
    return out


def _sparkline(values: FloatArray, vmin: Optional[float] = None, vmax: Optional[float] = None) -> str:
    """Encode a 1D vector into a single-row 7-bit ASCII intensity sparkline."""
    arr = np.asarray(values, dtype=np.float64)
    lo = float(np.min(arr)) if vmin is None else vmin
    hi = float(np.max(arr)) if vmax is None else vmax
    span = max(1e-12, hi - lo)
    ramp_len = len(ASCII_SPARK_RAMP) - 1
    chars: List[str] = []
    for val in arr:
        norm = float(np.clip((val - lo) / span, 0.0, 1.0))
        chars.append(ASCII_SPARK_RAMP[int(round(norm * ramp_len))])
    return "".join(chars)


def render_genome_browser(
    locus: Locus,
    nuc_profile: NucleosomeProfile,
    atac: ATACDataset,
    peaks: Sequence[Peak],
    width: int = 72,
) -> str:
    """Render a multi-track 7-bit ASCII cis-regulatory genome browser view."""
    n = locus.length
    occ_bins = _downsample_bins(nuc_profile.occupancy, width)
    atac_bins = _downsample_bins(np.log1p(atac.cuts_shifted), width)

    # Element annotation strip (P=Promoter, E=Enhancer, I=CTCF Insulator)
    elem_row = ["."] * width
    for elem in locus.elements:
        c0 = int(np.clip(elem.interval.start * width // n, 0, width - 1))
        c1 = int(np.clip(max(c0 + 1, elem.interval.end * width // n), c0 + 1, width))
        sym = "P" if elem.kind == "promoter" else ("E" if elem.kind == "enhancer" else "I")
        for c in range(c0, c1):
            elem_row[c] = sym

    # Called ATAC-seq peak track
    peak_row = ["."] * width
    for pk in peaks:
        c0 = int(np.clip(pk.interval.start * width // n, 0, width - 1))
        c1 = int(np.clip(max(c0 + 1, pk.interval.end * width // n), c0 + 1, width))
        for c in range(c0, c1):
            peak_row[c] = "="
        cs = int(np.clip(pk.summit * width // n, 0, width - 1))
        peak_row[cs] = "^"

    # CpG Island track
    cgi_row = ["."] * width
    for cgi in locus.cpg_islands:
        c0 = int(np.clip(cgi.interval.start * width // n, 0, width - 1))
        c1 = int(np.clip(max(c0 + 1, cgi.interval.end * width // n), c0 + 1, width))
        for c in range(c0, c1):
            cgi_row[c] = "C"

    ruler = "+" + "-" * (width - 2) + "+"
    lines = [
        f"=== GENOME BROWSER: {locus.name} ({locus.chrom}:{locus.offset}-{locus.offset + n}) ===",
        f"Scale  : 0 bp {ruler[1:-1]} {n} bp",
        f"Elem   : |{''.join(elem_row)}|  [P=Promoter E=Enhancer I=CTCF]",
        f"CpG Isl: |{''.join(cgi_row)}|  [C=CpG Island ({len(locus.cpg_islands)})]",
        f"NucOcc : |{_sparkline(occ_bins, 0.0, 1.0)}|  [0..1 dyad coverage]",
        f"ATAC   : |{_sparkline(atac_bins)}|  [log1p Tn5 cuts]",
        f"Peaks  : |{''.join(peak_row)}|  [=peak ^=summit ({len(peaks)})]",
    ]
    return assert_pure_ascii("\n".join(lines))


def render_footprint_profile(fp: FootprintResult, width: int = 61, height: int = 9) -> str:
    """Render a 7-bit ASCII TF Tn5 bias-corrected footprint valley plot."""
    prof = _downsample_bins(fp.corrected_profile, width)
    lo = min(-0.5, float(np.min(prof)))
    hi = max(0.5, float(np.max(prof)))
    span = max(1e-6, hi - lo)

    grid = [[" "] * width for _ in range(height)]
    zero_row = int(round((hi - 0.0) / span * (height - 1)))
    if 0 <= zero_row < height:
        for c in range(width):
            grid[zero_row][c] = "-"

    center_col = width // 2
    for r in range(height):
        grid[r][center_col] = ":"

    for c, val in enumerate(prof):
        row = int(round((hi - val) / span * (height - 1)))
        row = max(0, min(height - 1, row))
        grid[row][c] = "*"

    lines = [
        f"=== TF FOOTPRINT: {fp.tf_name} (n={fp.n_sites} sites, depth={fp.footprint_depth:+.3f}, "
        f"score={fp.binding_score:+.3f}, p={fp.p_value:.2e}) ===",
    ]
    for r in range(height):
        y_val = hi - (float(r) / max(1, height - 1)) * span
        lines.append(f"{y_val:+5.2f} |{''.join(grid[r])}|")
    lines.append(f"      +{'-' * width}+")
    lines.append(
        f"       -{fp.flank_bp} bp"
        + " " * max(1, center_col - 10)
        + "0 (Motif)"
        + " " * max(1, width - center_col - 14)
        + f"+{fp.flank_bp} bp"
    )
    return assert_pure_ascii("\n".join(lines))


def render_guide_tiling_table(
    guides: Sequence[GuideCandidate],
    max_rows: int = 10,
) -> str:
    """Render ranked CRISPRi/a/off/on guide candidates with 7-bit ASCII score bars."""
    header = (
        "Guide ID               | Mod      | Pos   | Str | dTSS  | Chrom | SpecCW | Comp  | Score Bar"
    )
    sep = "-" * len(header)
    lines = ["=== CHROMATIN-AWARE EPIGENETIC CRISPR GUIDE RANKING ===", header, sep]
    for g in list(guides)[:max_rows]:
        bar_len = int(round(g.composite_score * 16))
        bar = "#" * bar_len + "." * (16 - bar_len)
        lines.append(
            f"{g.guide_id:<22} | {g.modality:<8} | {g.position:5d} |  {g.strand}  | "
            f"{g.tss_distance:+5d} | {g.chromatin_score:5.3f} | {g.chromatin_weighted_specificity:6.2f} | "
            f"{g.composite_score:5.3f} | [{bar}]"
        )
    if not guides:
        lines.append("(no candidate guides found in target window)")
    return assert_pure_ascii("\n".join(lines))


def render_chromatin_kymograph(
    traj: ChromatinTrajectory,
    n_rows: int = 10,
    width: int = 60,
    field: str = "repressed",
) -> str:
    """Render a space x time 7-bit ASCII kymograph of epigenetic domain spreading."""
    if field == "methylation":
        mat = traj.methylation
        label = "5mC DNA Methylation"
    elif field == "active":
        mat = traj.active
        label = "Active H3K27ac"
    else:
        mat = traj.repressed
        label = "Repressed H3K9me3"

    t_indices = np.linspace(0, len(traj.times_days) - 1, max(2, n_rows)).astype(np.int64)
    ramp_n = len(ASCII_HEAT_RAMP) - 1
    lines = [
        f"=== CHROMATIN SPREADING KYMOGRAPH ({traj.modality.upper()} | {label}) ===",
        f"Washout: day {traj.washout_day:.1f} | Divisions: {traj.cell_divisions} | "
        f"Memory t1/2: {traj.memory_half_life_days:.2f} d | Leakage: {traj.boundary_leakage:.3f}",
        f"Intensity scale: '{ASCII_HEAT_RAMP}' (0.0 -> 1.0)",
    ]
    for r_idx in t_indices:
        row_vals = _downsample_bins(mat[r_idx], width)
        chars = [ASCII_HEAT_RAMP[int(round(np.clip(v, 0.0, 1.0) * ramp_n))] for v in row_vals]
        day = float(traj.times_days[r_idx])
        tag = "ON " if day <= traj.washout_day + 1e-9 else "OFF"
        lines.append(f"d{day:4.1f} [{tag}] |{''.join(chars)}|")
    lines.append(
        f"            +{int(traj.positions_bp[0])}bp"
        + "-" * max(1, width - 16)
        + f"{int(traj.positions_bp[-1])}bp+"
    )
    return assert_pure_ascii("\n".join(lines))


def render_methylation_and_deconvolution(
    sites: Sequence[CpGSite],
    dmrs: Sequence[DMRRegion],
    deconv: Optional[DeconvolutionResult] = None,
    width: int = 64,
) -> str:
    """Render 7-bit ASCII WGBS methylation comparison strip, DMR list, and deconvolution bars."""
    lines = ["=== WGBS METHYLATION PROFILE & DMR SUMMARY ==="]
    if sites:
        ctrl_b = np.array([s.ctrl_meth / max(1, s.ctrl_total) for s in sites], dtype=np.float64)
        treat_b = np.array([s.treat_meth / max(1, s.treat_total) for s in sites], dtype=np.float64)
        c_bin = _downsample_bins(ctrl_b, width)
        t_bin = _downsample_bins(treat_b, width)
        lines.append(f"Ctrl  5mC: |{_sparkline(c_bin, 0.0, 1.0)}| (mean={float(np.mean(ctrl_b)):.3f})")
        lines.append(f"Treat 5mC: |{_sparkline(t_bin, 0.0, 1.0)}| (mean={float(np.mean(treat_b)):.3f})")

    lines.append(f"Called DMRs: {len(dmrs)}")
    for idx, d in enumerate(dmrs[:6], start=1):
        lines.append(
            f"  DMR_{idx}: [{d.start:5d}, {d.end:5d}] n={d.n_cpgs:2d} "
            f"dBeta={d.mean_delta_beta:+.3f} Z={d.stouffer_z:+6.2f} q={d.q_value:.2e} ({d.direction})"
        )

    if deconv is not None:
        lines.append("--- Simplex Methylation Cell-Type Deconvolution ---")
        for ctype, prop in deconv.estimated_proportions.items():
            bar_n = int(round(prop * 30))
            bar = "#" * bar_n + "." * (30 - bar_n)
            lines.append(f"  {ctype:<10}: [{bar}] {prop * 100.0:5.1f}%")
        lines.append(
            f"  Simplex Sum = {deconv.sum_proportions:.6f} | Residual RMSE = {deconv.residual_rmse:.4f}"
        )

    return assert_pure_ascii("\n".join(lines))


def render_abc_and_epistasis(
    abc_links: Sequence[ABCLink],
    circuit: CircuitSimulation,
) -> str:
    """Render Activity-by-Contact enhancer-promoter wiring and dual-enhancer epistasis table."""
    lines = ["=== ACTIVITY-BY-CONTACT (ABC) ENHANCER-PROMOTER WIRING ==="]
    lines.append("Enhancer   -> Gene     | Dist(bp) | Activity | Contact | Insul | ABC   | PredLFC")
    lines.append("-" * 82)
    for lk in abc_links:
        lines.append(
            f"{lk.enhancer_id:<10} -> {lk.gene_name:<8} | {lk.distance_bp:8d} | "
            f"{lk.activity:8.3f} | {lk.contact:7.3f} | {lk.insulation_factor:5.2f} | "
            f"{lk.abc_score:5.3f} | {lk.predicted_lfc_crispri:+7.3f}"
        )

    if len(circuit.enhancer_ids) > 0:
        lines.append("--- Pairwise Dual-Enhancer CRISPRi Epistasis Matrix (diag=single LFC, off=epsilon) ---")
        header = "            " + " ".join(f"{eid:>10}" for eid in circuit.enhancer_ids)
        lines.append(header)
        for i, eid in enumerate(circuit.enhancer_ids):
            row_vals = " ".join(f"{circuit.epistasis_matrix[i, j]:+10.4f}" for j in range(len(circuit.enhancer_ids)))
            lines.append(f"{eid:<11} {row_vals}")

    lines.append("--- Perturbed Circuit Steady-State Summary ---")
    for g in circuit.gene_names:
        rel = circuit.relative_expression.get(g, 1.0)
        fano = circuit.fano_factors.get(g, 1.0)
        lines.append(f"  {g:<10}: relative_expr={rel:.3f}x | telegraph_Fano={fano:.2f}")
    return assert_pure_ascii("\n".join(lines))


def render_sobol_tornado(sobol: SobolReport, width: int = 28) -> str:
    """Render a 7-bit ASCII Sobol global sensitivity tornado chart (S1 vs ST)."""
    lines = [
        f"=== SOBOL GLOBAL SENSITIVITY TORNADO ({sobol.output_name}, N={sobol.n_samples}) ===",
        f"Output mean={sobol.output_mean:.4f}, std={sobol.output_std:.4f}",
        "Parameter           |  S1   |  ST   |  mu*  | S1(#) / ST(=) Bar",
        "-" * 74,
    ]
    ordered = sorted(sobol.parameter_names, key=lambda k: -sobol.sobol_st[k])
    for name in ordered:
        s1 = sobol.sobol_s1[name]
        st = sobol.sobol_st[name]
        mu_s = sobol.morris_mu_star[name]
        n1 = int(round(np.clip(s1, 0.0, 1.0) * width))
        nt = max(n1, int(round(np.clip(st, 0.0, 1.0) * width)))
        bar = "#" * n1 + "=" * (nt - n1) + "." * (width - nt)
        lines.append(f"{name:<19} | {s1:5.3f} | {st:5.3f} | {mu_s:5.3f} | [{bar}]")
    return assert_pure_ascii("\n".join(lines))


def render_invariant_audit(checks: Sequence[InvariantCheck]) -> str:
    """Render an 8-point physical & statistical invariant audit report."""
    n_pass = sum(1 for c in checks if c.passed)
    lines = [f"=== SYSTEM INVARIANT AUDIT ({n_pass}/{len(checks)} PASSED) ==="]
    for c in checks:
        status = "PASS" if c.passed else "FAIL"
        lines.append(f"  [{status}] {c.name:<34} | {c.detail}")
    return assert_pure_ascii("\n".join(lines))
