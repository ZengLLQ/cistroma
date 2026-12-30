"""1D cooperative reader-writer-eraser chromatin spreading & epigenetic memory simulator.

Models a 1D nucleosome lattice of ``N`` nucleosomes (spacing ~200 bp) undergoing:
1. Antagonistic 3-state histone dynamics: Active (H3K27ac / H3K4me3 ``A_i``),
   Unmodified (``U_i``), and Repressed (H3K9me3 / HP1 ``R_i``), strictly
   conserving the probability simplex ``A_i(t) + U_i(t) + R_i(t) = 1``,
2. Coupled CpG DNA methylation maintenance ``M_i(t) in [0, 1]`` with positive
   bistable feedback between 5mC (MeCP2/MBD/SETDB1) and H3K9me3 (HP1/UHRF1)
   so histone-only **CRISPRi** decays transiently across cell divisions while
   **CRISPRoff** (dCas9-KRAB-DNMT3A-3L) locks in durable mitotically heritable
   silencing and **CRISPRon** (dCas9-TET1-VP64) erases 5mC to restore active
   euchromatin (Bintu et al. Science 2016; Nuñez et al. Cell 2021),
3. Directional **CTCF insulator barriers** that attenuate lateral cooperative
   HP1-Suv39h1 spreading across domain boundaries,
4. Semi-conservative **mitotic DNA replication dilution** every cell division
   cycle ``T_div`` (histone marks diluted 50% into unmodified state ``U`` while
   CpG methylation is maintained at DNMT1 fidelity ``~0.96``), and
5. Fast vectorized 4th-order Runge-Kutta (RK4) spatial lattice solver AND exact
   single-cell **Gillespie Stochastic Simulation Algorithm (SSA)** ensembles.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from .models import ChromatinTrajectory, FloatArray, Locus


@dataclass(frozen=True)
class ChromatinKineticsParams:
    """Biophysical kinetic parameters for reader-writer-eraser chromatin spreading.

    All kinetic rates are expressed in ``day^-1`` unless otherwise noted.
    Calibrated to the sub-critical histone / bistable-5mC regime:
    - Histone-only H3K9me3 (``CRISPRi``) spreads transiently during recruitment
      and decays after washout under mitotic dilution + demethylase turnover.
    - Dual H3K9me3 + 5mC (``CRISPRoff``) engages ``k_meth_feedback`` + DNMT1
      mitotic maintenance, locking in durable silencing over many divisions.
    """

    k_write_r_base: float = 0.04
    k_write_a_base: float = 0.85
    k_spread_r: float = 1.65
    k_spread_a: float = 1.90
    k_erase_r: float = 1.05
    k_erase_a: float = 0.30
    k_recruit_krab: float = 6.50
    k_recruit_dnmt: float = 4.60
    k_recruit_tet: float = 6.20
    k_recruit_vpr: float = 5.50
    k_meth_feedback: float = 3.80
    k_h3k9_to_meth: float = 0.95
    k_demeth_passive: float = 0.04
    ctcf_permeability: float = 0.10
    cell_cycle_days: float = 1.25
    histone_dilution: float = 0.48
    dnmt1_maintenance: float = 0.965


def _build_lattice_from_locus(
    locus: Optional[Locus],
    n_nucleosomes: int = 50,
    spacing_bp: int = 200,
) -> Tuple[FloatArray, int, List[int], FloatArray]:
    """Construct nucleosome lattice coordinates, target center, CTCF indices, and CpG weight."""
    if locus is None:
        positions = np.arange(n_nucleosomes, dtype=np.float64) * float(spacing_bp)
        target_idx = n_nucleosomes // 2
        # Place CTCF domain barriers 5 nucleosomes (~1 kb) on each side of target core
        ctcf_indices = [max(3, target_idx - 5), min(n_nucleosomes - 4, target_idx + 5)]
        cpg_density = np.full(n_nucleosomes, 0.25, dtype=np.float64)
        cpg_density[max(0, target_idx - 3) : min(n_nucleosomes, target_idx + 4)] = 0.95
        return positions, target_idx, ctcf_indices, cpg_density

    n_nuc = max(30, min(n_nucleosomes, locus.length // spacing_bp))
    positions = np.linspace(0.5 * spacing_bp, locus.length - 0.5 * spacing_bp, n_nuc)

    proms = locus.promoters()
    target_bp = proms[0].tss if (proms and proms[0].tss is not None) else locus.length // 2
    target_idx = int(np.argmin(np.abs(positions - target_bp)))

    ctcf_indices = [
        int(np.argmin(np.abs(positions - ins.interval.midpoint)))
        for ins in locus.insulators()
    ]

    # Local CpG density normalized into [0.15, 1.0] per nucleosome bin
    cpg_density = np.zeros(n_nuc, dtype=np.float64)
    seq = locus.sequence.upper()
    half = spacing_bp // 2
    for i, pos in enumerate(positions):
        lo = max(0, int(pos) - half)
        hi = min(locus.length, int(pos) + half)
        sub = seq[lo:hi]
        cpgs = sum(1 for j in range(len(sub) - 1) if sub[j : j + 2] == "CG")
        rate = cpgs / max(1.0, len(sub) / 100.0)
        cpg_density[i] = float(np.clip(rate / 5.0, 0.15, 1.0))

    return positions.astype(np.float64), target_idx, ctcf_indices, cpg_density


def _build_coupling_matrix(
    n_nuc: int,
    ctcf_indices: Sequence[int],
    ctcf_permeability: float,
    loop_range: int = 4,
) -> FloatArray:
    """Build directional 1D spreading coupling matrix attenuated by CTCF insulators.

    Couples nearest neighbors plus short-range chromatin looping neighbors
    (``|i - j| <= loop_range``), multiplying any cross-boundary link by
    ``ctcf_permeability ** n_barriers``.
    """
    ctcf_set = sorted(set(int(c) for c in ctcf_indices))
    w_mat = np.zeros((n_nuc, n_nuc), dtype=np.float64)
    for i in range(n_nuc):
        for j in range(max(0, i - loop_range), min(n_nuc, i + loop_range + 1)):
            if i == j:
                continue
            dist = abs(i - j)
            weight = 0.55 if dist == 1 else (0.28 / float(dist ** 1.3))
            lo, hi = (i, j) if i < j else (j, i)
            n_barriers = sum(1 for b in ctcf_set if lo < b <= hi)
            if n_barriers > 0:
                weight *= float(ctcf_permeability ** n_barriers)
            w_mat[i, j] = weight
    return w_mat


def _estimate_memory_half_life(
    times: FloatArray,
    signal: FloatArray,
    washout_day: float,
) -> float:
    """Estimate post-washout epigenetic persistence half-life in days."""
    post_mask = times >= washout_day
    if not np.any(post_mask):
        return 0.0
    t_post = times[post_mask] - washout_day
    s_post = signal[post_mask]
    s0 = float(s_post[0])
    if s0 < 0.08:
        return 0.0
    target = 0.5 * s0
    below = np.flatnonzero(s_post <= target)
    if len(below) > 0:
        idx = int(below[0])
        if idx == 0:
            return 0.0
        t0, t1 = float(t_post[idx - 1]), float(t_post[idx])
        y0, y1 = float(s_post[idx - 1]), float(s_post[idx])
        frac = (y0 - target) / max(1e-9, y0 - y1)
        return float(t0 + frac * (t1 - t0))
    s_end = max(1e-4, float(s_post[-1]))
    span = max(1e-3, float(t_post[-1]))
    if s_end >= s0 * 0.98:
        return float(span * 10.0)
    k_eff = -np.log(s_end / s0) / span
    return float(min(span * 10.0, np.log(2.0) / max(1e-6, k_eff)))


def _normalize_state(
    a: FloatArray, u: FloatArray, r: FloatArray, m: FloatArray
) -> Tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Project histone state strictly onto the unit probability simplex."""
    a_c = np.clip(a, 0.0, 1.0)
    u_c = np.clip(u, 0.0, 1.0)
    r_c = np.clip(r, 0.0, 1.0)
    s = np.maximum(1e-12, a_c + u_c + r_c)
    return a_c / s, u_c / s, r_c / s, np.clip(m, 0.0, 1.0)


def simulate_chromatin_spreading(
    locus: Optional[Locus] = None,
    modality: str = "crisproff",
    total_days: float = 20.0,
    washout_day: float = 5.0,
    n_nucleosomes: int = 50,
    params: Optional[ChromatinKineticsParams] = None,
    target_idx: Optional[int] = None,
    n_timepoints: int = 101,
    dt_max: float = 0.04,
) -> ChromatinTrajectory:
    """Simulate 1D epigenetic mark spreading, CTCF boundary arrest, and mitotic memory.

    Integrates the coupled 4-field system ``(A_i, U_i, R_i, M_i)`` using a fast
    vectorized 4th-order Runge-Kutta (RK4) integrator between exact washout and
    mitotic cell-cycle division boundaries, applying semi-conservative histone
    dilution and DNMT1 CpG methylation maintenance at every cell division.

    Exact conservation invariant:
        ``A_i(t) + U_i(t) + R_i(t) == 1.0`` and ``0 <= A_i, U_i, R_i, M_i <= 1``
        for every nucleosome ``i`` and every time point ``t``.
    """
    p = params if params is not None else ChromatinKineticsParams()
    mod = modality.lower()
    if mod not in ("crispri", "crisproff", "crispron", "crispra"):
        raise ValueError(f"Unsupported spreading modality: {modality!r}")

    positions, auto_target, ctcf_indices, cpg_density = _build_lattice_from_locus(
        locus, n_nucleosomes=n_nucleosomes
    )
    n_nuc = len(positions)
    t_idx = auto_target if target_idx is None else int(np.clip(target_idx, 0, n_nuc - 1))
    w_mat = _build_coupling_matrix(n_nuc, ctcf_indices, p.ctcf_permeability)

    # Spatial dCas9 nucleation footprint (wider spreading window around target)
    idx_grid = np.arange(n_nuc, dtype=np.float64)
    recruit_kernel = np.exp(-0.5 * ((idx_grid - float(t_idx)) / 2.0) ** 2)

    if mod in ("crispri", "crisproff"):
        a = np.full(n_nuc, 0.72, dtype=np.float64)
        r = np.full(n_nuc, 0.05, dtype=np.float64)
        u = 1.0 - a - r
        m = np.full(n_nuc, 0.04, dtype=np.float64)
    else:
        a = np.full(n_nuc, 0.06, dtype=np.float64)
        r = np.full(n_nuc, 0.76, dtype=np.float64)
        u = 1.0 - a - r
        m = 0.85 * cpg_density

    # Build exact event schedule: washout, replication divisions, and output grid
    eval_grid = np.linspace(0.0, total_days, max(10, n_timepoints))
    div_times: List[float] = []
    if p.cell_cycle_days > 0.0:
        t_div = p.cell_cycle_days
        while t_div < total_days - 1e-9:
            div_times.append(t_div)
            t_div += p.cell_cycle_days
    div_set = {round(td, 8) for td in div_times}

    # Combine all target timestamps so every eval point and event is hit exactly
    eval_map: Dict[float, int] = {round(float(t), 8): idx for idx, t in enumerate(eval_grid)}
    all_stops = sorted(
        set(
            [0.0, float(total_days)]
            + ([float(washout_day)] if 0.0 < washout_day < total_days else [])
            + div_times
            + [float(t) for t in eval_grid]
        )
    )

    def rhs_vec(
        a_v: FloatArray,
        u_v: FloatArray,
        r_v: FloatArray,
        m_v: FloatArray,
        effector_on: bool,
    ) -> Tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        nbr_r = w_mat @ r_v
        nbr_a = w_mat @ a_v

        if effector_on:
            rec_r = p.k_recruit_krab * recruit_kernel if mod in ("crispri", "crisproff") else 0.0
            rec_m = p.k_recruit_dnmt * recruit_kernel * cpg_density if mod == "crisproff" else 0.0
            rec_a = p.k_recruit_vpr * recruit_kernel if mod in ("crispron", "crispra") else 0.0
            rec_dm = p.k_recruit_tet * recruit_kernel if mod == "crispron" else 0.0
        else:
            rec_r = 0.0
            rec_m = 0.0
            rec_a = 0.0
            rec_dm = 0.0

        # Cooperative 5mC -> H3K9me3 feedback (MeCP2 / SETDB1) drives CRISPRoff durability
        meth_drive = p.k_meth_feedback * (m_v ** 1.3) * cpg_density

        # Strict simplex-preserving transition rates (dA + dU + dR == 0 identically)
        u_to_r = p.k_write_r_base + p.k_spread_r * nbr_r + rec_r + meth_drive
        r_to_u = p.k_erase_r + 0.50 * p.k_spread_a * nbr_a + 0.80 * rec_a
        u_to_a = p.k_write_a_base + p.k_spread_a * nbr_a + rec_a
        a_to_u = p.k_erase_a + 0.60 * p.k_spread_r * nbr_r + 0.55 * rec_r + 0.55 * meth_drive

        da = u_to_a * u_v - a_to_u * a_v
        dr = u_to_r * u_v - r_to_u * r_v
        du = -(da + dr)

        # De novo methylation requires DNMT3A recruitment OR cooperative maintenance on pre-seeded 5mC
        # (H3K9me3 alone without DNMT3A-3L cannot efficiently methylate naked promoter CpG islands)
        dm_write = (rec_m + p.k_h3k9_to_meth * (r_v * m_v) * cpg_density) * (1.0 - m_v)
        dm_erase = (p.k_demeth_passive + rec_dm + 0.20 * a_v) * m_v
        dm = dm_write - dm_erase
        return da, du, dr, dm

    out_a = np.zeros((len(eval_grid), n_nuc), dtype=np.float64)
    out_u = np.zeros((len(eval_grid), n_nuc), dtype=np.float64)
    out_r = np.zeros((len(eval_grid), n_nuc), dtype=np.float64)
    out_m = np.zeros((len(eval_grid), n_nuc), dtype=np.float64)
    out_a[0], out_u[0], out_r[0], out_m[0] = a, u, r, m

    divisions_applied = 0
    for seg_i in range(len(all_stops) - 1):
        t0 = all_stops[seg_i]
        t1 = all_stops[seg_i + 1]
        span = t1 - t0
        if span <= 1e-12:
            continue

        eff_on = (0.5 * (t0 + t1)) <= washout_day
        n_sub = max(1, int(np.ceil(span / dt_max)))
        h = span / float(n_sub)

        for _ in range(n_sub):
            k1 = rhs_vec(a, u, r, m, eff_on)
            k2 = rhs_vec(
                a + 0.5 * h * k1[0],
                u + 0.5 * h * k1[1],
                r + 0.5 * h * k1[2],
                m + 0.5 * h * k1[3],
                eff_on,
            )
            k3 = rhs_vec(
                a + 0.5 * h * k2[0],
                u + 0.5 * h * k2[1],
                r + 0.5 * h * k2[2],
                m + 0.5 * h * k2[3],
                eff_on,
            )
            k4 = rhs_vec(
                a + h * k3[0],
                u + h * k3[1],
                r + h * k3[2],
                m + h * k3[3],
                eff_on,
            )
            a = a + (h / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
            u = u + (h / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
            r = r + (h / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
            m = m + (h / 6.0) * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
            a, u, r, m = _normalize_state(a, u, r, m)

        # Record output sample if t1 is on the evaluation grid
        t1_key = round(t1, 8)
        if t1_key in eval_map:
            g_idx = eval_map[t1_key]
            out_a[g_idx], out_u[g_idx], out_r[g_idx], out_m[g_idx] = a, u, r, m

        # Apply semi-conservative DNA replication dilution at cell division
        if t1_key in div_set:
            divisions_applied += 1
            keep_h = 1.0 - p.histone_dilution
            a = a * keep_h
            r = r * keep_h
            u = 1.0 - a - r
            # DNMT1 faithfully copies hemimethylated CpGs inside CGI domains
            m = m * (p.dnmt1_maintenance * (0.90 + 0.10 * cpg_density))
            a, u, r, m = _normalize_state(a, u, r, m)

    core_lo = max(0, t_idx - 2)
    core_hi = min(n_nuc, t_idx + 3)
    core_signal = (
        np.mean(out_r[:, core_lo:core_hi], axis=1)
        if mod in ("crispri", "crisproff")
        else np.mean(out_a[:, core_lo:core_hi], axis=1)
    )
    half_life = _estimate_memory_half_life(eval_grid, core_signal, washout_day=washout_day)
    silenced_end = float(np.mean(out_r[-1, core_lo:core_hi]))

    # Compute CTCF boundary leakage ratio (repression just outside CTCF vs inside domain)
    peak_t = int(np.argmin(np.abs(eval_grid - washout_day)))
    in_peak = max(1e-6, float(np.mean(out_r[peak_t, core_lo:core_hi])))
    outside_vals: List[float] = []
    for c_idx in ctcf_indices:
        if c_idx < t_idx and c_idx >= 1:
            outside_vals.append(float(np.mean(out_r[peak_t, max(0, c_idx - 3) : c_idx])))
        elif c_idx > t_idx and c_idx < n_nuc - 1:
            outside_vals.append(float(np.mean(out_r[peak_t, c_idx + 1 : min(n_nuc, c_idx + 4)])))
    boundary_leakage = float(np.mean(outside_vals) / in_peak) if outside_vals else 0.0

    return ChromatinTrajectory(
        modality=mod,
        times_days=eval_grid,
        positions_bp=positions,
        active=out_a,
        unmodified=out_u,
        repressed=out_r,
        methylation=out_m,
        washout_day=washout_day,
        memory_half_life_days=half_life,
        silenced_fraction_end=silenced_end,
        boundary_leakage=float(np.clip(boundary_leakage, 0.0, 1.0)),
        cell_divisions=divisions_applied,
    )


def simulate_chromatin_gillespie_ssa(
    n_nucleosomes: int = 24,
    target_idx: int = 12,
    ctcf_indices: Sequence[int] = (7, 17),
    modality: str = "crisproff",
    total_days: float = 12.0,
    washout_day: float = 4.0,
    n_cells: int = 25,
    params: Optional[ChromatinKineticsParams] = None,
    seed: int = 42,
) -> Dict[str, FloatArray]:
    """Run exact discrete Gillespie SSA ensemble of single-cell nucleosome state switching.

    Each cell tracks discrete nucleosome states ``s_i in {0: Active, 1: Unmodified,
    2: Repressed}`` and binary CpG methylation state ``m_i in {0, 1}`` across
    ``n_nucleosomes`` sites, sampling exact exponential waiting times and
    probabilistic mitotic replication dilution events.
    """
    p = params if params is not None else ChromatinKineticsParams()
    rng = np.random.default_rng(seed)
    w_mat = _build_coupling_matrix(n_nucleosomes, ctcf_indices, p.ctcf_permeability, loop_range=3)
    idx_grid = np.arange(n_nucleosomes, dtype=np.float64)
    recruit_kernel = np.exp(-0.5 * ((idx_grid - float(target_idx)) / 2.0) ** 2)
    cpg_density = np.full(n_nucleosomes, 0.25, dtype=np.float64)
    cpg_density[max(0, target_idx - 3) : min(n_nucleosomes, target_idx + 4)] = 0.95

    sample_times = np.linspace(0.0, total_days, 25)
    n_t = len(sample_times)
    acc_a = np.zeros((n_t, n_nucleosomes), dtype=np.float64)
    acc_u = np.zeros((n_t, n_nucleosomes), dtype=np.float64)
    acc_r = np.zeros((n_t, n_nucleosomes), dtype=np.float64)
    acc_m = np.zeros((n_t, n_nucleosomes), dtype=np.float64)
    end_cell_rep = np.zeros(n_cells, dtype=np.float64)

    mod = modality.lower()
    core_slice = slice(max(0, target_idx - 2), min(n_nucleosomes, target_idx + 3))

    for cell in range(n_cells):
        if mod in ("crispri", "crisproff"):
            state = rng.choice(3, size=n_nucleosomes, p=[0.72, 0.23, 0.05]).astype(np.int64)
            meth = (rng.random(n_nucleosomes) < 0.04).astype(np.int64)
        else:
            state = rng.choice(3, size=n_nucleosomes, p=[0.06, 0.18, 0.76]).astype(np.int64)
            meth = (rng.random(n_nucleosomes) < 0.85 * cpg_density).astype(np.int64)

        t = 0.0
        next_div = p.cell_cycle_days if p.cell_cycle_days > 0.0 else total_days + 1.0
        sample_ptr = 0

        def record_up_to(t_limit: float) -> None:
            nonlocal sample_ptr
            while sample_ptr < n_t and sample_times[sample_ptr] <= t_limit + 1e-12:
                acc_a[sample_ptr] += (state == 0).astype(np.float64)
                acc_u[sample_ptr] += (state == 1).astype(np.float64)
                acc_r[sample_ptr] += (state == 2).astype(np.float64)
                acc_m[sample_ptr] += meth.astype(np.float64)
                sample_ptr += 1

        record_up_to(0.0)
        steps = 0
        max_steps = 8000

        while t < total_days and steps < max_steps:
            steps += 1
            eff_on = t <= washout_day
            is_a = (state == 0).astype(np.float64)
            is_u = (state == 1).astype(np.float64)
            is_r = (state == 2).astype(np.float64)
            m_f = meth.astype(np.float64)

            nbr_r = w_mat @ is_r
            nbr_a = w_mat @ is_a

            rec_r = (p.k_recruit_krab * recruit_kernel) if (eff_on and mod in ("crispri", "crisproff")) else 0.0
            rec_m = (p.k_recruit_dnmt * recruit_kernel * cpg_density) if (eff_on and mod == "crisproff") else 0.0
            rec_a = (p.k_recruit_vpr * recruit_kernel) if (eff_on and mod in ("crispron", "crispra")) else 0.0
            rec_dm = (p.k_recruit_tet * recruit_kernel) if (eff_on and mod == "crispron") else 0.0

            meth_drive = p.k_meth_feedback * m_f * cpg_density

            r_ur = is_u * (p.k_write_r_base + p.k_spread_r * nbr_r + rec_r + meth_drive)
            r_ru = is_r * (p.k_erase_r + 0.50 * p.k_spread_a * nbr_a + 0.80 * rec_a)
            r_ua = is_u * (p.k_write_a_base + p.k_spread_a * nbr_a + rec_a)
            r_au = is_a * (p.k_erase_a + 0.60 * p.k_spread_r * nbr_r + 0.55 * rec_r + 0.55 * meth_drive)
            # Cooperative neighbor methylation maintenance mirrors mean-field r*m feedback
            nbr_m = w_mat @ m_f
            r_m1 = (1.0 - m_f) * (rec_m + p.k_h3k9_to_meth * is_r * nbr_m * cpg_density)
            r_m0 = m_f * (p.k_demeth_passive + rec_dm + 0.20 * is_a)

            prop = np.concatenate([r_ur, r_ru, r_ua, r_au, r_m1, r_m0])
            total_rate = float(np.sum(prop))
            if total_rate <= 1e-12:
                t = total_days
                record_up_to(total_days)
                break

            dt = float(-np.log(max(1e-15, rng.random())) / total_rate)
            next_event = min(total_days, next_div)
            if t < washout_day < next_event:
                next_event = washout_day

            if t + dt >= next_event:
                t = next_event
                record_up_to(t)
                if abs(t - next_div) < 1e-10 and t < total_days - 1e-10:
                    dilute_mask = rng.random(n_nucleosomes) < p.histone_dilution
                    state[dilute_mask] = 1
                    lose_m = rng.random(n_nucleosomes) > (p.dnmt1_maintenance * (0.90 + 0.10 * cpg_density))
                    meth[lose_m] = 0
                    next_div += p.cell_cycle_days
                continue

            t += dt
            record_up_to(t)
            u_draw = rng.random() * total_rate
            ev_idx = min(int(np.searchsorted(np.cumsum(prop), u_draw)), len(prop) - 1)
            channel = ev_idx // n_nucleosomes
            site = ev_idx % n_nucleosomes
            if channel == 0:
                state[site] = 2
            elif channel == 1:
                state[site] = 1
            elif channel == 2:
                state[site] = 0
            elif channel == 3:
                state[site] = 1
            elif channel == 4:
                meth[site] = 1
            else:
                meth[site] = 0

        record_up_to(total_days)
        end_cell_rep[cell] = float(np.mean(state[core_slice] == 2))

    denom = float(max(1, n_cells))
    return {
        "times_days": sample_times,
        "active_mean": acc_a / denom,
        "unmodified_mean": acc_u / denom,
        "repressed_mean": acc_r / denom,
        "methylation_mean": acc_m / denom,
        "single_cell_repressed_end": end_cell_rep,
    }
