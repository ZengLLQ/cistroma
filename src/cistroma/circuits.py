"""Coupled cis-regulatory gene circuit ODEs, dual-enhancer epistasis, and bursting kinetics.

Models enhancer-to-promoter transcriptional regulation using:
1. Nonlinear Shea-Ackers / Hill thermodynamic enhancer integration combining
   Activity-by-Contact (ABC) enhancer weights with cooperative multi-enhancer
   synergy (non-additive cis-regulatory buffering / super-enhancer cooperativity),
2. Coupled multi-gene mRNA & protein ODE trajectories integrated via adaptive
   ``scipy.integrate.solve_ivp(method='RK45')`` including optional cross-regulatory
   feedback (e.g., MYC trans-activation / PVT1 modulation),
3. Pairwise combinatorial **dual-enhancer CRISPRi epistasis matrix** quantifying
   buffering/redundancy (``epsilon < 0``: double knockdown stronger than sum) vs.
   antagonistic saturation (``epsilon > 0``), and
4. Two-state random telegraph gene bursting model computing exact steady-state
   mRNA Fano factor ``F = Var(m) / E[m] = 1 + burst_size * k_off / (k_on + k_off)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence
import numpy as np
from scipy.integrate import solve_ivp

from .abc_model import compute_abc_links
from .models import ABCLink, ATACDataset, CircuitSimulation, FloatArray, Locus


@dataclass(frozen=True)
class CircuitParams:
    """Kinetic parameters for coupled enhancer-driven gene expression circuits."""

    k_tx_max: float = 48.0          # Maximum transcription rate (mRNA / hour)
    k_tx_basal: float = 2.5         # Basal enhancer-independent promoter leak (mRNA / hour)
    gamma_mrna: float = 0.35        # mRNA degradation rate (hour^-1, t1/2 ~ 2.0 h)
    k_tl: float = 12.0              # Translation rate (protein / mRNA / hour)
    gamma_prot: float = 0.12        # Protein degradation rate (hour^-1, t1/2 ~ 5.8 h)
    hill_n: float = 1.85            # Cooperative enhancer-promoter Hill coefficient
    k_half: float = 0.72            # Half-maximal enhancer activation input
    synergy_strength: float = 0.35  # Pairwise multi-enhancer cooperative boost
    trans_feedback: float = 0.12    # Weak MYC -> downstream locus trans-coupling


def compute_enhancer_drive(
    gene_links: Sequence[ABCLink],
    perturbations: Optional[Dict[str, float]] = None,
    synergy_strength: float = 0.30,
) -> float:
    """Compute effective nonlinear enhancer activation drive ``D_g >= 0`` for a gene.

    ``perturbations`` maps ``element_id -> multiplier`` where ``1.0`` is wild-type,
    ``0.1`` is 90% CRISPRi silencing, and ``1.8`` is CRISPRa activation.
    Includes pairwise cooperative synergy among distal enhancers targeting the gene.
    """
    pert = perturbations if perturbations is not None else {}
    enh_terms: List[float] = []
    prom_term = 0.0

    for lk in gene_links:
        mult = float(np.clip(pert.get(lk.enhancer_id, 1.0), 0.0, 3.0))
        val = lk.abc_score * mult
        if lk.enhancer_id == lk.promoter_id:
            prom_term += val
        else:
            enh_terms.append(val)

    linear_sum = prom_term + float(sum(enh_terms))
    # Pairwise super-enhancer synergy term
    pair_sum = 0.0
    for i in range(len(enh_terms)):
        for j in range(i + 1, len(enh_terms)):
            pair_sum += enh_terms[i] * enh_terms[j]

    return float(max(0.0, linear_sum + synergy_strength * pair_sum))


def compute_telegraph_fano_factor(
    drive: float,
    params: CircuitParams,
    k_off_base: float = 1.8,
) -> float:
    """Compute exact steady-state mRNA Fano factor under the 2-state telegraph bursting model.

    Enhancer activation primarily modulates transcriptional burst frequency
    ``k_on(D)`` (Rodriguez & Larson; Bartman et al. 2016):

    .. math::
        F = \\frac{\\text{Var}(m)}{\\mathbb{E}[m]}
          = 1 + \\frac{k_{\\text{tx,max}} k_{\\text{off}}}
                     {(k_{\\text{on}} + k_{\\text{off}})(k_{\\text{on}} + k_{\\text{off}} + \\gamma_m)}
    """
    k_on = 0.15 + 2.4 * (drive ** params.hill_n) / (params.k_half ** params.hill_n + drive ** params.hill_n + 1e-12)
    k_off = k_off_base
    denom = (k_on + k_off) * (k_on + k_off + params.gamma_mrna)
    fano = 1.0 + (params.k_tx_max * k_off) / max(1e-9, denom)
    return float(fano)


def simulate_cis_regulatory_circuit(
    locus: Locus,
    atac: Optional[ATACDataset] = None,
    abc_links: Optional[Sequence[ABCLink]] = None,
    perturbations: Optional[Dict[str, float]] = None,
    hours: float = 48.0,
    n_timepoints: int = 97,
    params: Optional[CircuitParams] = None,
) -> CircuitSimulation:
    """Simulate baseline vs. perturbed multi-gene cis-regulatory ODE dynamics and epistasis.

    Integrates:
        ``dm_g/dt = k_basal + k_max * D_g^n / (K^n + D_g^n) + trans_g(P) - gamma_m * m_g``
        ``dP_g/dt = k_tl * m_g - gamma_p * P_g``
    starting from exact wild-type equilibrium, then applying epigenetic CRISPRi/a
    element perturbations at ``t = 0`` (and evaluating all pairwise dual-enhancer
    knockdown epistasis deviations).
    """
    p = params if params is not None else CircuitParams()
    links = list(abc_links) if abc_links is not None else compute_abc_links(locus, atac=atac)

    gene_names: List[str] = []
    links_by_gene: Dict[str, List[ABCLink]] = {}
    for lk in links:
        if lk.gene_name not in links_by_gene:
            gene_names.append(lk.gene_name)
            links_by_gene[lk.gene_name] = []
        links_by_gene[lk.gene_name].append(lk)

    n_genes = len(gene_names)
    t_eval = np.linspace(0.0, hours, max(10, n_timepoints))

    def hill_rate(drive: float) -> float:
        dn = float(max(0.0, drive) ** p.hill_n)
        kn = float(p.k_half ** p.hill_n)
        return float(p.k_tx_basal + p.k_tx_max * (dn / (kn + dn + 1e-12)))

    # Solve exact wild-type steady state by fixed-point / long-horizon relaxation
    base_drives = np.array(
        [compute_enhancer_drive(links_by_gene[g], None, p.synergy_strength) for g in gene_names],
        dtype=np.float64,
    )
    pert_map = perturbations if perturbations is not None else {}
    pert_drives = np.array(
        [compute_enhancer_drive(links_by_gene[g], pert_map, p.synergy_strength) for g in gene_names],
        dtype=np.float64,
    )

    def make_ode_rhs(drives: FloatArray):
        def rhs(_t: float, y: FloatArray) -> FloatArray:
            m = np.maximum(0.0, y[:n_genes])
            prot = np.maximum(0.0, y[n_genes:])
            dm = np.zeros(n_genes, dtype=np.float64)
            dp = np.zeros(n_genes, dtype=np.float64)
            # First gene protein optionally provides mild trans-activation to gene 2+
            p0_norm = prot[0] / (prot[0] + 1500.0) if n_genes > 0 else 0.0
            for g in range(n_genes):
                trans_term = (p.trans_feedback * p.k_tx_max * p0_norm) if g > 0 else 0.0
                dm[g] = hill_rate(float(drives[g])) + trans_term - p.gamma_mrna * m[g]
                dp[g] = p.k_tl * m[g] - p.gamma_prot * prot[g]
            return np.concatenate([dm, dp])

        return rhs

    # Compute baseline equilibrium from zero initial condition over 120 h
    sol_eq = solve_ivp(
        make_ode_rhs(base_drives),
        (0.0, 120.0),
        np.zeros(2 * n_genes, dtype=np.float64),
        method="RK45",
        rtol=1e-6,
        atol=1e-8,
    )
    y_wt_eq = np.maximum(0.0, sol_eq.y[:, -1])

    # Baseline trajectory (stays at steady state)
    sol_base = solve_ivp(
        make_ode_rhs(base_drives),
        (0.0, hours),
        y_wt_eq,
        method="RK45",
        t_eval=t_eval,
        rtol=1e-6,
        atol=1e-8,
    )
    # Perturbed trajectory starting from wild-type steady state
    sol_pert = solve_ivp(
        make_ode_rhs(pert_drives),
        (0.0, hours),
        y_wt_eq,
        method="RK45",
        t_eval=t_eval,
        rtol=1e-6,
        atol=1e-8,
    )

    mrna_base = np.maximum(0.0, sol_base.y[:n_genes, :].T)
    mrna_pert = np.maximum(0.0, sol_pert.y[:n_genes, :].T)
    prot_pert = np.maximum(0.0, sol_pert.y[n_genes:, :].T)

    fano_map = {
        g: compute_telegraph_fano_factor(float(pert_drives[i]), p)
        for i, g in enumerate(gene_names)
    }
    rel_expr = {
        g: float(mrna_pert[-1, i] / max(1e-9, mrna_base[-1, i]))
        for i, g in enumerate(gene_names)
    }

    # Compute pairwise dual-enhancer CRISPRi epistasis matrix for primary gene (index 0)
    enh_ids = [e.element_id for e in locus.enhancers()]
    n_enh = len(enh_ids)
    epistasis = np.zeros((n_enh, n_enh), dtype=np.float64)
    if n_genes > 0 and n_enh > 0:
        primary_links = links_by_gene[gene_names[0]]
        wt_rate = hill_rate(float(base_drives[0]))

        def lfc_for(p_dict: Dict[str, float]) -> float:
            d_val = compute_enhancer_drive(primary_links, p_dict, p.synergy_strength)
            rate = hill_rate(d_val)
            return float(np.log2(max(1e-6, rate) / max(1e-6, wt_rate)))

        single_lfc = [lfc_for({eid: 0.10}) for eid in enh_ids]
        for i in range(n_enh):
            epistasis[i, i] = single_lfc[i]
            for j in range(i + 1, n_enh):
                dual_lfc = lfc_for({enh_ids[i]: 0.10, enh_ids[j]: 0.10})
                # Epistasis deviation: dual - (single_i + single_j)
                eps_ij = dual_lfc - (single_lfc[i] + single_lfc[j])
                epistasis[i, j] = eps_ij
                epistasis[j, i] = eps_ij

    return CircuitSimulation(
        times_hours=t_eval.astype(np.float64),
        gene_names=gene_names,
        mrna_baseline=mrna_base.astype(np.float64),
        mrna_perturbed=mrna_pert.astype(np.float64),
        protein_perturbed=prot_pert.astype(np.float64),
        fano_factors=fano_map,
        relative_expression=rel_expr,
        epistasis_matrix=epistasis,
        enhancer_ids=enh_ids,
    )
