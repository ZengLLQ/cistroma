"""Typed data structures for the Cistroma cis-regulatory epigenomics suite.

All genomic coordinates follow 0-based half-open BED conventions ``[start, end)``
relative to the simulated or parsed chromosomal locus unless explicitly noted as
TSS-relative signed distances in base pairs (bp). Physical energies are reported
in kcal/mol or dimensionless thermal units (k_B T) as documented per field.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class GenomicInterval:
    """Half-open genomic coordinate interval [start, end) on a chromosome.

    Attributes:
        chrom: Chromosome or contig identifier (e.g. ``chr11``).
        start: 0-based inclusive start coordinate in bp.
        end: 0-based exclusive end coordinate in bp.
        name: Human-readable feature label.
        strand: Genomic strand (``'+'``, ``'-'``, or ``'.'``).
        score: Optional quantitative score attached to the interval.
    """

    chrom: str
    start: int
    end: int
    name: str = "."
    strand: str = "+"
    score: float = 0.0

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < self.start:
            raise ValueError(
                f"Invalid genomic interval [{self.start}, {self.end}) for {self.name}"
            )
        if self.strand not in {"+", "-", "."}:
            raise ValueError(f"Unsupported strand: {self.strand!r}")

    @property
    def length(self) -> int:
        """Interval span in base pairs."""
        return self.end - self.start

    @property
    def midpoint(self) -> int:
        """Integer midpoint coordinate in base pairs."""
        return (self.start + self.end) // 2

    def overlaps(self, other: "GenomicInterval") -> bool:
        """Return True if intervals share at least 1 bp on the same chromosome."""
        return (
            self.chrom == other.chrom
            and self.start < other.end
            and other.start < self.end
        )

    def distance_to(self, other: "GenomicInterval") -> int:
        """Minimum base-pair gap between two intervals on the same chromosome."""
        if self.chrom != other.chrom:
            raise ValueError(
                f"Cannot compute distance across chromosomes {self.chrom} and {other.chrom}"
            )
        if self.overlaps(other):
            return 0
        if self.end <= other.start:
            return other.start - self.end
        return self.start - other.end


@dataclass(frozen=True)
class RegulatoryElement:
    """Annotated cis-regulatory element within a genomic locus.

    Attributes:
        element_id: Unique identifier (e.g. ``ENH_1``, ``PROM_MYC``, ``CTCF_L``).
        kind: Element class: ``'promoter'``, ``'enhancer'``, ``'insulator'``, or ``'silencer'``.
        interval: Coordinates relative to locus origin [0, L).
        activity: Intrinsic chromatin activation strength in [0, 1].
        h3k27ac: Normalized H3K27ac ChIP-seq enrichment signal.
        insulation_strength: Fraction of cross-boundary 3D contact attenuated in [0, 1].
        target_gene: Optional associated gene symbol (for promoters or ground-truth links).
        tss: Optional transcription start site coordinate for promoter elements.
    """

    element_id: str
    kind: str
    interval: GenomicInterval
    activity: float = 0.8
    h3k27ac: float = 1.0
    insulation_strength: float = 0.0
    target_gene: Optional[str] = None
    tss: Optional[int] = None

    def __post_init__(self) -> None:
        valid_kinds = {"promoter", "enhancer", "insulator", "silencer"}
        if self.kind not in valid_kinds:
            raise ValueError(f"Unsupported element kind {self.kind!r}; expected one of {valid_kinds}")
        if not 0.0 <= self.insulation_strength <= 1.0:
            raise ValueError("insulation_strength must lie in [0, 1]")


@dataclass(frozen=True)
class CpGIsland:
    """Detected CpG island interval following Gardiner-Garden & Frommer criteria."""

    interval: GenomicInterval
    gc_fraction: float
    cpg_obs_exp: float
    cpg_count: int


@dataclass
class Locus:
    """Complete cis-regulatory chromosomal locus with DNA sequence and annotations.

    Attributes:
        name: Locus name (e.g. ``MYC_PVT1_LOCUS``).
        chrom: Chromosome identifier.
        offset: Genomic start coordinate of position 0 on the chromosome.
        sequence: Uppercase DNA string composed of ``A``, ``C``, ``G``, ``T``.
        elements: Ordered cis-regulatory elements (promoters, enhancers, insulators).
        cpg_islands: Detected CpG islands along the sequence.
        planted_motifs: Optional ground-truth transcription factor binding sites.
    """

    name: str
    chrom: str
    offset: int
    sequence: str
    elements: List[RegulatoryElement] = field(default_factory=list)
    cpg_islands: List[CpGIsland] = field(default_factory=list)
    planted_motifs: List[Tuple[str, int, str]] = field(default_factory=list)

    @property
    def length(self) -> int:
        """Locus DNA length in base pairs."""
        return len(self.sequence)

    def promoters(self) -> List[RegulatoryElement]:
        """Return all annotated promoter elements."""
        return [e for e in self.elements if e.kind == "promoter"]

    def enhancers(self) -> List[RegulatoryElement]:
        """Return all annotated enhancer elements."""
        return [e for e in self.elements if e.kind == "enhancer"]

    def insulators(self) -> List[RegulatoryElement]:
        """Return all annotated CTCF/insulator elements."""
        return [e for e in self.elements if e.kind == "insulator"]


@dataclass(frozen=True)
class PWM:
    """Position Weight Matrix and thermodynamic binding parameters for a TF motif.

    Attributes:
        name: Canonical transcription factor identifier.
        family: DNA-binding domain family (e.g. ``C2H2_ZF``, ``bZIP``, ``bHLH``).
        pfm: Position frequency matrix of shape ``(width, 4)`` in A, C, G, T order.
        log_odds: Log2 odds ratio matrix of shape ``(width, 4)``.
        energy_matrix: Binding free-energy mismatch matrix in k_B T (0 at consensus).
        consensus: Consensus sequence string.
        information_content: Total motif information content in bits.
        methyl_sensitivity: Signed mCpG affinity shift in k_B T per methylated CpG
            (positive values penalize methylated DNA, negative values favor mCpG).
        kd_consensus_nm: Dissociation constant at consensus in nanomolar (nM).
    """

    name: str
    family: str
    pfm: FloatArray
    log_odds: FloatArray
    energy_matrix: FloatArray
    consensus: str
    information_content: float
    methyl_sensitivity: float = 1.5
    kd_consensus_nm: float = 5.0

    @property
    def width(self) -> int:
        """Motif length in base pairs."""
        return int(self.pfm.shape[0])


@dataclass
class NucleosomeProfile:
    """Equilibrium statistical-mechanical nucleosome positioning profile.

    Attributes:
        binding_energy: Sequence-dependent nucleosome formation energy E(i) in k_B T
            for nucleosome start positions i in [0, L - footprint].
        start_prob: Exact transfer-matrix start probability P_start(i).
        dyad_prob: Exact dyad-center probability shifted by footprint // 2.
        occupancy: Per-base-pair nucleosome coverage O(x) in [0, 1].
        accessibility: Linker accessibility A(x) = 1 - O(x) in [0, 1].
        log_partition: Exact log grand-canonical partition function ln(Z).
        expected_nucleosomes: Expected total bound nucleosome count <N>.
        chemical_potential: Applied nucleosome chemical potential mu in k_B T.
        footprint: Nucleosome wrapped DNA footprint in bp (default 147).
        tf_occupancy: Optional competing total TF occupancy per bp in [0, 1].
    """

    binding_energy: FloatArray
    start_prob: FloatArray
    dyad_prob: FloatArray
    occupancy: FloatArray
    accessibility: FloatArray
    log_partition: float
    expected_nucleosomes: float
    chemical_potential: float
    footprint: int = 147
    tf_occupancy: Optional[FloatArray] = None


@dataclass
class ATACDataset:
    """Simulated or parsed paired-end ATAC-seq cleavage and fragment profiles.

    Attributes:
        cuts_raw: Raw 5' Tn5 transposition cut counts per base pair (length L).
        cuts_shifted: +4/-5 bp strand-shifted Tn5 insertion counts per base pair.
        fragment_coverage: Paired-end fragment pileup coverage per base pair.
        fragment_lengths: Array of simulated paired-end fragment lengths in bp.
        nfr_fraction: Fraction of fragments shorter than 100 bp.
        mono_nuc_fraction: Fraction of fragments in [150, 260] bp.
        tss_enrichment: Ratio of signal at TSS +/- 100 bp vs flanking background.
        total_fragments: Total number of paired-end fragments.
    """

    cuts_raw: FloatArray
    cuts_shifted: FloatArray
    fragment_coverage: FloatArray
    fragment_lengths: IntArray
    nfr_fraction: float
    mono_nuc_fraction: float
    tss_enrichment: float
    total_fragments: int


@dataclass(frozen=True)
class Peak:
    """Called open-chromatin ATAC-seq peak with local Poisson statistics."""

    interval: GenomicInterval
    summit: int
    summit_height: float
    fold_enrichment: float
    neg_log10_p: float
    neg_log10_q: float
    local_lambda: float


@dataclass
class FootprintResult:
    """Tn5 bias-corrected transcription factor footprint analysis at motif instances.

    Attributes:
        tf_name: Transcription factor motif name.
        n_sites: Number of open-chromatin motif instances aggregated.
        flank_bp: Half-width of aggregate window in bp.
        expected_profile: Tn5 sequence-bias expected cleavage profile.
        observed_profile: Observed Tn5 cleavage profile.
        corrected_profile: Log2(observed / expected) bias-corrected profile.
        footprint_depth: Mean flank signal minus center motif signal.
        flank_accessibility: Mean Tn5 accessibility across flanking shoulders.
        binding_score: Composite TOBIAS-like binding score.
        p_value: One-sided permutation/t-test significance of center protection.
    """

    tf_name: str
    n_sites: int
    flank_bp: int
    expected_profile: FloatArray
    observed_profile: FloatArray
    corrected_profile: FloatArray
    footprint_depth: float
    flank_accessibility: float
    binding_score: float
    p_value: float


@dataclass
class ChromatinSegmentation:
    """4-state chromatin Hidden Markov Model segmentation results.

    States are indexed as:
    0 = Heterochromatin, 1 = Nucleosome_Dyad, 2 = NFR, 3 = TF_Footprint.
    """

    state_names: Tuple[str, ...]
    viterbi_states: IntArray
    posteriors: FloatArray
    log_likelihood_trace: List[float]
    transition_matrix: FloatArray
    emission_means: FloatArray
    emission_stds: FloatArray


@dataclass(frozen=True)
class MotifHit:
    """Scored transcription factor binding site match along a locus."""

    tf_name: str
    start: int
    end: int
    strand: str
    sequence: str
    log_odds_score: float
    p_value: float
    delta_g_kt: float
    occupancy: float
    cpg_methylation: float


@dataclass(frozen=True)
class OffTargetHit:
    """Indexed genomic off-target match for a candidate sgRNA spacer."""

    chrom: str
    position: int
    strand: str
    target_sequence: str
    pam: str
    mismatches: int
    mismatch_positions: Tuple[int, ...]
    cfd_score: float
    mit_score: float
    chromatin_accessibility: float
    chromatin_weighted_cfd: float
    overlaps_regulatory: bool


@dataclass(frozen=True)
class GuideCandidate:
    """Chromatin-aware CRISPRi / CRISPRa / CRISPRoff / CRISPRon sgRNA candidate."""

    guide_id: str
    modality: str
    spacer: str
    pam: str
    position: int
    strand: str
    target_element: str
    tss_distance: int
    gc_content: float
    delta_g_hybrid: float
    self_fold_penalty: float
    sequence_score: float
    position_score: float
    chromatin_score: float
    cpg_durability_score: float
    on_target_score: float
    mit_specificity: float
    cfd_specificity: float
    chromatin_weighted_specificity: float
    composite_score: float
    off_target_count: int
    top_off_targets: Tuple[OffTargetHit, ...] = ()


@dataclass(frozen=True)
class ScreenHit:
    """Gene or cis-regulatory element hit from pooled CRISPRi/a RRA screen analysis."""

    element_id: str
    n_guides: int
    median_lfc: float
    rra_score: float
    p_value: float
    fdr_q: float
    direction: str


@dataclass
class ChromatinTrajectory:
    """Time-course trajectory of 1D epigenetic mark spreading and heritability.

    Attributes:
        modality: Perturbation effector (``'crispri'``, ``'crisproff'``, ``'crispron'``, ``'crispra'``).
        times_days: Time grid in days of shape ``(T,)``.
        positions_bp: Nucleosome center coordinates in bp of shape ``(N,)``.
        active: Active H3K27ac/H3K4me3 occupancy field ``(T, N)`` in [0, 1].
        unmodified: Unmodified nucleosome fraction ``(T, N)`` in [0, 1].
        repressed: Repressed H3K9me3/HP1 occupancy field ``(T, N)`` in [0, 1].
        methylation: Coupled CpG DNA methylation field ``(T, N)`` in [0, 1].
        washout_day: Day when dCas9 effector recruitment ceases.
        memory_half_life_days: Post-washout persistence half-life of repression/activation.
        silenced_fraction_end: Mean repression across target promoter at final time point.
        boundary_leakage: Fraction of H3K9me3 spreading crossing the nearest CTCF barrier.
        cell_divisions: Number of mitotic replication cycles traversed.
    """

    modality: str
    times_days: FloatArray
    positions_bp: FloatArray
    active: FloatArray
    unmodified: FloatArray
    repressed: FloatArray
    methylation: FloatArray
    washout_day: float
    memory_half_life_days: float
    silenced_fraction_end: float
    boundary_leakage: float
    cell_divisions: int


@dataclass(frozen=True)
class CpGSite:
    """Single-CpG bisulfite sequencing observation across two conditions."""

    position: int
    ctrl_meth: int
    ctrl_total: int
    treat_meth: int
    treat_total: int
    delta_beta: float
    p_value: float
    q_value: float


@dataclass(frozen=True)
class DMRRegion:
    """Differentially methylated region segmented from smoothed WGBS profiles."""

    start: int
    end: int
    n_cpgs: int
    mean_ctrl_beta: float
    mean_treat_beta: float
    mean_delta_beta: float
    stouffer_z: float
    p_value: float
    q_value: float
    direction: str


@dataclass(frozen=True)
class ABCLink:
    """Activity-by-Contact enhancer-promoter regulatory link."""

    enhancer_id: str
    promoter_id: str
    gene_name: str
    distance_bp: int
    activity: float
    contact: float
    insulation_factor: float
    abc_score: float
    predicted_lfc_crispri: float


@dataclass
class CircuitSimulation:
    """Coupled multi-gene cis-regulatory circuit ODE perturbation results.

    Attributes:
        times_hours: Simulation time grid in hours.
        gene_names: Ordered target gene names.
        mrna_baseline: Baseline mRNA concentrations (molecules/cell) ``(T, G)``.
        mrna_perturbed: Perturbed mRNA concentrations ``(T, G)``.
        protein_perturbed: Perturbed protein concentrations ``(T, G)``.
        fano_factors: Steady-state transcriptional bursting Fano factors per gene.
        relative_expression: Final perturbed / baseline expression ratio per gene.
        epistasis_matrix: Pairwise dual-enhancer epistasis deviations ``(E, E)``.
        enhancer_ids: Ordered enhancer identifiers matching ``epistasis_matrix``.
    """

    times_hours: FloatArray
    gene_names: List[str]
    mrna_baseline: FloatArray
    mrna_perturbed: FloatArray
    protein_perturbed: FloatArray
    fano_factors: Dict[str, float]
    relative_expression: Dict[str, float]
    epistasis_matrix: FloatArray
    enhancer_ids: List[str]


@dataclass
class CalibrationReport:
    """Bounded TRF calibration and Fisher Information uncertainty estimates."""

    parameter_names: List[str]
    true_values: Dict[str, float]
    estimated_values: Dict[str, float]
    std_errors: Dict[str, float]
    ci95_low: Dict[str, float]
    ci95_high: Dict[str, float]
    rmse: float
    r_squared: float
    fim_condition_number: float
    converged: bool


@dataclass
class SobolReport:
    """Morris elementary effects and Jansen-Saltelli Sobol global sensitivity."""

    output_name: str
    parameter_names: List[str]
    morris_mu_star: Dict[str, float]
    morris_sigma: Dict[str, float]
    sobol_s1: Dict[str, float]
    sobol_st: Dict[str, float]
    output_mean: float
    output_std: float
    n_samples: int


@dataclass(frozen=True)
class InvariantCheck:
    """Outcome of a single physical, thermodynamic, or statistical invariant audit."""

    name: str
    passed: bool
    observed: float
    threshold: str
    detail: str
