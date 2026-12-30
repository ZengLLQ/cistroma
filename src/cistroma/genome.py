"""DNA sequence primitives, canonical TF motif libraries, CpG islands, and locus I/O.

Provides deterministic 2-bit base encoding, Gardiner-Garden & Frommer CpG island
identification, a curated library of 10 canonical cis-regulatory transcription
factor PFMs/PWMs (CTCF, SP1, YY1, AP1, NFKB, GATA1, KLF4, MYC, P53, REST),
FASTA/BED/bedGraph parsers and serializers, and a realistic multi-enhancer
cis-regulatory locus generator.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np

from .models import (
    CpGIsland,
    FloatArray,
    GenomicInterval,
    IntArray,
    Locus,
    PWM,
    RegulatoryElement,
)


BASE_TO_INT: Dict[str, int] = {"A": 0, "C": 1, "G": 2, "T": 3}
INT_TO_BASE: Tuple[str, str, str, str] = ("A", "C", "G", "T")
COMPLEMENT_TABLE = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")

# Curated human transcription factor consensus cores and position-specific
# specificity profiles (information-rich JASPAR-like PFMs).
# Tuple fields: (family, consensus_core, specificity, methyl_sensitivity_kT, kd_nM)
CANONICAL_TF_SPECS: Dict[str, Tuple[str, str, float, float, float]] = {
    "CTCF": ("C2H2_ZF", "CCGCGNGGNGGCAG", 0.88, 2.8, 1.8),
    "SP1": ("C2H2_ZF", "GGGGCGGGGC", 0.87, 1.9, 4.2),
    "YY1": ("C2H2_ZF", "CAAGATGGC", 0.85, 0.8, 6.0),
    "AP1": ("bZIP", "TGACTCA", 0.90, -0.4, 3.5),
    "NFKB": ("Rel", "GGGRNTTTCC", 0.86, 1.2, 5.0),
    "GATA1": ("GATA_ZF", "WGATAA", 0.89, 0.3, 4.8),
    "KLF4": ("C2H2_ZF", "GGGTGTGGC", 0.86, -1.6, 5.5),
    "MYC": ("bHLH", "CACGTG", 0.92, 3.1, 2.4),
    "P53": ("p53_DBD", "RRRCATGYYY", 0.85, 0.5, 4.0),
    "REST": ("C2H2_ZF", "TTCAGCACCATGGAC", 0.88, 1.7, 1.5),
}

IUPAC_MAP: Dict[str, Tuple[int, ...]] = {
    "A": (0,),
    "C": (1,),
    "G": (2,),
    "T": (3,),
    "R": (0, 2),
    "Y": (1, 3),
    "W": (0, 3),
    "S": (1, 2),
    "K": (2, 3),
    "M": (0, 1),
    "N": (0, 1, 2, 3),
}


def validate_dna(sequence: str) -> str:
    """Normalize DNA sequence to uppercase and validate strict A/C/G/T alphabet."""
    cleaned = sequence.strip().upper().replace("\n", "").replace(" ", "")
    if not cleaned:
        raise ValueError("DNA sequence must be non-empty")
    invalid = set(cleaned) - {"A", "C", "G", "T"}
    if invalid:
        raise ValueError(f"Unsupported nucleotide symbols in DNA sequence: {sorted(invalid)}")
    return cleaned


def encode_sequence(sequence: str) -> IntArray:
    """Encode an uppercase DNA string into integer array {A:0, C:1, G:2, T:3}."""
    seq = validate_dna(sequence)
    arr = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    out = np.empty(arr.shape[0], dtype=np.int64)
    out[arr == ord("A")] = 0
    out[arr == ord("C")] = 1
    out[arr == ord("G")] = 2
    out[arr == ord("T")] = 3
    return out


def decode_sequence(encoded: IntArray) -> str:
    """Decode an integer array {0,1,2,3} back into an ASCII DNA string."""
    chars = np.array([ord("A"), ord("C"), ord("G"), ord("T")], dtype=np.uint8)
    idx = np.asarray(encoded, dtype=np.int64)
    if np.any((idx < 0) | (idx > 3)):
        raise ValueError("Encoded DNA indices must lie in {0, 1, 2, 3}")
    return bytes(chars[idx]).decode("ascii")


def reverse_complement(sequence: str) -> str:
    """Return the reverse complement of a DNA sequence."""
    return sequence.translate(COMPLEMENT_TABLE)[::-1]


def gc_content(sequence: str) -> float:
    """Compute GC fraction in [0, 1] for a DNA string."""
    if not sequence:
        return 0.0
    seq = sequence.upper()
    return (seq.count("G") + seq.count("C")) / float(len(seq))


def rolling_gc_content(sequence: str, window: int = 100) -> FloatArray:
    """Compute centered sliding-window GC fraction of length len(sequence)."""
    encoded = encode_sequence(sequence)
    is_gc = ((encoded == 1) | (encoded == 2)).astype(np.float64)
    w = max(1, min(window, len(encoded)))
    kernel = np.ones(w, dtype=np.float64) / float(w)
    return np.convolve(is_gc, kernel, mode="same").astype(np.float64)


def find_cpg_positions(sequence: str) -> IntArray:
    """Return 0-based start coordinates of every CG dinucleotide in sequence."""
    encoded = encode_sequence(sequence)
    if len(encoded) < 2:
        return np.zeros(0, dtype=np.int64)
    mask = (encoded[:-1] == 1) & (encoded[1:] == 2)
    return np.flatnonzero(mask).astype(np.int64)


def detect_cpg_islands(
    sequence: str,
    chrom: str = "chr1",
    min_length: int = 200,
    min_gc: float = 0.50,
    min_obs_exp: float = 0.60,
    window: int = 200,
    step: int = 20,
    merge_gap: int = 100,
) -> List[CpGIsland]:
    """Identify CpG islands using Gardiner-Garden & Frommer (1987) criteria.

    A sliding window qualifies when GC fraction >= ``min_gc`` and CpG observed /
    expected ratio ``(N_CpG * W) / (N_C * N_G)`` >= ``min_obs_exp``. Qualifying
    windows within ``merge_gap`` bp are merged and re-evaluated over their full
    merged spans.

    Args:
        sequence: Uppercase DNA sequence.
        chrom: Chromosome identifier for returned intervals.
        min_length: Minimum final CpG island length in bp.
        min_gc: Minimum GC fraction in [0, 1].
        min_obs_exp: Minimum CpG observed/expected ratio.
        window: Sliding window width in bp.
        step: Step size in bp.
        merge_gap: Maximum bp distance to merge adjacent qualifying windows.

    Returns:
        Sorted list of ``CpGIsland`` detections.
    """
    encoded = encode_sequence(sequence)
    n = len(encoded)
    if n < min_length:
        return []

    is_c = (encoded == 1).astype(np.int64)
    is_g = (encoded == 2).astype(np.int64)
    is_cpg = np.zeros(n, dtype=np.int64)
    is_cpg[:-1] = ((encoded[:-1] == 1) & (encoded[1:] == 2)).astype(np.int64)

    cs_c = np.concatenate(([0], np.cumsum(is_c)))
    cs_g = np.concatenate(([0], np.cumsum(is_g)))
    cs_cpg = np.concatenate(([0], np.cumsum(is_cpg)))

    qualifying: List[Tuple[int, int]] = []
    w = min(window, n)
    for start in range(0, n - w + 1, max(1, step)):
        end = start + w
        n_c = int(cs_c[end] - cs_c[start])
        n_g = int(cs_g[end] - cs_g[start])
        n_cpg = int(cs_cpg[end - 1] - cs_cpg[start])
        gc_frac = (n_c + n_g) / float(w)
        denom = float(n_c * n_g)
        obs_exp = (n_cpg * float(w) / denom) if denom > 0.0 else 0.0
        if gc_frac >= min_gc and obs_exp >= min_obs_exp:
            if qualifying and start <= qualifying[-1][1] + merge_gap:
                qualifying[-1] = (qualifying[-1][0], max(qualifying[-1][1], end))
            else:
                qualifying.append((start, end))

    islands: List[CpGIsland] = []
    for idx, (start, end) in enumerate(qualifying, start=1):
        span = end - start
        if span < min_length:
            continue
        n_c = int(cs_c[end] - cs_c[start])
        n_g = int(cs_g[end] - cs_g[start])
        n_cpg = int(cs_cpg[end - 1] - cs_cpg[start])
        gc_frac = (n_c + n_g) / float(span)
        denom = float(n_c * n_g)
        obs_exp = (n_cpg * float(span) / denom) if denom > 0.0 else 0.0
        if gc_frac >= min_gc and obs_exp >= min_obs_exp:
            islands.append(
                CpGIsland(
                    interval=GenomicInterval(
                        chrom=chrom,
                        start=start,
                        end=end,
                        name=f"CGI_{idx}",
                        strand=".",
                        score=round(obs_exp, 4),
                    ),
                    gc_fraction=gc_frac,
                    cpg_obs_exp=obs_exp,
                    cpg_count=n_cpg,
                )
            )
    return islands


def build_pwm_from_pfm(
    name: str,
    pfm: FloatArray,
    family: str = "TF",
    background: Tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25),
    pseudocount: float = 0.02,
    methyl_sensitivity: float = 1.5,
    kd_consensus_nm: float = 5.0,
) -> PWM:
    """Construct a calibrated log-odds and Berg-von Hippel energy PWM from a PFM.

    The energy mismatch matrix is defined as:
        E(i, b) = ln(max_b' P(i, b') / P(i, b))   [in thermal units k_B T]
    so the consensus base at every position has zero mismatch energy ``E(i, b*) = 0``
    and suboptimal bases incur strictly non-negative energetic penalties.
    """
    probs = np.asarray(pfm, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != 4:
        raise ValueError(f"PFM for {name} must have shape (width, 4), got {probs.shape}")
    bg = np.asarray(background, dtype=np.float64)
    bg = bg / np.sum(bg)
    smoothed = probs + pseudocount * bg[None, :]
    smoothed = smoothed / np.sum(smoothed, axis=1, keepdims=True)

    log_odds = np.log2(smoothed / bg[None, :])
    max_p = np.max(smoothed, axis=1, keepdims=True)
    energy_matrix = np.log(max_p / smoothed)

    entropy = -np.sum(smoothed * np.log2(smoothed), axis=1)
    bg_entropy = -float(np.sum(bg * np.log2(bg)))
    ic = float(np.sum(np.maximum(0.0, bg_entropy - entropy)))

    consensus = "".join(INT_TO_BASE[int(idx)] for idx in np.argmax(smoothed, axis=1))
    return PWM(
        name=name,
        family=family,
        pfm=smoothed,
        log_odds=log_odds,
        energy_matrix=energy_matrix,
        consensus=consensus,
        information_content=ic,
        methyl_sensitivity=methyl_sensitivity,
        kd_consensus_nm=kd_consensus_nm,
    )


def build_canonical_tf_library(
    background: Tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25),
) -> Dict[str, PWM]:
    """Build the curated library of 10 canonical human cis-regulatory TF PWMs."""
    library: Dict[str, PWM] = {}
    for tf_name, (family, iupac_core, specificity, methyl_sens, kd_nm) in CANONICAL_TF_SPECS.items():
        width = len(iupac_core)
        pfm = np.zeros((width, 4), dtype=np.float64)
        for pos, symbol in enumerate(iupac_core):
            allowed = IUPAC_MAP[symbol]
            if len(allowed) == 4:
                pfm[pos, :] = 0.25
            else:
                mass_allowed = specificity / float(len(allowed))
                mass_other = (1.0 - specificity) / float(4 - len(allowed))
                pfm[pos, :] = mass_other
                for base_idx in allowed:
                    pfm[pos, base_idx] = mass_allowed
        library[tf_name] = build_pwm_from_pfm(
            name=tf_name,
            pfm=pfm,
            family=family,
            background=background,
            pseudocount=0.01,
            methyl_sensitivity=methyl_sens,
            kd_consensus_nm=kd_nm,
        )
    return library


def sample_sequence_from_pwm(pwm: PWM, rng: np.random.Generator, consensus_bias: float = 0.85) -> str:
    """Sample a realistic DNA motif instance from a PWM (or near-consensus)."""
    bases: List[str] = []
    for pos in range(pwm.width):
        if rng.random() < consensus_bias:
            b_idx = int(np.argmax(pwm.pfm[pos]))
        else:
            b_idx = int(rng.choice(4, p=pwm.pfm[pos]))
        bases.append(INT_TO_BASE[b_idx])
    return "".join(bases)


def _implant_cpg_rich_segment(
    seq_arr: IntArray,
    start: int,
    end: int,
    rng: np.random.Generator,
    target_gc: float = 0.68,
    cpg_boost: float = 0.24,
) -> None:
    """Implant a realistic promoter CpG island sequence into ``seq_arr[start:end]``."""
    p_gc = target_gc / 2.0
    p_at = (1.0 - target_gc) / 2.0
    probs = np.array([p_at, p_gc, p_gc, p_at], dtype=np.float64)
    i = max(0, start)
    hi = min(len(seq_arr), end)
    while i < hi:
        if i + 1 < hi and rng.random() < cpg_boost:
            seq_arr[i] = 1  # C
            seq_arr[i + 1] = 2  # G
            i += 2
        else:
            seq_arr[i] = int(rng.choice(4, p=probs))
            i += 1


def _implant_poly_at_exclusion(seq_arr: IntArray, center: int, half_width: int = 12) -> None:
    """Implant nucleosome-disfavoring poly(dA:dT) tract near an open regulatory core."""
    lo = max(0, center - half_width)
    hi = min(len(seq_arr), center + half_width)
    # Alternating rigid A-tract blocks that strongly destabilize nucleosome wrapping
    for pos in range(lo, hi):
        seq_arr[pos] = 0 if ((pos - lo) % 10 < 7) else 3


def generate_synthetic_locus(
    name: str = "MYC_REGULATORY_LOCUS",
    chrom: str = "chr8",
    offset: int = 127730000,
    length: int = 12000,
    seed: int = 42,
    tf_library: Optional[Dict[str, PWM]] = None,
) -> Locus:
    """Generate a realistic multi-enhancer cis-regulatory chromosomal locus.

    The locus includes:
    - A primary promoter with a CpG island, canonical TSS, poly(dA:dT) NFR core,
      and planted SP1/YY1/MYC promoter motifs.
    - A secondary downstream promoter to test target specificity and ABC normalization.
    - Three distal enhancers (strong proximal, moderate distal, and insulated far)
      bearing planted AP1, NFKB, GATA1, and KLF4 binding motifs plus nucleosome-excluding
      NFR tracts.
    - Two directional CTCF insulator boundaries flanking the primary regulatory domain.

    Args:
        name: Locus name.
        chrom: Chromosome name.
        offset: Genomic coordinate offset in bp.
        length: Total locus length in bp (>= 4000).
        seed: Random seed for exact reproducibility.
        tf_library: Optional TF PWM dictionary; defaults to canonical library.

    Returns:
        Fully annotated ``Locus`` instance.
    """
    if length < 4000:
        raise ValueError("Synthetic regulatory locus length must be at least 4000 bp")

    rng = np.random.default_rng(seed)
    lib = tf_library if tf_library is not None else build_canonical_tf_library()

    # Background vertebrate DNA (~44% GC with CpG depletion via Markov transition)
    seq_arr = np.zeros(length, dtype=np.int64)
    base_probs = np.array([0.28, 0.22, 0.22, 0.28], dtype=np.float64)
    seq_arr[0] = int(rng.choice(4, p=base_probs))
    for i in range(1, length):
        if seq_arr[i - 1] == 1:  # C -> suppress CG dinucleotide in background
            p_next = np.array([0.34, 0.26, 0.05, 0.35], dtype=np.float64)
        else:
            p_next = base_probs
        seq_arr[i] = int(rng.choice(4, p=p_next))

    # Scaled coordinates across arbitrary locus lengths
    def pos_at(frac: float) -> int:
        return int(round(frac * length))

    ctcf_left_pos = pos_at(0.10)
    enh_dist_center = pos_at(0.24)
    enh_prox_center = pos_at(0.41)
    prom1_tss = pos_at(0.56)
    ctcf_right_pos = pos_at(0.73)
    enh3_center = pos_at(0.84)
    prom2_tss = pos_at(0.91)

    # Implant promoter CpG islands (primary strong CGI + secondary weaker CGI)
    _implant_cpg_rich_segment(seq_arr, prom1_tss - 450, prom1_tss + 450, rng, target_gc=0.69, cpg_boost=0.25)
    _implant_cpg_rich_segment(seq_arr, prom2_tss - 250, prom2_tss + 250, rng, target_gc=0.62, cpg_boost=0.20)

    # Implant poly(dA:dT) NFR tracts at enhancers and upstream promoter core
    for center in (enh_dist_center - 45, enh_prox_center - 40, prom1_tss - 85, enh3_center - 35):
        _implant_poly_at_exclusion(seq_arr, center, half_width=14)

    planted: List[Tuple[str, int, str]] = []

    def plant(tf_name: str, start: int, strand: str = "+") -> None:
        pwm = lib[tf_name]
        motif_seq = sample_sequence_from_pwm(pwm, rng, consensus_bias=0.95)
        if strand == "-":
            motif_seq = reverse_complement(motif_seq)
        end = start + len(motif_seq)
        if 0 <= start and end <= length:
            seq_arr[start:end] = encode_sequence(motif_seq)
            planted.append((tf_name, start, strand))

    # Plant CTCF insulator boundaries
    plant("CTCF", ctcf_left_pos - 7, "+")
    plant("CTCF", ctcf_right_pos - 7, "-")

    # Plant enhancer TF clusters (cooperative pairs within 20-35 bp)
    plant("KLF4", enh_dist_center - 18, "+")
    plant("AP1", enh_dist_center + 12, "-")
    plant("GATA1", enh_dist_center + 34, "+")

    plant("AP1", enh_prox_center - 20, "+")
    plant("NFKB", enh_prox_center + 6, "+")
    plant("GATA1", enh_prox_center + 38, "-")

    plant("P53", enh3_center - 15, "+")
    plant("AP1", enh3_center + 18, "+")

    # Plant promoter regulatory motifs around primary and secondary TSS
    plant("SP1", prom1_tss - 140, "+")
    plant("MYC", prom1_tss - 55, "+")
    plant("YY1", prom1_tss + 25, "+")
    plant("SP1", prom2_tss - 110, "+")
    plant("REST", pos_at(0.67), "-")

    sequence = decode_sequence(seq_arr)
    cpg_islands = detect_cpg_islands(sequence, chrom=chrom)

    elements = [
        RegulatoryElement(
            element_id="CTCF_LEFT",
            kind="insulator",
            interval=GenomicInterval(chrom, ctcf_left_pos - 60, ctcf_left_pos + 60, "CTCF_LEFT", "+", 0.92),
            activity=0.45,
            h3k27ac=0.2,
            insulation_strength=0.72,
        ),
        RegulatoryElement(
            element_id="ENH_DIST",
            kind="enhancer",
            interval=GenomicInterval(chrom, enh_dist_center - 200, enh_dist_center + 200, "ENH_DIST", ".", 0.80),
            activity=0.80,
            h3k27ac=2.1,
            target_gene="MYC",
        ),
        RegulatoryElement(
            element_id="ENH_PROX",
            kind="enhancer",
            interval=GenomicInterval(chrom, enh_prox_center - 220, enh_prox_center + 220, "ENH_PROX", ".", 0.92),
            activity=0.92,
            h3k27ac=2.9,
            target_gene="MYC",
        ),
        RegulatoryElement(
            element_id="PROM_MYC",
            kind="promoter",
            interval=GenomicInterval(chrom, prom1_tss - 300, prom1_tss + 300, "PROM_MYC", "+", 0.96),
            activity=0.95,
            h3k27ac=3.4,
            target_gene="MYC",
            tss=prom1_tss,
        ),
        RegulatoryElement(
            element_id="CTCF_RIGHT",
            kind="insulator",
            interval=GenomicInterval(chrom, ctcf_right_pos - 60, ctcf_right_pos + 60, "CTCF_RIGHT", "-", 0.95),
            activity=0.48,
            h3k27ac=0.2,
            insulation_strength=0.78,
        ),
        RegulatoryElement(
            element_id="ENH_FAR",
            kind="enhancer",
            interval=GenomicInterval(chrom, enh3_center - 190, enh3_center + 190, "ENH_FAR", ".", 0.72),
            activity=0.72,
            h3k27ac=1.6,
            target_gene="PVT1",
        ),
        RegulatoryElement(
            element_id="PROM_PVT1",
            kind="promoter",
            interval=GenomicInterval(chrom, prom2_tss - 250, prom2_tss + 250, "PROM_PVT1", "+", 0.78),
            activity=0.78,
            h3k27ac=2.0,
            target_gene="PVT1",
            tss=prom2_tss,
        ),
    ]

    return Locus(
        name=name,
        chrom=chrom,
        offset=offset,
        sequence=sequence,
        elements=elements,
        cpg_islands=cpg_islands,
        planted_motifs=planted,
    )


def format_fasta(records: Sequence[Tuple[str, str]], line_width: int = 80) -> str:
    """Serialize ``(header, sequence)`` pairs to standard multi-line FASTA text."""
    lines: List[str] = []
    for header, seq in records:
        lines.append(f">{header}")
        for idx in range(0, len(seq), line_width):
            lines.append(seq[idx : idx + line_width])
    return "\n".join(lines) + "\n"


def parse_fasta(text: str) -> List[Tuple[str, str]]:
    """Parse FASTA text into a list of ``(header, uppercase_sequence)`` tuples."""
    records: List[Tuple[str, str]] = []
    current_header: Optional[str] = None
    chunks: List[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if current_header is not None:
                records.append((current_header, validate_dna("".join(chunks))))
            current_header = line[1:].strip()
            chunks = []
        else:
            chunks.append(line)
    if current_header is not None:
        records.append((current_header, validate_dna("".join(chunks))))
    return records


def format_bed(intervals: Iterable[GenomicInterval]) -> str:
    """Serialize genomic intervals into standard 6-column BED format."""
    lines: List[str] = []
    for iv in intervals:
        lines.append(
            f"{iv.chrom}\t{iv.start}\t{iv.end}\t{iv.name}\t{iv.score:.4f}\t{iv.strand}"
        )
    return "\n".join(lines) + ("\n" if lines else "")


def parse_bed(text: str) -> List[GenomicInterval]:
    """Parse 3- to 6-column BED text into ``GenomicInterval`` objects."""
    intervals: List[GenomicInterval] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("track") or line.startswith("browser"):
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            parts = line.split()
        if len(parts) < 3:
            raise ValueError(f"Malformed BED line: {raw_line!r}")
        chrom = parts[0]
        start = int(parts[1])
        end = int(parts[2])
        name = parts[3] if len(parts) >= 4 else "."
        score = float(parts[4]) if len(parts) >= 5 else 0.0
        strand = parts[5] if len(parts) >= 6 else "."
        intervals.append(GenomicInterval(chrom, start, end, name, strand, score))
    return intervals


def format_bedgraph(chrom: str, signal: FloatArray, bin_size: int = 50, offset: int = 0) -> str:
    """Serialize a dense per-bp numeric track into binned bedGraph format."""
    arr = np.asarray(signal, dtype=np.float64)
    lines: List[str] = []
    for start in range(0, len(arr), bin_size):
        end = min(len(arr), start + bin_size)
        val = float(np.mean(arr[start:end]))
        lines.append(f"{chrom}\t{offset + start}\t{offset + end}\t{val:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")
