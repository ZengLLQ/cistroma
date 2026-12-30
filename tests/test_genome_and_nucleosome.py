"""Unit and thermodynamic invariant tests for genome I/O and nucleosome mechanics."""

from __future__ import annotations

import numpy as np
import pytest

from cistroma.genome import (
    build_canonical_tf_library,
    decode_sequence,
    detect_cpg_islands,
    encode_sequence,
    find_cpg_positions,
    format_bed,
    format_bedgraph,
    format_fasta,
    gc_content,
    generate_synthetic_locus,
    parse_bed,
    parse_fasta,
    reverse_complement,
)
from cistroma.models import GenomicInterval
from cistroma.nucleosome import (
    compute_locus_nucleosomes,
    compute_nucleosome_energy,
    compute_nucleosome_periodicity_spectrum,
    solve_nucleosome_partition,
    verify_partition_derivative,
)


def test_dna_encoding_roundtrip_and_revcomp() -> None:
    seq = "ACGTACGTCCGGTTAA"
    enc = encode_sequence(seq)
    assert decode_sequence(enc) == seq
    assert reverse_complement(seq) == "TTAACCGGACGTACGT"
    assert abs(gc_content("GCGCATAT") - 0.5) < 1e-12
    assert list(find_cpg_positions("ACGTCG")) == [1, 4]


def test_fasta_and_bed_roundtrip() -> None:
    records = [("locus_1", "ACGT" * 25), ("locus_2", "GGCCAA" * 10)]
    fasta_txt = format_fasta(records, line_width=30)
    parsed = parse_fasta(fasta_txt)
    assert parsed == records

    ivs = [
        GenomicInterval("chr8", 100, 300, "ENH_1", "+", 1.25),
        GenomicInterval("chr8", 500, 900, "PROM_1", "-", 2.50),
    ]
    bed_txt = format_bed(ivs)
    parsed_ivs = parse_bed(bed_txt)
    assert len(parsed_ivs) == 2
    assert parsed_ivs[0].start == 100 and parsed_ivs[1].end == 900
    assert ivs[0].distance_to(ivs[1]) == 200
    assert not ivs[0].overlaps(ivs[1])

    bg = format_bedgraph("chr8", np.ones(120, dtype=np.float64), bin_size=50, offset=1000)
    assert len(bg.strip().splitlines()) == 3


def test_cpg_island_detection_on_synthetic_locus() -> None:
    locus = generate_synthetic_locus(length=8000, seed=11)
    assert len(locus.cpg_islands) >= 1
    assert len(locus.promoters()) == 2
    assert len(locus.enhancers()) == 3
    assert len(locus.insulators()) == 2
    # Primary promoter CpG island must pass Gardiner-Garden & Frommer thresholds
    for cgi in locus.cpg_islands:
        assert cgi.gc_fraction >= 0.50
        assert cgi.cpg_obs_exp >= 0.60
        assert cgi.interval.length >= 200


def test_canonical_tf_library_calibration() -> None:
    lib = build_canonical_tf_library()
    assert len(lib) == 10
    for name, pwm in lib.items():
        assert pwm.pfm.shape[1] == 4
        assert np.allclose(np.sum(pwm.pfm, axis=1), 1.0, atol=1e-9)
        # Consensus base at each column has zero mismatch energy
        assert np.allclose(np.min(pwm.energy_matrix, axis=1), 0.0, atol=1e-12)
        assert pwm.information_content > 4.0, f"{name} IC unexpectedly low"


def test_nucleosome_partition_exact_derivative_identity() -> None:
    locus = generate_synthetic_locus(length=4500, seed=17)
    energy = compute_nucleosome_energy(locus.sequence, footprint=147)
    exp_n, deriv_n, rel_err = verify_partition_derivative(
        energy, locus.length, footprint=147, chemical_potential=2.4
    )
    assert exp_n > 10.0
    assert rel_err < 1e-4, f"d(ln Z)/dmu mismatch: {exp_n} vs {deriv_n}"


def test_poly_at_tract_excludes_nucleosomes() -> None:
    rng = np.random.default_rng(5)
    bases = np.array(list("ACGT"))
    seq = list("".join(rng.choice(bases, size=1200)))
    # Insert rigid 35 bp poly-A tract in center
    seq[580:615] = ["A"] * 35
    dna = "".join(seq)
    energy = compute_nucleosome_energy(dna, footprint=147)
    prof = solve_nucleosome_partition(energy, len(dna), footprint=147, chemical_potential=2.5)
    center_occ = float(np.mean(prof.occupancy[585:610]))
    flank_occ = float(np.mean(np.concatenate([prof.occupancy[150:400], prof.occupancy[800:1050]])))
    assert center_occ < flank_occ - 0.15


def test_competing_tf_steric_exclusion_respects_sum_bound() -> None:
    locus = generate_synthetic_locus(length=4000, seed=19)
    energy = compute_nucleosome_energy(locus.sequence, footprint=147)
    tf_sites = [(1000, 14, 12.0), (2000, 14, 12.0)]
    prof_tf = solve_nucleosome_partition(
        energy, locus.length, footprint=147, chemical_potential=2.2, tf_sites=tf_sites
    )
    assert prof_tf.tf_occupancy is not None
    # Total steric coverage (nucleosome + TF) can never exceed 1.0 anywhere
    assert np.all(prof_tf.occupancy + prof_tf.tf_occupancy <= 1.0 + 1e-9)
    assert float(np.mean(prof_tf.tf_occupancy[1000:1014])) > 0.70
    assert float(np.mean(prof_tf.occupancy[1000:1014])) < 0.30


def test_nucleosome_periodicity_spectrum_reasonable_nrl() -> None:
    locus = generate_synthetic_locus(length=8000, seed=23)
    prof = compute_locus_nucleosomes(locus, chemical_potential=2.5)
    nrl, periods, power = compute_nucleosome_periodicity_spectrum(prof.dyad_prob)
    assert 140.0 <= nrl <= 260.0
    assert len(periods) == len(power)
    assert np.all(prof.accessibility >= 0.0) and np.all(prof.accessibility <= 1.0)
    assert detect_cpg_islands("ATATATAT" * 50) == []


def test_invalid_inputs_raise_clean_errors() -> None:
    with pytest.raises(ValueError):
        encode_sequence("ACGTXZ")
    with pytest.raises(ValueError):
        GenomicInterval("chr1", 500, 200)
    with pytest.raises(ValueError):
        compute_nucleosome_energy("ACGT" * 10, footprint=147)
