# This source code is part of the Biotite package and is distributed
# under the 3-Clause BSD License. Please see 'LICENSE.rst' for further
# information.

import numpy as np
import pytest
import biotite.sequence as seq
import biotite.sequence.align as align
import biotite.sequence.graphics as graphics


def test_from_alignment():
    seq1 = seq.NucleotideSequence("CGTCAT")
    seq2 = seq.NucleotideSequence("TCATGC")
    ali_str = ["CGTCAT--", "--TCATGC"]
    trace = align.Alignment.trace_from_strings(ali_str)
    alignment = align.Alignment([seq1, seq2], trace, None)

    profile = seq.SequenceProfile.from_alignment(alignment)
    symbols = np.array(
        [
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 2],
            [0, 2, 0, 0],
            [2, 0, 0, 0],
            [0, 0, 0, 2],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
        ]
    )
    gaps = np.array([1, 1, 0, 0, 0, 0, 1, 1])
    alphabet = seq.Alphabet(["A", "C", "G", "T"])
    assert np.array_equal(symbols, profile.symbols)
    assert np.array_equal(gaps, profile.gaps)
    assert alphabet == profile.alphabet


def test_to_consensus_nuc():
    symbols = np.array(
        [
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 2],
            [0, 2, 0, 0],
            [2, 0, 0, 0],
            [0, 0, 0, 2],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
        ]
    )
    gaps = np.array([1, 1, 0, 0, 0, 0, 1, 1])
    alphabet = seq.Alphabet(["A", "C", "G", "T"])
    profile = seq.SequenceProfile(symbols, gaps, alphabet)

    assert seq.NucleotideSequence("CGTCATGC") == profile.to_consensus()


def test_to_consensus_nuc_ambiguous():
    symbols = np.array(
        [
            [1, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 2],
            [0, 2, 0, 0],
            [2, 0, 0, 0],
            [0, 0, 0, 2],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
        ]
    )
    gaps = np.array([1, 1, 0, 0, 0, 0, 1, 1])
    alphabet = seq.Alphabet(["A", "C", "G", "T"])
    profile = seq.SequenceProfile(symbols, gaps, alphabet)

    assert seq.NucleotideSequence("MGTCATGC") == profile.to_consensus()


def test_to_consensus_prot():
    # Avidin protein sequence
    seq1 = seq.ProteinSequence(
        "MVHATSPLLLLLLLSLALVAPGLSARKCSLTGKWTNDLGSNMTIGAVNSRGEFTGTYITAVTATSNEIKESPLHGTQNTINKRTQP"
        "TFGFTVNWKFSESTTVFTGQCFIDRNGKEVLKTMWLLRSSVNDIGDDWKATRVGINIFTRLRTQKE"
    )
    # Streptavidin protein sequence
    seq2 = seq.ProteinSequence(
        "MRKIVVAAIAVSLTTVSITASASADPSKDSKAQVSAAEAGITGTWYNQLGSTFIVTAGADGALTGTYESAVGNAESRYVLTGRYDSA"
        "PATDGSGTALGWTVAWKNNYRNAHSATTWSGQYVGGAEARINTQWLLTSGTTEANAWKSTLVGHDTFTKVKPSAASIDAAKKAGVNN"
        "GNPLDAVQQ"
    )
    matrix = align.SubstitutionMatrix.std_protein_matrix()
    alignment = align.align_optimal(seq1, seq2, matrix)[0]

    profile = seq.SequenceProfile.from_alignment(alignment)
    assert (
        seq.ProteinSequence(
            "MRHIATAAIALSLLLLSITALASADPGKDSKAQLSAAEAGITGKWTNDLGSNFIIGAVGADGAFTGTYESAVGNAESNEIKEGPLD"
            "GAPATDGKGTALGWTFAFKNNWKFAESATTFSGQCFGGADARINGKELLTKGTMEANAWKSTLLGHDSFSKVKDIAADIDAAKKAG"
            "INIFNPLDAQKE"
        )
        == profile.to_consensus()
    )


def test_prot_profile_with_gaps():
    # 10 short seqs - the K pos in the first seq will end up with 9 of 10 gaps
    # the P near the end is missing in 4 of the 10 sequences, so the consensus
    #     will have the P, but the seq logo would have a mix of P and gap at
    #     that position so we can see how the height changes with the
    #     count_gaps param
    # E.g. can paste into: https://weblogo.berkeley.edu/logo.cgi
    seqs_str = """
MVHATSPKLDRPGRI
MAHASAP-LDRPGRI
MVHAESA-LDRPGRI
MAHATSA-LDRPGRI
MVHVSAP-LDRPGRI
MAHISAP-LDRPGRI
MVHLESA-LDR-GRI
MAHIDSP-LDR-GRI
MAHASAP-LDR-GRI
MVHATAP-LDR-GRI
""".strip()
    # remove the gaps before saving as sequences (I keep them above for clarity
    # to devs and so we can paste into WebLogo to see how the logo "should" look)

    sequences = [seq.ProteinSequence(a.replace("-", "")) for a in seqs_str.splitlines()]
    matrix = align.SubstitutionMatrix.std_protein_matrix()
    msa, _, _, _ = align.align_multiple(sequences, matrix=matrix)

    # confirm the gapped alignment puts the gap where we expected
    assert msa.get_gapped_sequences()[0] == "MVHATSPKLDRPGRI"
    assert msa.get_gapped_sequences()[1] == "MAHASAP-LDRPGRI"
    assert msa.get_gapped_sequences()[9] == "MVHATAP-LDR-GRI"

    # make the profile and calculate the consensus (it should have a * char
    # in the K position since only 1 of 10 seqs has a K, the rest are gaps)
    profile = seq.SequenceProfile.from_alignment(msa)
    assert "MAHASAP*LDRPGRI" == str(profile.to_consensus(count_prot_gaps=True))

    freq_orig = graphics.logo._get_freq(profile)
    assert freq_orig[7][23] == 0.0

    # the 8th position should have a frequency of 0.9 for index 23 (* == gap)
    # the 12th position should have a frequency of 0.4 for index 23
    freq_gaps = graphics.logo._get_freq(profile, count_gaps=True)
    assert freq_gaps[7][23] == 0.9
    assert freq_gaps[11][23] == 0.4

    # not sure how to test if plots look right, so change this to True 
    # when you are actively adjusting the code
    if True:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(8.0, 6.0))

        # default logo
        ax = axes[0]
        graphics.plot_sequence_logo(ax, profile)
        ax.set_title("default mode, standard colors")

        # change letter 23: #FFFFFF value to #222222 so we can see if gaps are in the logo
        scheme = graphics.logo.get_color_scheme("flower", profile.alphabet)
        scheme[23] = "#222222"

        ax = axes[1]
        graphics.plot_sequence_logo(ax, profile, scheme=scheme, count_gaps=True, family="monospace")
        ax.set_title("count_gaps=True, modified colors, family=monospace (better I)")

        ax = axes[2]
        # showing that we can't simply add *'s to the profile.symbols they could
        # end up showing floating letters
        profile.symbols = freq_gaps * len(sequences)
        graphics.plot_sequence_logo(ax, profile, scheme=scheme)
        ax.set_title("added * to profile.symbols for gaps, modified colors")

        fig.tight_layout()
        plt.show()

def test_new_position_matrices():
    seqs = [
        seq.NucleotideSequence("AAGAAT"),
        seq.NucleotideSequence("ATCATA"),
        seq.NucleotideSequence("AAGTAA"),
        seq.NucleotideSequence("AACAAA"),
        seq.NucleotideSequence("ATTAAA"),
        seq.NucleotideSequence("AAGAAT"),
    ]

    alignment = align.Alignment(
        sequences=seqs,
        trace=np.tile(np.arange(len(seqs[0])), len(seqs))
        .reshape(len(seqs), len(seqs[0]))
        .transpose(),
        score=0,
    )

    profile = seq.SequenceProfile.from_alignment(alignment)

    probability_matrix = np.array(
        [
            [
                1.0,
                0.0,
                0.0,
                0.0,
            ],
            [0.66666667, 0.0, 0.0, 0.33333333],
            [0.0, 0.33333333, 0.5, 0.16666667],
            [0.83333333, 0.0, 0.0, 0.16666667],
            [0.83333333, 0.0, 0.0, 0.16666667],
            [0.66666667, 0.0, 0.0, 0.33333333],
        ]
    )

    ppm = profile.probability_matrix()

    assert np.allclose(probability_matrix, ppm, atol=1e-3)

    probability = profile.sequence_probability(seq.NucleotideSequence("AAAAAA"))

    assert probability == 0.0

    ppm = profile.probability_matrix(pseudocount=1)

    probability_matrix = np.array(
        [
            [0.89285714, 0.03571429, 0.03571429, 0.03571429],
            [0.60714286, 0.03571429, 0.03571429, 0.32142857],
            [0.03571429, 0.32142857, 0.46428571, 0.17857143],
            [0.75, 0.03571429, 0.03571429, 0.17857143],
            [0.75, 0.03571429, 0.03571429, 0.17857143],
            [0.60714286, 0.03571429, 0.03571429, 0.32142857],
        ]
    )

    assert np.allclose(probability_matrix, ppm, atol=1e-3)

    probability = profile.sequence_probability(
        seq.NucleotideSequence("AAAAAA"), pseudocount=1
    )

    assert probability == pytest.approx(0.0066, abs=1e-3)

    log_odds_matrix = np.array(
        [
            [1.83650127, -2.80735492, -2.80735492, -2.80735492],
            [1.28010792, -2.80735492, -2.80735492, 0.36257008],
            [-2.80735492, 0.36257008, 0.8930848, -0.48542683],
            [1.5849625, -2.80735492, -2.80735492, -0.48542683],
            [1.5849625, -2.80735492, -2.80735492, -0.48542683],
            [1.28010792, -2.80735492, -2.80735492, 0.36257008],
        ]
    )

    pwm = profile.log_odds_matrix(pseudocount=1)

    assert np.allclose(log_odds_matrix, pwm, atol=1e-3)

    score = profile.sequence_score(seq.NucleotideSequence("AAAAAA"), pseudocount=1)

    assert score == pytest.approx(4.7593, abs=1e-3)
