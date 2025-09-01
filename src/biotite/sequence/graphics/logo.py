# This source code is part of the Biotite package and is distributed
# under the 3-Clause BSD License. Please see 'LICENSE.rst' for further
# information.

__name__ = "biotite.sequence.graphics"
__author__ = "Patrick Kunzmann"
__all__ = ["plot_sequence_logo"]

import numpy as np
from biotite.sequence.alphabet import LetterAlphabet
from biotite.sequence.graphics.colorschemes import get_color_scheme
from biotite.visualize import plot_scaled_text


def plot_sequence_logo(axes, profile, scheme=None, count_gaps=False, **kwargs):
    """
    Create a sequence logo. :footcite:`Schneider1990`

    A sequence logo is visualizes the positional composition and
    conservation of a profile encoded in the size of the letters.
    Each position displays all symbols that are occurring at this
    position stacked on each other, with their relative heights depicting
    their relative frequency.
    The height of such a stack depicts its conservation.
    It is the maximum possible Shannon entropy of the alphabet
    subtracted by the positional entropy.

    Parameters
    ----------
    axes : Axes
        The axes to draw the logo one.
    profile : SequenceProfile
        The logo is created based on this profile.
    scheme : str or list of (tuple or str)
        Either a valid color scheme name
        (e.g. ``"flower"``, ``"clustalx"``, ``blossom``, etc.)
        or a list of *Matplotlib* compatible colors.
        The list length must be at least as long as the
        length of the alphabet used by the `profile`.
    count_gaps : bool
        If true, then count gaps in the profile so that positions with
        gaps get a shorter stack of letters than they would otherwise

    **kwargs
        Additional parameters for the :class:`matplotlib.font_manager.FontProperties`
        of the text or the created :class:`matplotlib.patches.PathPatch`.

    References
    ----------

    .. footbibliography::
    """
    alphabet = profile.alphabet
    if not isinstance(alphabet, LetterAlphabet):
        raise TypeError("The sequences' alphabet must be a letter alphabet")

    if scheme is None:
        colors = get_color_scheme("flower", alphabet)
    elif isinstance(scheme, str):
        colors = get_color_scheme(scheme, alphabet)
    else:
        colors = scheme

    # 'color' and 'size' property is not passed on to text
    kwargs.pop("color", None)
    kwargs.pop("size", None)

    frequencies, entropies, max_entropy = _get_entropy(profile, count_gaps=count_gaps)
    stack_heights = max_entropy - entropies
    symbols_heights = stack_heights[:, np.newaxis] * frequencies
    index_order = np.argsort(symbols_heights, axis=1)
    for i in range(symbols_heights.shape[0]):
        # Iterate over the alignment columns
        index_order = np.argsort(symbols_heights)
        start_height = 0
        for j in index_order[i]:
            # Stack the symbols at position on top of the preceding one
            height = symbols_heights[i, j]

            # force all gaps to have zero height
            if count_gaps and alphabet.decode(j) == "*":
                height = 0

            if height > 0:
                symbol = alphabet.decode(j)
                plot_scaled_text(
                    axes,
                    symbol,
                    i + 0.5,
                    start_height,
                    width=1,
                    height=height,
                    color=colors[j],
                    **kwargs,
                )
                start_height += height

    axes.set_xlim(0.5, len(profile.symbols) + 0.5)
    axes.set_ylim(0, max_entropy)


def _get_entropy(profile, count_gaps=False):
    freq = _get_freq(profile, count_gaps=count_gaps)
    # 0 * log2(0) = 0 -> Convert NaN to 0
    no_zeros = freq != 0
    pre_entropies = np.zeros(freq.shape)
    pre_entropies[no_zeros] = freq[no_zeros] * np.log2(freq[no_zeros])
    entropies = -np.sum(pre_entropies, axis=1)
    max_entropy = np.log2(len(profile.alphabet))
    return freq, entropies, max_entropy


def _get_freq(profile, count_gaps=False):
    # make a copy so that we can change it temporarily without
    # affecting profile.symbols
    freq = np.copy(profile.symbols)

    if count_gaps:
        gaps = profile.gaps
        alphabet = profile.alphabet
        try:
            index_star = list(alphabet).index("*")
        except ValueError:
            # if there is no '*' letter, then don't track gaps
            pass
        finally:
            if index_star >= 0:
                # for `i` row in freq, get the number of gaps from gaps[i]
                # and add it to the freq[i, index_star]
                for i in range(freq.shape[0]):
                    freq[i, index_star] += gaps[i]

    freq = freq / np.sum(freq, axis=1)[:, np.newaxis]
    return freq

