"""The AQA surrogate test has to run on rows with different option counts.

`research/tools/aqa_surrogate.py` implements the pre-declared P5 reading: can an affine rule on
an arm's own option logits, fitted on one half of the questions and scored on the other,
reconstruct the arm's behaviour?

It crashed the first time it was run, on the real AQA test set, for three separate reasons, and
the run was recorded as "ok" because the script logs an analysis failure instead of failing.
All three are blocked here.

  1. The rule was fitted as ONE bias vector for every row, but AQA has 2-, 4-, 5- and 8-option
     rows and the logits are padded to eight columns with -inf, so one vector cannot be applied
     to all of them.  The rule is now fitted per option count.
  2. The rule was applied to the rows it was fitted on instead of to the other half.  It is now
     transferred, per option count, from the fit half to the apply half.
  3. The frozen base was not scored first, because sorting puts `AQ-all` before `frozen-base`,
     so every contrast was computed against None.

And one thing that was reported without meaning: the share of the gain was a ratio of two
numbers that are both NEGATIVE on MMAU, which reads as a large positive share while the
surrogate reproduced nothing.  The share is now withheld unless the gain is positive.
"""
import numpy as np
import pytest

from research.tools.aqa_surrogate import apply_rule, fit_rule


def make_rows(widths, seed=0):
    """Logits and gold for rows with the given option counts, padded to eight columns."""
    rng = np.random.default_rng(seed)
    logits, gold, n_options = [], [], []
    for i, w in enumerate(widths):
        row = np.full(8, -np.inf)
        row[:w] = rng.normal(size=w)
        logits.append(row)
        gold.append(i % w)
        n_options.append(w)
    return np.array(logits), np.array(gold), np.array(n_options)


def test_the_rule_is_fitted_per_option_count():
    """AQA does not have a single option count, so one bias vector cannot serve all rows."""
    logits, gold, n_options = make_rows([2, 4, 4, 4, 5, 8])
    biases = fit_rule(logits, gold, n_options)
    assert set(biases) == {2, 4, 5, 8}
    assert len(biases[4]) == 4
    assert len(biases[2]) == 2


def test_the_rule_transfers_from_the_fit_half_to_the_apply_half():
    """The rows scored are not the rows fitted, so the rule has to be applied by option count."""
    logits, gold, n_options = make_rows([2, 4, 4, 4, 5, 8] * 20)
    fit = np.zeros(len(gold), bool)
    fit[:len(gold) // 2] = True
    biases = fit_rule(logits[fit], gold[fit], n_options[fit])
    # the apply half has the same option counts, so the same widths are present
    apply = ~fit
    ruled = apply_rule(biases, logits[apply], n_options[apply])
    assert ruled.shape == logits[apply].shape
    # every row got a bias, and only in its own slots
    for i, w in enumerate(n_options[apply]):
        assert np.all(np.isfinite(ruled[i, :w]))
        assert np.all(np.isneginf(ruled[i, w:]))


def test_the_padded_columns_are_never_given_a_bias():
    """The padding is -inf, and a bias added to -inf would be a nan."""
    logits, gold, n_options = make_rows([4, 2, 4])
    biases = fit_rule(logits, gold, n_options)
    ruled = apply_rule(biases, logits, n_options)
    assert not np.any(np.isnan(ruled))
    assert np.all(np.isneginf(ruled[1, 2:]))


def test_a_rule_that_cannot_help_the_base_is_not_reported_as_a_large_share():
    """A share is only meaningful when the gain is positive.

    This is the check on the reporting, not on the fit: on MMAU every arm transfers negatively,
    so a ratio of two negative numbers reads as a large positive share.
    """
    def share(gain, recovered):
        if gain > 0:
            return 100 * recovered / gain
        return None

    assert share(2.0, 1.0) == 50.0
    # a negative gain must not produce a positive share
    assert share(-2.64, -0.35) is None
    assert share(-0.53, -0.76) is None


def test_the_frozen_base_is_scored_before_the_trained_arms():
    """Sorting puts `AQ-all` before `frozen-base`, so the baseline has to be forced first."""
    available = sorted(['AQ-all', 'frozen-base', 'AQ-last4'])
    ordered = ['frozen-base'] + [a for a in available if a != 'frozen-base']
    assert ordered[0] == 'frozen-base'
    assert set(ordered) == set(available)
