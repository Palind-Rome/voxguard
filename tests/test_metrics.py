"""Metric conventions, tie behavior and ASVspoof 2019 cost parity."""

import numpy as np
import pytest

from experiments.metrics import ASVErrorRates, auc_roc, det_curve, eer, min_tdcf, summarize


@pytest.mark.parametrize("scores,expected_eer,expected_auc", [
    ([4, 3, 2, 1], 0, 1), ([1, 2, 3, 4], 1, 0), ([1, 1, 1, 1], .5, .5),
])
def test_metric_boundaries(scores, expected_eer, expected_auc):
    assert eer([0, 0, 1, 1], scores)[0] == expected_eer
    assert auc_roc([0, 0, 1, 1], scores) == expected_auc


def test_random_guessing():
    rng = np.random.default_rng(42)
    labels = np.r_[np.zeros(10000), np.ones(10000)]
    assert eer(labels, rng.normal(size=20000))[0] == pytest.approx(.5, abs=.02)


def test_ties_are_order_independent():
    labels, scores = np.array([0, 1, 0, 1, 1]), np.array([0, 0, 1, 1, 2])
    reference = det_curve(labels, scores)
    for order in ([4, 2, 1, 3, 0], [1, 0, 3, 2, 4]):
        for actual, expected in zip(det_curve(labels[order], scores[order]), reference):
            np.testing.assert_equal(actual, expected)


def test_tdcf_2019_formula_against_threshold_enumeration():
    labels, scores = np.array([0, 0, 0, 1, 1, 1]), np.array([3, 1, -2, 2, 0, -1])
    asv = ASVErrorRates(.01, .02, .4)
    c1, c2 = .9405 * .98 - .0095 * 10 * .01, 10 * .05 * .6
    costs = []
    for threshold in np.r_[-np.inf, np.unique(scores)]:
        miss = np.mean(scores[labels == 0] <= threshold)
        fa = np.mean(scores[labels == 1] > threshold)
        costs.append((c1 * miss + c2 * fa) / min(c1, c2))
    assert min_tdcf(labels, scores, asv) == pytest.approx(min(costs))
    assert min_tdcf([0, 0, 1, 1], [4, 3, 2, 1], asv) == 0
    assert min_tdcf([0, 0, 1, 1], [1, 1, 1, 1], asv) == 1
    assert summarize(labels, scores)["min_tdcf"] is None


@pytest.mark.parametrize("labels,scores", [([], []), ([0], [1]), ([0, 2], [1, 2]),
                                               ([0, 1], [1]), ([0, 1], [0, np.nan])])
def test_invalid_trials(labels, scores):
    with pytest.raises(ValueError):
        eer(labels, scores)


def test_invalid_asv():
    with pytest.raises(ValueError):
        ASVErrorRates(-.1, 0, 0)
    with pytest.raises(ValueError):
        min_tdcf([0, 1], [1, 0], ASVErrorRates(0, 0, 1))
