"""Two-stage selection of binding terms: memberships of a fitted bottleneck as covariates of
the tuned latent class model, the maps of the folds and the labels of the reach regimes."""

import numpy as np

from ibstrata.choice import log_probability
from ibstrata.selection import fold_scores, score_bounds
from ibstrata.simulate import TapRegimeDGP, TapTaskModel, dominant_type_probs
from ibstrata.stratify import ReachPracticeEncoder, crossfit
from ibstrata.twostage import (
    MembershipModel,
    aligned_reach_labels,
    memberships_design,
    tuned_classes,
    two_stage_maps,
)

ITEMS = ["a", "b", "c", "d"]
BLOCKS = [["a", "b", "c"], ["a", "b", "d"], ["a", "c", "d"], ["b", "c", "d"]]
BETAS = tuple(np.geomspace(0.5, 300, 12))


def sample(n=400):
    value = TapTaskModel("value", ITEMS, BLOCKS, np.array([[2.0, 1.0, -1.0, -2.0],
                                                            [-2.0, -1.0, 1.0, 2.0],
                                                            [0.0, 2.0, -2.0, 0.0]]), "access")
    episode = TapTaskModel("episode", ITEMS[:3], [ITEMS[:3]], np.array([[1.0, 0.0, -1.0],
                                                                        [-1.0, 0.0, 1.0]]),
                           "practice", anchor=None)
    types = dominant_type_probs([["never", "helped"], ["helped", "always"],
                                 ["always", "never"]], 0.85)
    dgp = TapRegimeDGP([value, episode], np.array([0.4, 0.3, 0.3]),
                       np.array([[0.7, 0.3], [0.3, 0.7], [0.5, 0.5]]), types, np.zeros((3, 2)))
    data, a, _ = dgp.sample(n, np.random.default_rng(11))
    return data, a, dgp.feature_groups()


def fitted_crossfit(data, groups):
    enc = ReachPracticeEncoder(groups["access"], groups["practice"], k_a=3, k_m=2,
                               betas=BETAS, seed=1, split="best")
    return crossfit(data, enc, folds=2, seed=1)


def test_memberships_design_and_membership_model():
    data, _, groups = sample()
    cf, fold_of = fitted_crossfit(data, groups)
    enc = cf.encoders[0]
    md = memberships_design(enc, data)
    ga, gm = enc.regime_memberships(data)
    np.testing.assert_allclose(md.features, np.hstack([ga, gm]))
    np.testing.assert_array_equal(md.arm, data.arm)
    np.testing.assert_array_equal(md.y, data.y)
    tuned = tuned_classes(md, 0, 0, k_values=(2, 3))
    model = MembershipModel(enc, tuned.model)
    np.testing.assert_allclose(model.predict(data), tuned.model.predict(md))


def test_tuned_classes_keeps_the_number_of_classes_with_the_best_fit():
    data, _, groups = sample()
    cf, _ = fitted_crossfit(data, groups)
    md = memberships_design(cf.encoders[0], data)
    tuned = tuned_classes(md, 3, 0, k_values=(2, 3))
    assert set(tuned.fit) == {2, 3}
    assert tuned.k == max((2, 3), key=lambda k: tuned.fit[k])
    assert tuned.model.k == tuned.k
    assert np.isfinite(log_probability(tuned.model, md))


def test_two_stage_maps_give_scores_of_every_person():
    data, _, groups = sample()
    cf, fold_of = fitted_crossfit(data, groups)
    seeds = np.random.SeedSequence(5).spawn(2)
    maps, tuned = two_stage_maps(data, fold_of, cf.encoders, seeds)
    assert [m[0] for m in maps] == ["person", "person"] and len(tuned) == 2
    h_lo, h_hi, m_lo, m_hi = fold_scores(data, fold_of, maps)
    assert np.all(np.isfinite(h_lo)) and np.all(np.isfinite(h_hi))
    est = score_bounds(data, h_lo, h_hi, fold_of, 0.95, None, m_lo, m_hi)
    assert est.ci_lower <= est.lower + 1e-12 and est.upper <= est.ci_upper + 1e-12


class _Fixed:
    def __init__(self, g):
        self.g = g

    def regime_memberships(self, data):
        return self.g, None


class _Persons:
    n = 6


def test_aligned_reach_labels_match_permuted_regimes():
    fold_of = np.array([0, 0, 0, 1, 1, 1])
    g0 = np.eye(3)[[0, 1, 2, 0, 1, 2]]
    g1 = g0[:, [2, 0, 1]]
    labels = aligned_reach_labels([_Fixed(g0), _Fixed(g1)], _Persons(), fold_of)
    np.testing.assert_array_equal(labels, [0, 1, 2, 0, 1, 2])


def test_an_unmatched_regime_gets_a_label_of_its_own():
    fold_of = np.array([0, 0, 0, 1, 1, 1])
    g2 = np.eye(2)[[0, 1, 1, 0, 1, 1]]
    g3 = np.eye(3)[[0, 1, 2, 0, 1, 2]]
    labels = aligned_reach_labels([_Fixed(g2), _Fixed(g3)], _Persons(), fold_of)
    np.testing.assert_array_equal(labels, [0, 1, 1, 0, 1, 2])
