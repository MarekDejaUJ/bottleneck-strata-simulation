"""Several starts and the rule of the copies of the annealing of the reach-practice
bottleneck: one start equals the single run, the kept solution has the smallest objective."""

import numpy as np
import pytest

from ibstrata.mib import ReachPracticeBottleneck, knn_smoother
from ibstrata.simulate import TapRegimeDGP, TapTaskModel, dominant_type_probs
from ibstrata.stratify import ReachPracticeEncoder, relevance_weights

ITEMS = ["a", "b", "c", "d"]
BLOCKS = [["a", "b", "c"], ["a", "b", "d"], ["a", "c", "d"], ["b", "c", "d"]]
BETAS = tuple(np.geomspace(0.5, 300, 12))


def sample():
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
    data, _, _ = dgp.sample(300, np.random.default_rng(5))
    return data, dgp.feature_groups()


def encoder(groups, starts):
    return ReachPracticeEncoder(groups["access"], groups["practice"], k_a=3, k_m=2,
                                betas=BETAS, seed=3, starts=starts)


def test_one_start_equals_the_single_run():
    data, groups = sample()
    fitted = encoder(groups, 1).fit(data)
    fa = data.features[:, groups["access"]]
    fm = data.features[:, groups["practice"]]
    k = fitted._k_nn
    model = ReachPracticeBottleneck(
        data.relevance(),
        knn_smoother(fa, k, weights=relevance_weights(data, groups["access"])),
        knn_smoother(fm, k, weights=relevance_weights(data, groups["practice"])))
    sol = model.anneal(np.asarray(BETAS), 3, 2, seed=3)[-1]
    assert fitted._sol.lagrangian == pytest.approx(sol.lagrangian, abs=1e-12)
    np.testing.assert_allclose(fitted._sol.enc_a, sol.enc_a, atol=1e-12)


def test_the_kept_solution_has_the_smallest_objective():
    data, groups = sample()
    runs = []
    for j in range(3):
        one = encoder(groups, 1)
        one.seed = 3 if j == 0 else np.random.SeedSequence([3, j])
        runs.append(one.fit(data)._sol.lagrangian)
    best = encoder(groups, 3).fit(data)._sol.lagrangian
    assert best == pytest.approx(min(runs), abs=1e-12)


def test_starts_below_one_are_refused():
    data, groups = sample()
    with pytest.raises(ValueError):
        encoder(groups, 0).fit(data)


def test_first_split_is_the_default_and_an_unknown_rule_is_refused():
    data, groups = sample()
    assert encoder(groups, 1).split == "first"
    bad = encoder(groups, 1)
    bad.split = "other"
    with pytest.raises(ValueError):
        bad.fit(data)


def test_every_choice_of_copies_keeps_the_mass_of_the_copied_regime():
    from ibstrata.mib import _duplicate_choices
    rng = np.random.default_rng(0)
    enc = rng.dirichlet(np.ones(2), size=20)
    choices = _duplicate_choices(enc, 3, 0.05, rng)
    assert len(choices) == 2
    for j, dup in enumerate(choices):
        assert dup.shape == (20, 3)
        np.testing.assert_allclose(dup.sum(axis=1), 1.0)
        np.testing.assert_allclose(dup[:, j] + dup[:, 2], enc[:, j])
        np.testing.assert_allclose(dup[:, 1 - j], enc[:, 1 - j])


def test_best_split_reaches_an_objective_at_least_as_small_as_first_split():
    data, groups = sample()
    for seed in (1, 2, 3):
        first = ReachPracticeEncoder(groups["access"], groups["practice"], k_a=3, k_m=2,
                                     betas=BETAS, seed=seed).fit(data)._sol.lagrangian
        best = ReachPracticeEncoder(groups["access"], groups["practice"], k_a=3, k_m=2,
                                    betas=BETAS, seed=seed, split="best").fit(data)._sol.lagrangian
        assert best <= first + 1e-9
