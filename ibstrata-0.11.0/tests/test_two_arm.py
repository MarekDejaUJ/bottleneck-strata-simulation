"""Designs without the free-choice arm and selection on the level of the outcome."""

import dataclasses

import numpy as np
import pytest

from ibstrata.bounds.arms import arm_index
from ibstrata.latent import LatentClassRelevance
from ibstrata.selection import (
    fitted_terms,
    fold_scores,
    map_bounds,
    score_bounds,
    simultaneous_interval,
)
from ibstrata.simulate import make_regime_dgp, purity_compositions
from ibstrata.stratify import Design, LogisticRelevance, _fold_labels
from ibstrata.twostage import tuned_classes

TWO = np.array([0.5, 0.5, 0.0])


def _two_arm(n=900, seed=0):
    dgp = make_regime_dgp(k=3, d_signal=8, d_noise=2, separation=0.6,
                          type_probs=purity_compositions(3, 0.85), seed=11)
    data, _ = dataclasses.replace(dgp, pi=TWO).sample(n, np.random.default_rng(seed))
    return dgp, data


def test_level_selection_shifts_always_and_never():
    base = make_regime_dgp(k=2, d_signal=4, d_noise=0, confounding=0.5, seed=2)
    same = make_regime_dgp(k=2, d_signal=4, d_noise=0, confounding=0.5, seed=2,
                           level_selection=0.0)
    assert np.array_equal(base.choice_prob(), same.choice_prob())
    moved = make_regime_dgp(k=2, d_signal=4, d_noise=0, confounding=0.5, seed=2,
                            level_selection=1.5)
    logit = np.log(moved.choice_prob() / (1 - moved.choice_prob()))
    logit0 = np.log(base.choice_prob() / (1 - base.choice_prob()))
    assert np.allclose(logit - logit0, np.array([-1.5, 0.0, 0.0, 1.5])[None, :])
    assert moved.truth()["PNS"] == pytest.approx(base.truth()["PNS"])


def test_two_arm_sample_holds_no_choice_arm():
    _, data = _two_arm()
    assert (data.arm < 2).all() and np.array_equal(data.pi, TWO)


def test_whole_sample_interval_of_two_arms_is_frechet():
    _, data = _two_arm(n=800, seed=3)
    iv = simultaneous_interval(data, 0.95, seed=1, arms="forced")
    p1 = data.y[data.arm == 1].mean()
    p0 = data.y[data.arm == 0].mean()
    assert iv.lower == pytest.approx(max(0.0, p1 - p0))
    assert iv.upper == pytest.approx(min(p1, 1.0 - p0))
    assert iv.ci_lower <= iv.lower and iv.ci_upper >= iv.upper


def test_forced_interval_ignores_the_free_choice_persons():
    dgp = make_regime_dgp(k=3, d_signal=6, d_noise=2, seed=4)
    data, _ = dgp.sample(1200, np.random.default_rng(5))
    forced = np.flatnonzero(data.arm < 2)
    sub = Design(data.arm[forced], data.x[forced], data.y[forced], data.features[forced],
                 pi=np.array([1 / 3, 1 / 3, 0.0]))
    a = simultaneous_interval(data, 0.95, seed=7, arms="forced")
    b = simultaneous_interval(sub, 0.95, seed=7, arms="forced")
    assert (a.lower, a.upper) == pytest.approx((b.lower, b.upper))
    assert (a.ci_lower, a.ci_upper) == pytest.approx((b.ci_lower, b.ci_upper))


def test_tian_pearl_terms_are_refused_without_the_free_choice_arm():
    _, data = _two_arm(n=300, seed=6)
    with pytest.raises(ValueError):
        simultaneous_interval(data, 0.95, seed=1)
    with pytest.raises(ValueError):
        fitted_terms(np.full((2, 8), 1 / 8), TWO)
    with pytest.raises(ValueError):
        fold_scores(data, np.zeros(data.n, dtype=int), [None])


def test_persons_in_an_arm_of_probability_zero_are_refused():
    dgp = make_regime_dgp(k=2, d_signal=4, d_noise=0, seed=8)
    data, _ = dgp.sample(300, np.random.default_rng(9))
    wrong = Design(data.arm, data.x, data.y, data.features, pi=TWO)
    with pytest.raises(ValueError):
        simultaneous_interval(wrong, 0.95, seed=1, arms="forced")


@pytest.mark.parametrize("model", [LogisticRelevance(1.0), LatentClassRelevance(k=2, penalty=10.0)])
def test_relevance_models_fit_two_arm_designs(model):
    _, data = _two_arm(n=600, seed=10)
    fitted = model.fit(data).predict(data)
    arm = arm_index(2, 2)
    assert fitted[:, arm == 2].max() < 1e-9
    forced = fitted[:, arm < 2] / 0.5
    assert np.allclose(forced[:, :2].sum(axis=1), 1.0, atol=1e-6)
    assert np.allclose(forced[:, 2:].sum(axis=1), 1.0, atol=1e-6)


def test_relevance_models_refuse_an_empty_arm_of_positive_probability():
    _, data = _two_arm(n=300, seed=12)
    wrong = Design(data.arm, data.x, data.y, data.features, pi=np.full(3, 1 / 3))
    with pytest.raises(ValueError):
        LogisticRelevance(1.0).fit(wrong)
    with pytest.raises(ValueError):
        LatentClassRelevance(k=2).fit(wrong)


def test_selected_forced_terms_on_a_two_arm_design():
    dgp, data = _two_arm(n=900, seed=13)
    fold_of = _fold_labels(data, 2, np.random.default_rng(1))
    maps = []
    for f in (0, 1):
        part = data.subset(np.flatnonzero(fold_of != f))
        maps.append(("person", tuned_classes(part, np.random.SeedSequence([f]), 1,
                                             k_values=(2, 3)).model))
    h_lo, h_hi, m_lo, m_hi = fold_scores(data, fold_of, maps, arms="forced")
    assert np.isfinite(h_lo).all() and np.isfinite(m_hi).all()
    assert np.allclose(m_lo[:, 2], 0.0) and np.allclose(m_hi[:, 2], 0.0)
    est = score_bounds(data, h_lo, h_hi, fold_of, 0.95, None, m_lo, m_hi)
    assert np.isfinite([est.lower, est.upper, est.ci_lower, est.ci_upper]).all()
    assert est.ci_lower <= est.lower and est.ci_upper >= est.upper
    ev, _ = dgp.sample(2000, np.random.default_rng(14))
    q2 = dgp.exact_relevance(ev.features) / np.repeat(dgp.pi, [2, 2, 4]) * np.repeat(TWO, [2, 2, 4])
    train = data.subset(np.flatnonzero(fold_of != 0))
    lo, hi = map_bounds(train, maps[0], ev, q2, arms="forced")
    assert lo <= dgp.truth()["PNS"] + 1e-9 <= hi + 2e-9
