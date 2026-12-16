"""Checks of the latent-class relevance model: the form of its fitted distributions, the
monotone rise of the penalized likelihood, its error against the logistic relevance model
on a regime population, and the validity of bounds whose terms are selected at its fitted
distributions."""

import numpy as np
import pytest

from ibstrata.bounds.arms import arm_index
from ibstrata.latent import LatentClassRelevance
from ibstrata.patterns import term_values
from ibstrata.selection import fitted_terms
from ibstrata.simulate import make_index_dgp, make_regime_dgp, purity_compositions
from ibstrata.stratify import LogisticRelevance


def _regimes(seed=3, purity=0.85):
    return make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                           type_probs=purity_compositions(3, purity), seed=seed)


def _error(model, dgp, data):
    exact = dgp.exact_relevance(data.features)
    return float(np.sqrt(((model.predict(data) - exact) ** 2).sum(axis=1).mean()))


def test_fitted_distributions_are_mixtures_with_the_design_probabilities():
    dgp = _regimes()
    data, _ = dgp.sample(900, np.random.default_rng(0))
    model = LatentClassRelevance(k=3, penalty=10.0).fit(data)
    q = model.predict(data)
    arm_of_cell = arm_index(2, 2)
    assert q.shape == (data.n, 8)
    assert np.allclose(q.sum(axis=1), 1.0)
    for s in range(3):
        assert np.allclose(q[:, arm_of_cell == s].sum(axis=1), data.pi[s], atol=1e-9)
    g = model.class_probabilities(data)
    assert g.shape == (data.n, 3) and np.allclose(g.sum(axis=1), 1.0)
    assert np.allclose(q, g @ (model.cells_ * data.pi[arm_of_cell][None, :]), atol=1e-9)
    members = model.memberships(data)
    assert set(np.unique(members)) <= {0.0, 1.0} and np.allclose(members.sum(axis=1), 1.0)
    assert (members.argmax(axis=1) == g.argmax(axis=1)).all()


def test_one_class_gives_the_pooled_proportions_of_every_arm():
    dgp = _regimes()
    data, _ = dgp.sample(600, np.random.default_rng(1))
    model = LatentClassRelevance(k=1, pseudo=0.0).fit(data)
    q = model.predict(data)
    arm_of_cell = arm_index(2, 2)
    counts = np.bincount(data.cell(), minlength=8).astype(float)
    arms = np.bincount(data.arm, minlength=3).astype(float)
    pooled = data.pi[arm_of_cell] * counts / arms[arm_of_cell]
    assert np.allclose(q, pooled[None, :], atol=1e-9)


def test_every_iteration_raises_the_penalized_likelihood():
    dgp = _regimes(seed=5)
    data, _ = dgp.sample(700, np.random.default_rng(2))
    model = LatentClassRelevance(k=3, penalty=3.0, tol=0.0, max_iter=25).fit(data)
    steps = np.diff(model.history_)
    assert len(model.history_) == 26
    assert (steps > -1e-7 * np.abs(model.history_[0])).all()


def test_start_memberships_are_used_and_checked():
    dgp = _regimes()
    data, _ = dgp.sample(500, np.random.default_rng(3))
    model = LatentClassRelevance(k=3, penalty=10.0, seed=4)
    start = model.default_start(data)
    a = LatentClassRelevance(k=3, penalty=10.0, seed=4).fit(data).predict(data)
    b = LatentClassRelevance(k=3, penalty=10.0, seed=9).fit(data, start=start).predict(data)
    assert np.allclose(a, b)
    with pytest.raises(ValueError):
        LatentClassRelevance(k=2).fit(data, start=np.ones((data.n, 3)))
    with pytest.raises(ValueError):
        LatentClassRelevance(k=0).fit(data)


def test_error_below_the_logistic_model_on_a_regime_population():
    errors = {"classes": [], "logistic": []}
    for seed in range(6):
        dgp = _regimes(seed=20 + seed)
        rng = np.random.default_rng(seed)
        train, _ = dgp.sample(750, rng)
        test, _ = dgp.sample(4000, rng)
        classes = LatentClassRelevance(k=3, penalty=10.0).fit(train)
        errors["classes"].append(_error(classes, dgp, test))
        errors["logistic"].append(_error(LogisticRelevance(10.0).fit(train), dgp, test))
    assert np.mean(errors["classes"]) < 0.85 * np.mean(errors["logistic"])


def test_log_probability_prefers_the_fitted_model_to_one_class():
    dgp = _regimes(seed=8)
    rng = np.random.default_rng(5)
    train, _ = dgp.sample(1200, rng)
    test, _ = dgp.sample(3000, rng)
    three = LatentClassRelevance(k=3, penalty=10.0).fit(train)
    one = LatentClassRelevance(k=1).fit(train)
    assert three.log_probability(test) > one.log_probability(test)


@pytest.mark.parametrize("kind", ["graded", "regimes"])
def test_terms_selected_at_the_fitted_mixture_give_valid_bounds(kind):
    dgp = make_index_dgp("graded", seed=11) if kind == "graded" else _regimes(seed=12)
    rng = np.random.default_rng(6)
    train, _ = dgp.sample(900, rng)
    ev, _ = dgp.sample(20000, rng)
    model = LatentClassRelevance(k=3, penalty=3.0).fit(train)
    lo, hi = term_values(dgp.exact_relevance(ev.features), ev.pi)
    i_lo, i_hi = fitted_terms(model.predict(ev), ev.pi)
    rows = np.arange(ev.n)
    lower, upper = lo[rows, i_lo].mean(), hi[rows, i_hi].mean()
    full_lower, full_upper = lo.max(axis=1).mean(), hi.min(axis=1).mean()
    pooled = dgp.exact_relevance(ev.features).mean(axis=0, keepdims=True)
    none_lower, none_upper = term_values(pooled, ev.pi)
    assert lower <= full_lower + 1e-12 and upper >= full_upper - 1e-12
    assert upper - lower < float(none_upper.min() - none_lower.max())
