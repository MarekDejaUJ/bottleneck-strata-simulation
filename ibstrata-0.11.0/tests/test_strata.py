"""Checks of the relevance model for classifiers, of the clustering rules on fitted
distributions and of the rule for the number of strata."""

import numpy as np
import pytest

from ibstrata.relevance import fit_softmax
from ibstrata.simulate import (
    make_index_dgp,
    make_regime_dgp,
    purity_compositions,
    rare_compositions,
)
from ibstrata.strata import (
    RULES,
    AutoStrataEncoder,
    ClassifierRelevance,
    DistributionEncoder,
    choose_strata,
    strata_gains,
)
from ibstrata.stratify import (
    BottleneckEncoder,
    FittedKMeansEncoder,
    LogisticRelevance,
    TermPairEncoder,
    crossfit,
)


class _Softmax:
    """Classifier with the interface of scikit-learn around the package's regression."""

    def fit(self, features, labels):
        self.classes_ = np.arange(int(labels.max()) + 1)
        self._model = fit_softmax(features, labels, self.classes_.size, penalty=1.0)
        return self

    def predict_proba(self, features):
        return self._model.predict(features)


def _data(seed=21, n=1500, purity=0.85):
    dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                          type_probs=purity_compositions(3, purity), seed=seed)
    return dgp, dgp.sample(n, np.random.default_rng(seed))[0]


def test_classifier_relevance_reproduces_the_logistic_relevance_model():
    _, data = _data()
    a = LogisticRelevance(1.0).fit(data).predict(data)
    b = ClassifierRelevance(_Softmax).fit(data).predict(data)
    np.testing.assert_allclose(a, b, atol=1e-5)
    np.testing.assert_allclose(b.sum(axis=1), 1.0)


def test_classifier_relevance_handles_an_arm_with_one_observed_cell():
    _, data = _data(n=300)
    data.y[data.arm == 0] = 1
    q = ClassifierRelevance(_Softmax).fit(data).predict(data)
    assert (q > 0).all()
    assert q[:, 1].mean() == pytest.approx(data.pi[0], abs=1e-4)


def test_rules_agree_with_the_encoders_of_the_logistic_model():
    _, data = _data()
    g = DistributionEncoder(k=3, rule="bottleneck", seed=2).fit(data).memberships(data)
    ref = BottleneckEncoder(k=3, seed=2, relevance="logistic").fit(data).memberships(data)
    np.testing.assert_allclose(g, ref)
    g = DistributionEncoder(k=3, rule="kmeans", seed=2).fit(data).memberships(data)
    ref = FittedKMeansEncoder(k=3, seed=2).fit(data).memberships(data)
    np.testing.assert_allclose(g, ref)
    g = DistributionEncoder(k=3, rule="term-pairs").fit(data).memberships(data)
    ref = TermPairEncoder(k=3).fit(data).memberships(data)
    np.testing.assert_allclose(g, ref)


def test_every_rule_returns_memberships(rng):
    _, data = _data(n=900)
    model = LogisticRelevance(1.0).fit(data)
    for rule in RULES:
        enc = DistributionEncoder(k=3, rule=rule, seed=1).fit(data, model=model)
        g = enc.memberships(data)
        assert g.shape[0] == data.n and 1 <= g.shape[1] <= 3
        np.testing.assert_allclose(g.sum(axis=1), 1.0)
    one = DistributionEncoder(k=1).fit(data).memberships(data)
    assert one.shape == (data.n, 1)
    hard = DistributionEncoder(k=3, rule="term-pairs").fit(data, model=model).memberships(data)
    soft = DistributionEncoder(k=3, rule="term-pairs-soft", sharpness=200.0
                               ).fit(data, model=model).memberships(data)
    assert (hard.argmax(axis=1) == soft.argmax(axis=1)).mean() > 0.99
    with pytest.raises(ValueError):
        DistributionEncoder(rule="other").fit(data)


def test_choice_of_the_number_of_strata_from_gains():
    assert choose_strata({2: (0.052, 0.01), 3: (0.06, 0.01), 4: (0.061, 0.01)}) == 2
    assert choose_strata({2: (0.050, 0.01), 3: (0.06, 0.01), 4: (0.061, 0.01)}) == 3
    assert choose_strata({2: (0.02, 0.01), 3: (0.06, 0.01)}) == 3
    assert choose_strata({2: (-0.01, 0.01), 3: (-0.02, 0.01)}) == 1
    assert choose_strata({2: (0.01, 0.01), 3: (0.012, 0.01)}, threshold=1.645) == 1
    assert choose_strata({2: (0.01, 0.01), 3: (0.012, 0.01)}, threshold=1.0) == 2


def test_gains_and_the_automatic_encoder():
    _, data = _data(n=3000)

    def make(k):
        return DistributionEncoder(k=k, rule="kmeans", seed=3)

    gains = strata_gains(data, make, (2, 3), seed=3)
    assert set(gains) == {2, 3}
    assert all(se > 0 for _, se in gains.values())
    assert gains[3][0] > 0
    auto = AutoStrataEncoder(make, (2, 3), seed=3).fit(data)
    assert auto.k_ in (1, 2, 3)
    g = auto.memberships(data)
    np.testing.assert_allclose(g.sum(axis=1), 1.0)
    cf, fold_of = crossfit(data, AutoStrataEncoder(make, (2, 3), seed=3), folds=2, seed=3)
    assert cf.memberships(data, fold_of).shape[0] == data.n


def test_index_population_is_consistent(rng):
    for kind in ("graded", "interaction"):
        dgp = make_index_dgp(kind, seed=4)
        data, typ = dgp.sample(200_000, rng)
        q = dgp.exact_relevance(data.features)
        np.testing.assert_allclose(q.sum(axis=1), 1.0)
        np.testing.assert_allclose(q[:, :2].sum(axis=1), dgp.pi[0])
        cells = np.bincount(data.cell(), minlength=8) / data.n
        np.testing.assert_allclose(cells, q.mean(axis=0), atol=0.004)
        truth = dgp.truth(400_000, seed=1)
        assert truth["PNS"] == pytest.approx((typ == 1).mean(), abs=0.004)
        p = q / np.repeat(dgp.pi, [2, 2, 4])[None, :]
        from ibstrata.stratify import pns_terms
        a_lo, a_hi = pns_terms()
        assert (p @ a_lo.T).max(axis=1).mean() <= truth["PNS"] + 0.004
        assert (p @ a_hi.T).min(axis=1).mean() >= truth["PNS"] - 0.004


def test_rare_compositions_keep_the_required_gain(rng):
    tp, cb = rare_compositions(rng, k=3, min_gain=0.3)
    assert tp.shape == (3, 4) and cb.shape == (3,)
    np.testing.assert_allclose(tp.sum(axis=1), 1.0)
    dgp = make_regime_dgp(k=3, type_probs=tp, choice_base=cb, seed=0)
    w0, wo = dgp.marginal_bounds().pns, dgp.oracle_bounds().pns
    assert 1 - (wo.upper - wo.lower) / (w0.upper - w0.lower) >= 0.3
