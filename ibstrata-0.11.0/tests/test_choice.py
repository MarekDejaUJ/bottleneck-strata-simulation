"""Checks of the choices inside the fitting sample (predictive fit, gains of maps per
person, choice of the family), of the scores of maps that differ between the folds and of
the bounds per label."""

import numpy as np
import pytest

from ibstrata.choice import (
    TunedRelevance,
    choose_family,
    inner_split,
    log_probability,
    map_gains,
    person_gains,
    tune_model,
)
from ibstrata.latent import LatentClassRelevance
from ibstrata.patterns import term_values
from ibstrata.selection import (
    crossfit_fitted,
    fitted_terms,
    fold_scores,
    label_bounds,
    map_bounds,
    score_bounds,
    stratum_scores,
    term_fits,
    term_scores,
)
from ibstrata.simulate import make_regime_dgp, purity_compositions
from ibstrata.strata import DistributionEncoder, strata_gains
from ibstrata.stratify import LogisticRelevance, _fold_labels, crossfit, imbens_manski


def _regimes(seed=3, purity=0.85):
    return make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                           type_probs=purity_compositions(3, purity), seed=seed)


class _Exact:
    """Relevance model that returns the exact distributions of a population."""

    def __init__(self, dgp):
        self.dgp = dgp

    def fit(self, data):
        return self

    def predict(self, data):
        return self.dgp.exact_relevance(data.features)


def test_log_probability_is_the_mean_log_conditional_probability():
    dgp = _regimes()
    data, _ = dgp.sample(600, np.random.default_rng(0))
    model = LogisticRelevance(10.0).fit(data)
    q = model.predict(data)
    direct = np.log(q[np.arange(data.n), data.cell()] / data.pi[data.arm])
    assert log_probability(model, data) == pytest.approx(direct.mean())
    rows = np.arange(0, data.n, 3)
    assert log_probability(model, data, rows) == pytest.approx(direct[rows].mean())
    classes = LatentClassRelevance(k=3, penalty=10.0).fit(data)
    assert classes.log_probability(data) == pytest.approx(log_probability(classes, data))


def test_tune_model_scores_every_candidate_and_prefers_shrinkage_without_signal():
    dgp = _regimes(seed=5, purity=0.0)
    data, _ = dgp.sample(600, np.random.default_rng(1))
    candidates = {p: (lambda p=p: LogisticRelevance(p)) for p in (0.01, 1.0, 100.0)}
    best, scores = tune_model(data, candidates, seed=2)
    assert set(scores) == {0.01, 1.0, 100.0}
    assert best == max(scores, key=scores.get) == 100.0
    with pytest.raises(ValueError):
        tune_model(data, {})


def test_tuned_relevance_fits_the_chosen_candidate_on_all_persons():
    dgp = _regimes(seed=6)
    data, _ = dgp.sample(700, np.random.default_rng(2))
    candidates = {p: (lambda p=p: LogisticRelevance(p)) for p in (1.0, 30.0)}
    tuned = TunedRelevance(candidates, seed=4).fit(data)
    assert tuned.key_ in candidates and set(tuned.scores_) == set(candidates)
    assert np.allclose(tuned.predict(data), LogisticRelevance(tuned.key_).fit(data).predict(data))
    fitted, fold_of = crossfit_fitted(data, lambda: TunedRelevance(candidates, seed=4), seed=1)
    assert fitted.shape == (data.n, 8) and np.allclose(fitted.sum(axis=1), 1.0)
    classes = {k: (lambda k=k: LatentClassRelevance(k=k, penalty=10.0)) for k in (2, 3)}
    tuned = TunedRelevance(classes, seed=4).fit(data)
    assert tuned.memberships(data).shape == (data.n, tuned.key_)


def test_person_gains_recover_the_gain_of_exact_distributions_and_zero_for_one_class():
    dgp = _regimes(seed=7)
    data, _ = dgp.sample(6000, np.random.default_rng(3))
    gains = person_gains(data, {"exact": lambda: _Exact(dgp),
                                "one class": lambda: LatentClassRelevance(k=1)}, seed=5)
    ev, _ = dgp.sample(40000, np.random.default_rng(4))
    q = dgp.exact_relevance(ev.features)
    lo, hi = term_values(q, ev.pi)
    lo0, hi0 = term_values(q.mean(axis=0, keepdims=True), ev.pi)
    population = float(hi0.min() - lo0.max()) - float(hi.min(axis=1).mean() - lo.max(axis=1).mean())
    value, se = gains["exact"]
    assert population > 0.05
    assert abs(value - population) < 4 * se + 0.01
    assert abs(gains["one class"][0]) < 1e-12


def test_choose_family_takes_the_largest_gain_and_none_without_a_positive_gain():
    gains = {"clusters": {2: (0.02, 0.01), 3: (0.05, 0.01), 4: (0.045, 0.01)},
             "classes": {2: (0.07, 0.02), 3: (0.06, 0.02)},
             "weak": {2: (-0.01, 0.01), 3: (-0.02, 0.01)}}
    family, number = choose_family(gains)
    assert family == "classes" and number == {"clusters": 3, "classes": 2, "weak": 1}
    family, number = choose_family({"weak": gains["weak"]})
    assert family is None and number == {"weak": 1}
    two = {"clusters": gains["clusters"], "classes": gains["classes"]}
    family, _ = choose_family(two, threshold=4.0)
    assert family == "clusters"


def test_fold_scores_agree_with_the_scores_of_strata_and_of_terms_per_person():
    dgp = _regimes(seed=8)
    data, _ = dgp.sample(900, np.random.default_rng(5))
    encoder = DistributionEncoder(k=3, rule="kmeans", seed=1)
    cf, fold_of = crossfit(data, encoder, folds=2, seed=2)
    g = cf.memberships(data, fold_of)
    train_g = cf.training_memberships(data, fold_of)
    strata = stratum_scores(data, g, fold_of, train_g, 20.0, fits=True)
    one = stratum_scores(data, np.ones((data.n, 1)), fold_of, None, 20.0, fits=True)
    models = [LogisticRelevance(10.0).fit(data.subset(np.flatnonzero(fold_of != f)))
              for f in (0, 1)]
    fitted = np.zeros((data.n, 8))
    for f in (0, 1):
        rows = np.flatnonzero(fold_of == f)
        fitted[rows] = models[f].predict(data.subset(rows))
    i_lo, i_hi = fitted_terms(fitted, data.pi)
    person = (*term_scores(data, i_lo, i_hi), *term_fits(fitted, i_lo, i_hi, data.pi))
    cases = {"none": ([None, None], one, one),
             "strata": ([("strata", e) for e in cf.encoders], strata, strata),
             "person": ([("person", m) for m in models], person, person),
             "mixed": ([("strata", cf.encoders[0]), ("person", models[1])], strata, person)}
    for maps, first, second in cases.values():
        out = fold_scores(data, fold_of, maps)
        for j in range(4):
            assert np.allclose(out[j][fold_of == 0], first[j][fold_of == 0])
            assert np.allclose(out[j][fold_of == 1], second[j][fold_of == 1])
    bounds = score_bounds(data, *fold_scores(data, fold_of, cases["mixed"][0])[:2], fold_of)
    assert bounds.lower <= bounds.upper
    with pytest.raises(ValueError):
        fold_scores(data, fold_of, [None])
    with pytest.raises(ValueError):
        fold_scores(data, fold_of, [("other", None), None])


def test_label_bounds_have_the_joint_level_and_drop_labels_without_persons_in_an_arm():
    dgp = _regimes(seed=9)
    data, _ = dgp.sample(1200, np.random.default_rng(6))
    encoder = DistributionEncoder(k=3, rule="kmeans", seed=1)
    cf, fold_of = crossfit(data, encoder, folds=2, seed=3)
    g = cf.memberships(data, fold_of)
    h_lo, h_hi = stratum_scores(data, g, fold_of, cf.training_memberships(data, fold_of), 20.0)
    labels = g.argmax(axis=1)
    out = label_bounds(data, labels, fold_of, h_lo, h_hi)
    assert len(out) == np.unique(labels).size
    assert sum(b.share for b in out) == pytest.approx(1.0)
    for b in out:
        lo, hi = imbens_manski(b.lower, b.upper, b.se_lower, b.se_upper, 1 - 0.05 / len(out))
        assert (b.ci_lower, b.ci_upper) == pytest.approx((lo, hi))
        assert b.ci_lower <= b.lower + 1e-12 and b.upper <= b.ci_upper + 1e-12
    single = label_bounds(data, labels, fold_of, h_lo, h_hi, joint=False)
    for s, b in zip(single, out):
        assert s.ci_upper - s.ci_lower <= b.ci_upper - b.ci_lower + 1e-12
    rare = labels.copy()
    rare[:3] = 99
    assert 99 not in {b.label for b in label_bounds(data, rare, fold_of, h_lo, h_hi)}
    assert label_bounds(data, np.arange(data.n), fold_of, h_lo, h_hi) == []


def test_inner_split_halves_every_design_arm():
    dgp = _regimes(seed=10)
    data, _ = dgp.sample(601, np.random.default_rng(7))
    inner = inner_split(data, seed=3)
    assert set(np.unique(inner)) == {0, 1}
    for s in range(3):
        sizes = np.bincount(inner[data.arm == s], minlength=2)
        assert abs(int(sizes[0]) - int(sizes[1])) <= 1
    assert np.array_equal(inner, _fold_labels(data, 2, np.random.default_rng(3)))
    assert np.array_equal(inner, inner_split(data, seed=3))
    assert not np.array_equal(inner, inner_split(data, seed=4))


def test_map_gains_repeat_the_gains_of_strata_and_of_terms_per_person():
    dgp = _regimes(seed=11)
    data, _ = dgp.sample(1200, np.random.default_rng(8))
    seed = 6
    inner = inner_split(data, seed)
    fit_part = data.subset(np.flatnonzero(inner == 0))

    def encoder(k):
        return DistributionEncoder(k=k, rule="kmeans", seed=1)

    def classes():
        return LatentClassRelevance(k=3, penalty=10.0)

    reference = strata_gains(data, encoder, (2, 3), seed=seed)
    person = person_gains(data, {"classes": classes}, seed=seed)
    maps = {("strata", k): ("strata", encoder(k).fit(fit_part)) for k in (2, 3)}
    maps["classes"] = ("person", classes().fit(fit_part))
    maps["one pair"] = None
    gains = map_gains(data, inner, maps)
    for k in (2, 3):
        assert gains[("strata", k)] == pytest.approx(reference[k])
    assert gains["classes"] == pytest.approx(person["classes"])
    assert gains["one pair"] == pytest.approx((0.0, 0.0))
    assert gains[("strata", 3)][0] > 0.0


def test_map_bounds_give_the_population_value_of_a_map():
    dgp = _regimes(seed=12)
    train, _ = dgp.sample(900, np.random.default_rng(9))
    new, _ = dgp.sample(30000, np.random.default_rng(10))
    q = dgp.exact_relevance(new.features)
    lo, hi = term_values(q, new.pi)
    full = float(lo.max(axis=1).mean()), float(hi.min(axis=1).mean())
    exact = map_bounds(train, ("person", _Exact(dgp)), new, q)
    assert exact == pytest.approx(full)
    one = map_bounds(train, None, new, q)
    encoder = DistributionEncoder(k=3, rule="kmeans", seed=2).fit(train)
    strata = map_bounds(train, ("strata", encoder), new, q)
    model = LatentClassRelevance(k=3, penalty=10.0).fit(train)
    person = map_bounds(train, ("person", model), new, q)
    for lower, upper in (one, strata, person):
        assert lower <= full[0] + 1e-12 and full[1] <= upper + 1e-12
    assert strata[1] - strata[0] < one[1] - one[0]
    assert person[1] - person[0] < one[1] - one[0]
    # the estimates of the scores of new persons converge to the value of the map
    both = type(train)(np.concatenate([train.arm, new.arm]), np.concatenate([train.x, new.x]),
                       np.concatenate([train.y, new.y]),
                       np.concatenate([train.features, new.features]), m=train.m,
                       n_y=train.n_y, pi=train.pi)
    fold_of = np.concatenate([np.ones(train.n, dtype=int), np.zeros(new.n, dtype=int)])
    for fold_map, value in ((("strata", encoder), strata), (("person", model), person)):
        h_lo, h_hi, _, _ = fold_scores(both, fold_of, [fold_map, None])
        rows = np.flatnonzero(fold_of == 0)
        est = [sum(float(h[rows][both.arm[rows] == s].mean()) for s in range(3))
               for h in (h_lo, h_hi)]
        assert est[0] == pytest.approx(value[0], abs=0.03)
        assert est[1] == pytest.approx(value[1], abs=0.03)
    with pytest.raises(ValueError):
        map_bounds(train, None, new, q[:10])
    with pytest.raises(ValueError):
        map_bounds(train, ("other", None), new, q)
