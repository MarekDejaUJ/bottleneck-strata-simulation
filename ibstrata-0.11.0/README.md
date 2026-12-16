# ibstrata

Information-bottleneck strata for bounds on probabilities of causation.

`ibstrata` computes bounds on the probability of necessity and sufficiency (PNS), the probability of necessity (PN) and the probability of sufficiency (PS), and on probabilities of causation for multi-valued treatments and outcomes, from experimental and observational data collected in one population. The data come from a design with forced arms, each setting one treatment, and a free-choice arm, in which every person chooses the treatment.

Pre-treatment covariates narrow the bounds. The package compresses high-dimensional covariates into a small number of strata with a (multivariate) information bottleneck whose relevance variable is the arm-augmented outcome, selects the binding terms of the bounds per stratum or per person, and estimates the bounds with terms selected out of fold, with intervals at a stated level.

## Installation

```sh
pip install ibstrata
```

From the folder of a source tree, `pip install .` installs the same package and `pip install -e ".[test]"` adds the test dependencies. The package needs Python 3.10 or later; the runtime dependencies are NumPy, SciPy, pandas and NetworkX.

## Quick start

The script simulates a design with two forced arms and a free-choice arm, and estimates the bounds on PNS in three ways: without covariates, with strata, and with terms selected per person at a latent-class relevance model whose penalty is tuned inside every fold. The last lines combine the interval of the terms per person with the whole-sample interval.

```python
import numpy as np

from ibstrata.bounds import tian_pearl
from ibstrata.choice import TunedRelevance
from ibstrata.latent import LatentClassRelevance
from ibstrata.selection import (
    crossfit_fitted,
    intersect,
    simultaneous_interval,
    stratum_term_bounds,
    unit_term_bounds,
)
from ibstrata.simulate import make_regime_dgp, purity_compositions
from ibstrata.strata import DistributionEncoder
from ibstrata.stratify import crossfit


def rounded(values):
    return tuple(round(float(value), 4) for value in values)


# 1. Design data: 3,000 persons, sixteen binary covariates, three latent regimes.
dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                      type_probs=purity_compositions(3, 0.85), seed=3)
data, _ = dgp.sample(3000, np.random.default_rng(0))
print("PNS of the population:", round(dgp.truth()["PNS"], 4))

# 2. Bounds without covariates, at the margins of the sample.
print("without covariates:", tian_pearl(data.margins()).pns)

# 3. Strata: clusters of fitted distributions, fitted out of fold; one pair of terms per stratum.
cross_fit, fold_of = crossfit(data, DistributionEncoder(k=3, rule="kmeans"), folds=2, seed=0)
strata = stratum_term_bounds(data, cross_fit.memberships(data, fold_of), fold_of,
                             cross_fit.training_memberships(data, fold_of))
print("with strata:", rounded((strata.lower, strata.upper)),
      "interval:", rounded((strata.ci_lower, strata.ci_upper)))

# 4. Terms per person at a latent-class model; the penalty is tuned inside every fold.
candidates = {p: (lambda p=p: LatentClassRelevance(k=3, penalty=p)) for p in (1.0, 10.0, 100.0)}
fitted, fold_of = crossfit_fitted(data, lambda: TunedRelevance(candidates), folds=2, seed=0)
person = unit_term_bounds(data, fitted, fold_of, level=0.975)
print("terms per person:", rounded((person.lower, person.upper)))

# 5. Combined interval at the level 0.95: two intervals at the level 0.975 each.
whole = simultaneous_interval(data, level=0.975)
combined = intersect((person.ci_lower, person.ci_upper), (whole.ci_lower, whole.ci_upper))
print("combined interval:", rounded(combined))
```

Output:

```text
PNS of the population: 0.3233
without covariates: Bounds([0.3188, 0.5592], method='Tian-Pearl')
with strata: (0.3161, 0.4582) interval: (0.268, 0.479)
terms per person: (0.318, 0.4497)
combined interval: (0.2772, 0.4849)
```

Bounds at given margins need no person-level data:

```python
from ibstrata.bounds import Event, Margins, lp_bounds, tian_pearl

# Forced arms: outcome counts under treatment x0 and x1; free-choice arm: choice by outcome.
margins = Margins.from_counts(
    experimental_counts=[[140, 60], [80, 120]],
    observational_counts=[[90, 30], [20, 60]],
)
bounds = tian_pearl(margins, x=1, y=1)
print("PNS:", bounds.pns)
print("PN: ", bounds.pn)
print("PS: ", bounds.ps)
print("PNS by the exact linear program:", lp_bounds(margins, Event(do={1: 1, 0: 0})))
```

Output:

```text
PNS: Bounds([0.3000, 0.5500], method='Tian-Pearl')
PN:  Bounds([0.5000, 0.8333], method='Tian-Pearl')
PS:  Bounds([0.3333, 0.6667], method='Tian-Pearl')
PNS by the exact linear program: Bounds([0.3000, 0.5500], method='exact LP')
```

## Documentation

- [docs/guide.md](docs/guide.md): the user guide, organized by task, with complete examples.
- [docs/reference.md](docs/reference.md): the reference of every public class, function, method, argument, return value and error.
- `CHANGELOG.md`: the changes of every version.

## What the package covers

- Bounds at given margins: the exact linear program for any event (`lp_bounds`), the closed forms for binary and multi-valued treatments and outcomes, and bounds averaged over strata.
- Design data and strata: `Design` holds the persons of a design; encoders turn covariates into strata by the information bottleneck, by k-means, by pairs of terms of the bounds or by a known rule; `crossfit` fits every encoder out of fold.
- Relevance models: fitted distributions of the arm-augmented outcome from nearest neighbors, from logistic regression, from any classifier and from latent classes.
- Estimates: plug-in bounds at the margins of strata, and bounds with terms selected out of fold per stratum or per person, as sums over the design arms of sample means with standard errors in closed form, for PNS; the proportion form covers PN and PS.
- Choices inside the fitting sample: the relevance model by predictive fit, the number of strata or classes and the family of the selection map by the gain in width.
- Intervals: the intersection of the fold intervals, the pooled interval, the whole-sample simultaneous interval, the combined interval, selection among candidates and bounds per stratum with a joint level.
- Diagnostics and populations: binding patterns and the width lost by a stratifier, information measures, simulated populations with known probabilities of causation.
- Survey data: the reader of Card Surveys exports and the statistics of tap-order blocks.

## Modules

| Module | Content |
|---|---|
| `ibstrata` | The version string `__version__`. |
| `ibstrata.bounds` | The names exported by the subpackage: margins, events, exact and closed-form bounds, stratified bounds. |
| `ibstrata.bounds.margins` | `Margins` of combined experimental and observational data, the compatibility check and the projection onto compatible margins. |
| `ibstrata.bounds.events` | `Event`: conditions on potential outcomes, on the chosen treatment and on the observed outcome. |
| `ibstrata.bounds.lp` | Exact bounds on any event by linear programming, with witnesses of the endpoints. |
| `ibstrata.bounds.closed_form` | Tian-Pearl bounds, monotonicity, the bounds of Li and Pearl (2024) and of Shu, Wang and Li (2026). |
| `ibstrata.bounds.arms` | The arm-augmented outcome, the tightness constant and the certificate of the width lost. |
| `ibstrata.bounds.stratified` | Bounds averaged over strata and pooled margins. |
| `ibstrata.bounds.result` | `Bounds`, the result type of every bound. |
| `ibstrata.info` | Entropy, divergence and (conditional) mutual information of discrete distributions. |
| `ibstrata.ib` | The information bottleneck: iteration, deterministic annealing, agglomerative and deterministic variants. |
| `ibstrata.mib` | The multivariate information bottleneck, the reach-practice specification and nearest-neighbor smoothers. |
| `ibstrata.relevance` | Multinomial logistic regression by penalized maximum likelihood. |
| `ibstrata.stratify` | `Design`, relevance weights, the logistic relevance model, encoders, cross-fitting, plug-in estimates, bounds with terms selected out of fold for PNS, PN and PS, intervals. |
| `ibstrata.strata` | A relevance model for any classifier, the clustering rules on fitted distributions, product strata and the number of strata chosen inside the fitting sample. |
| `ibstrata.selection` | Bounds with terms selected per stratum or per person as sums of arm means, the simultaneous interval, the combined interval, selection among candidates and bounds per label. |
| `ibstrata.patterns` | Binding patterns, the width lost by a stratifier, pattern and covariate information. |
| `ibstrata.latent` | The relevance model with latent classes. |
| `ibstrata.choice` | Choices inside the fitting sample: predictive fit, tuned relevance models, gains in width and the choice of the family. |
| `ibstrata.simulate` | Simulated populations with known probabilities of causation. |
| `ibstrata.io` | The reader of Card Surveys exports. |
| `ibstrata.orders` | Person-level statistics of tap-order blocks. |

## Bounds available

| Function | Quantity | Source | Sharp |
|---|---|---|---|
| `lp_bounds` | any event on the choice and the potential outcomes, joint or conditional on observed variables | exact linear program over the joint of the choice and the potential outcomes | yes, given the margins |
| `tian_pearl` | PNS, PN, PS for binary treatment and outcome | Tian and Pearl (2000) | yes |
| `monotonic_point` | PNS, PN, PS under monotonicity | Tian and Pearl (2000) | point values |
| `li_pearl_theorem4`, `li_pearl_theorem5` | probability of preservation and probability of replacement, multi-valued treatment and outcome | Li and Pearl (2024), Theorems 4 and 5, as printed | valid; the lower bounds fall below the attainable value in part of the parameter space |
| `preservation_sharp`, `replacement_sharp` | the same two quantities | lower bounds of Shu, Wang and Li (2026), Theorem 4, with one hypothetical term; upper bounds of Li and Pearl (2024) | lower bounds attained for every number of treatment and outcome values |
| `li_pearl_theorem6`, `li_pearl_theorem7` | probability of substitute and probability of necessity with one hypothetical term | Li and Pearl (2024), Theorems 6 and 7 | equal to the exact linear program on the random margins of the tests |
| `shu_wang_li_pns` | PNS(k) for multi-valued treatment and outcome | Shu, Wang and Li (2026), Theorem 2 | sound; tight in the cases its authors checked |
| `stratified`, `stratified_lp`, `stratified_tian_pearl` | covariate-stratified bounds with soft weights | Mueller, Li and Pearl (2022), Theorem 4, extended to every stratifier | valid for every pre-treatment stratifier |

Every closed form is tested against the exact linear program on random distributions, and the worked examples of Li and Pearl (2024) are reproduced in the test suite.

## Versions

The package follows Semantic Versioning in the notation of PEP 440; `CHANGELOG.md` lists the changes of every version, and each release is tagged in Git as `ibstrata-vX.Y.Z`.

## License

GPL-3.0-or-later. Copyright Marek Deja, Jagiellonian University.
