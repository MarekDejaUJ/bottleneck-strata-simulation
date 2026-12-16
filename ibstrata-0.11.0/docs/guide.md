# ibstrata guide

The guide arranges the functions of `ibstrata` 0.6.0 by task. Every section names the functions for one task and gives complete examples. The reference in [reference.md](reference.md) lists every argument, return value and error of every function.

## Contents

1. [Before the first example](#1-before-the-first-example)
2. [The data layout](#2-the-data-layout)
3. [Bounds without covariates](#3-bounds-without-covariates)
4. [Stratified bounds](#4-stratified-bounds)
5. [Plug-in estimates with cross-fitted strata](#5-plug-in-estimates-with-cross-fitted-strata)
6. [Relevance models](#6-relevance-models)
7. [Strata from fitted distributions](#7-strata-from-fitted-distributions)
8. [Selection maps and estimates as sums of arm means](#8-selection-maps-and-estimates-as-sums-of-arm-means)
9. [Choices inside the fitting sample](#9-choices-inside-the-fitting-sample)
10. [Intervals](#10-intervals)
11. [PN and PS](#11-pn-and-ps)
12. [Weights for design arms depending on covariates](#12-weights-for-design-arms-depending-on-covariates)
13. [Binding patterns and information measures](#13-binding-patterns-and-information-measures)
14. [The bottleneck algorithms](#14-the-bottleneck-algorithms)
15. [Simulated populations](#15-simulated-populations)
16. [Survey exports and card orders](#16-survey-exports-and-card-orders)
17. [Designs without the free-choice arm](#17-designs-without-the-free-choice-arm)

## 1. Before the first example

The package needs Python 3.10 or later with NumPy, SciPy, pandas and NetworkX.

```sh
pip install ibstrata
```

The attribute `ibstrata.__version__` holds the version of the installed package. Every example of the guide is a complete script: the example imports the names in use, builds the data and prints the results. Random draws use fixed seeds. The block headed Output under an example holds the output of the script under Python 3.12 with NumPy 2.5, SciPy 1.18 and pandas 3.1; Example 12 ran with scikit-learn 1.9. Most examples of sections 5 to 13 use one simulated population of three latent regimes with sixteen binary covariates, drawn with `make_regime_dgp` (section 15), and a sample of 1,500 persons with two forced arms and a free-choice arm. Examples 18, 24 and 25 draw 6,000 persons of the same population.

Three conventions hold in every module. Treatment and outcome values are zero-based integers. For a binary treatment and a binary outcome the arguments `x` and `y` name the treatment and the outcome of interest, with the defaults `x = 1` and `y = 1`; `x'` and `y'` denote the other treatment and the other outcome. PNS is `P(y_x, y'_{x'})`, PN is `P(y'_{x'} | x, y)` and PS is `P(y_x | x', y')`.

## 2. The data layout

### 2.1 Person-level data: `Design`

The design has `m` forced arms and one free-choice arm. A person allocated to the forced arm `j` receives treatment `j`. A person allocated to the free-choice arm chooses the treatment. `Design` holds one row per person:

- `arm`: `j` for the forced arm of treatment `j`, and `m` for the free-choice arm;
- `x`: the received treatment, equal to the arm in a forced arm and to the chosen treatment in the free-choice arm;
- `y`: the outcome;
- `features`: the pre-treatment covariates, one row per person;
- `m` and `n_y`: the numbers of treatment and outcome values (two by default);
- `pi`: the allocation probabilities of the arms; without a value, the shares of the arms in the data.

**Example 1. A design from arrays.**

```python
import numpy as np

from ibstrata.stratify import Design

arm = np.array([0, 0, 1, 1, 2, 2, 2, 2])  # two forced arms (0, 1) and the free-choice arm (2)
x = np.array([0, 0, 1, 1, 0, 0, 1, 1])  # received treatment
y = np.array([0, 1, 0, 1, 0, 1, 0, 1])  # outcome
features = np.arange(16).reshape(8, 2)  # two covariates per person

data = Design(arm, x, y, features)
print("persons:", data.n, "cells:", data.n_cells)
print("allocation probabilities:", data.pi)
print("cell of every person:", data.cell())

margins = data.margins()
print("experimental margins:")
print(margins.experimental)
print("observational margins:")
print(margins.observational)

subset = data.subset(data.arm == 2)
print("persons of the free-choice arm:", subset.n)
```

Output:

```text
persons: 8 cells: 8
allocation probabilities: [0.25 0.25 0.5 ]
cell of every person: [0 1 2 3 4 5 6 7]
experimental margins:
[[0.5 0.5]
 [0.5 0.5]]
observational margins:
[[0.25 0.25]
 [0.25 0.25]]
persons of the free-choice arm: 4
```

`Design.cell` returns the cell of the arm-augmented outcome of every person, `Design.relevance` the same information as rows with a single one, `Design.subset` the design of some persons, and `Design.margins` the margins of the sample, optionally with weights and a pseudo-count per cell.

### 2.2 The arm-augmented outcome and the eight cells of a binary design

The arm-augmented outcome `V = (S, X, Y)` joins the design arm with the observed treatment and outcome. A binary design has eight cells:

| Cell | Design arm | Observed values |
|---|---|---|
| 0 | forced arm of treatment 0 | `Y = 0` |
| 1 | forced arm of treatment 0 | `Y = 1` |
| 2 | forced arm of treatment 1 | `Y = 0` |
| 3 | forced arm of treatment 1 | `Y = 1` |
| 4 | free-choice arm | `X = 0`, `Y = 0` |
| 5 | free-choice arm | `X = 0`, `Y = 1` |
| 6 | free-choice arm | `X = 1`, `Y = 0` |
| 7 | free-choice arm | `X = 1`, `Y = 1` |

A distribution over `V` holds, in the cells of an arm, the allocation probability of the arm times the distribution of the observed values in the arm. Dividing the cells of every arm by the allocation probability gives the arm-conditional cell probabilities, on which every term of the Tian-Pearl bounds is an affine function. For `m` treatment values and `n` outcome values the layout has `m` blocks of `n` cells for the forced arms, followed by `m * n` cells for the free-choice arm in row-major order with the treatment first.

**Example 2. Margins and distributions over the arm-augmented outcome.**

```python
import numpy as np

from ibstrata.bounds import Margins
from ibstrata.bounds.arms import (
    arm_index,
    check_allocation,
    from_arm_distribution,
    to_arm_distribution,
)

margins = Margins([[0.7, 0.3], [0.4, 0.6]], [[0.3, 0.1], [0.2, 0.4]])
pi = check_allocation([0.25, 0.25, 0.5], 2)  # forced arm 0, forced arm 1, free-choice arm

q = to_arm_distribution(margins, pi)
print("distribution over the eight cells:", q)
print("design arm of every cell:", arm_index(2, 2))
print("arm-conditional cell probabilities:", q / pi[arm_index(2, 2)])

back = from_arm_distribution(q, 2, 2, pi)
print("experimental margins recovered:", np.allclose(back.experimental, margins.experimental))
print("observational margins recovered:", np.allclose(back.observational, margins.observational))
```

Output:

```text
distribution over the eight cells: [0.175 0.075 0.1   0.15  0.15  0.05  0.1   0.2  ]
design arm of every cell: [0 0 1 1 2 2 2 2]
arm-conditional cell probabilities: [0.7 0.3 0.4 0.6 0.3 0.1 0.2 0.4]
experimental margins recovered: True
observational margins recovered: True
```

### 2.3 Margins of combined data: `Margins`

`Margins` holds the two kinds of margins every bound of `ibstrata.bounds` reads. `experimental[j]` is the distribution of the potential outcome under treatment `j`, identified by the forced arm of treatment `j`. `observational[j, i]` is the probability of choosing treatment `j` and showing outcome `i` among persons who choose. Consistency requires `P(Y_x = y) >= P(X = x, Y = y)` in every cell; margins with the property are compatible. Sample proportions can violate compatibility by chance, and `project_compatible` returns the closest compatible margins.

**Example 3. Margins from counts, compatibility and projection.**

```python
import numpy as np

from ibstrata.bounds import Margins, project_compatible

margins = Margins.from_counts(
    experimental_counts=[[140, 60], [80, 120]],  # outcome counts of the two forced arms
    observational_counts=[[90, 30], [20, 60]],  # chosen treatment by outcome
    x_labels=("control", "treated"),
    y_labels=("no", "yes"),
)
print("experimental margins:")
print(margins.experimental)
print("observational margins:")
print(margins.observational)
print("P(X):", margins.p_x, "P(Y):", margins.p_y)
print("gap:", round(margins.compatibility_gap(), 4), "compatible:", margins.is_compatible())

noisy = Margins([[0.7, 0.3], [0.2, 0.8]], [[0.20, 0.15], [0.25, 0.40]])
print("gap:", round(noisy.compatibility_gap(), 4), "compatible:", noisy.is_compatible())
projected, distance = project_compatible(noisy, n_experimental=np.array([50, 50]),
                                         n_observational=50)
print("projected experimental margins:")
print(projected.experimental)
print("projected observational margins:")
print(projected.observational)
print("weighted distance moved:", round(distance, 4), "compatible:", projected.is_compatible())
```

Output:

```text
experimental margins:
[[0.7 0.3]
 [0.4 0.6]]
observational margins:
[[0.45 0.15]
 [0.1  0.3 ]]
P(X): [0.6 0.4] P(Y): [0.55 0.45]
gap: 0.15 compatible: True
gap: -0.05 compatible: False
projected experimental margins:
[[0.7  0.3 ]
 [0.25 0.75]]
projected observational margins:
[[0.2  0.15]
 [0.25 0.4 ]]
weighted distance moved: 5.0 compatible: True
```

`Margins.from_joint` gives the margins of a known joint distribution of the choice and all potential outcomes (Example 5), and `Design.margins` the margins of a sample (Example 1).

## 3. Bounds without covariates

### 3.1 Closed forms for a binary treatment and outcome

`tian_pearl` returns the sharp bounds of Tian and Pearl (2000) on PNS, PN and PS, with the bounds on the numerators of PN and PS, in a `BinaryBounds` object. Every interval is a `Bounds` object with the fields `lower`, `upper` and `method`; iteration unpacks the two endpoints. `monotonic_point` gives the point values under monotonicity (the treatment never prevents the outcome), and `monotonicity_violation` the contradiction of monotonicity visible in the margins.

**Example 4. Tian-Pearl bounds and the monotonic point.**

```python
from ibstrata.bounds import Margins, monotonic_point, monotonicity_violation, tian_pearl

margins = Margins.from_counts([[140, 60], [80, 120]], [[90, 30], [20, 60]])

bounds = tian_pearl(margins, x=1, y=1)
print("PNS:", bounds.pns)
print("PN: ", bounds.pn)
print("PS: ", bounds.ps)
print("numerator of PN:", bounds.pn_joint)
print("numerator of PS:", bounds.ps_joint)

lower, upper = bounds.pns
print("endpoints:", round(lower, 4), round(upper, 4), "width:", round(bounds.pns.width, 4))
print("0.4 inside the PNS interval:", bounds.pns.contains(0.4))

point = monotonic_point(margins)
print("under monotonicity:", {name: round(float(value), 4) for name, value in point.items()})
print("P(y_x') - P(y_x):", round(monotonicity_violation(margins), 4))
```

Output:

```text
PNS: Bounds([0.3000, 0.5500], method='Tian-Pearl')
PN:  Bounds([0.5000, 0.8333], method='Tian-Pearl')
PS:  Bounds([0.3333, 0.6667], method='Tian-Pearl')
numerator of PN: Bounds([0.1500, 0.2500], method='Tian-Pearl')
numerator of PS: Bounds([0.1500, 0.3000], method='Tian-Pearl')
endpoints: 0.3 0.55 width: 0.25
0.4 inside the PNS interval: True
under monotonicity: {'PNS': 0.3, 'PN': 0.5, 'PS': 0.3333}
P(y_x') - P(y_x): -0.3
```

### 3.2 Events and the exact linear program

`Event` states conditions on potential outcomes (`do`), on the chosen treatment (`x`) and on the observed outcome (`y`). `lp_bounds` returns the sharp bounds on the probability of any event, or on the probability of an event given an event of observed variables, for any number of treatment and outcome values. The result carries two witnesses: joint distributions of the choice and the potential outcomes which reproduce the margins and attain the endpoints.

**Example 5. Events, exact bounds and witnesses.**

```python
import numpy as np

from ibstrata.bounds import (
    Event,
    Margins,
    event_probability,
    lp_bounds,
    lp_value_dual_norm,
    response_cells,
    tian_pearl,
)

margins = Margins.from_counts([[140, 60], [80, 120]], [[90, 30], [20, 60]])

pns_event = Event(do={1: 1, 0: 0})  # Y_1 = 1 and Y_0 = 0
pn_event = Event(do={0: 0})  # Y_0 = 0, given X = 1 and Y = 1
print(pns_event.describe(margins.x_labels, margins.y_labels))
print(pn_event.conjoin(Event(x=1, y=1)).describe(margins.x_labels, margins.y_labels))
print("observed variables only:", pn_event.observed_only(), Event(x=1, y=1).observed_only())

pns = lp_bounds(margins, pns_event)
pn = lp_bounds(margins, pn_event, given=Event(x=1, y=1))
ps = lp_bounds(margins, Event(do={1: 1}), given=Event(x=0, y=0))
closed = tian_pearl(margins)
for name, exact, formula in (("PNS", pns, closed.pns), ("PN", pn, closed.pn),
                             ("PS", ps, closed.ps)):
    print(f"{name:3s} {exact}")
    print(f"    {formula}")

# A witness is a joint distribution P(X, Y_0, Y_1) in the order of response_cells.
print("first cells:", response_cells(2, 2)[:3])
witness = pns.lower_witness.reshape(2, 2, 2)
print("probability of the event under the lower witness:",
      round(event_probability(witness, pns_event), 4))
print("margins of Y_0 and Y_1 under the witness:",
      witness.sum(axis=(0, 2)), witness.sum(axis=(0, 1)))

# A known joint distribution lies inside the bounds at the margins of the distribution.
rng = np.random.default_rng(0)
joint = rng.dirichlet(np.ones(8)).reshape(2, 2, 2)
known = Margins.from_joint(joint)
print("probability under a known joint:", round(event_probability(joint, pns_event), 4))
print("bounds at the margins of the joint:", lp_bounds(known, pns_event))

# Sensitivity of the two bounds to the margins: largest absolute dual values.
print("dual norms:", lp_value_dual_norm(margins, pns_event))
```

Output:

```text
P(y1_{x1}, y2_{x2})
P(y1_{x1}, x2, y2)
observed variables only: False True
PNS Bounds([0.3000, 0.5500], method='exact LP')
    Bounds([0.3000, 0.5500], method='Tian-Pearl')
PN  Bounds([0.5000, 0.8333], method='exact LP')
    Bounds([0.5000, 0.8333], method='Tian-Pearl')
PS  Bounds([0.3333, 0.6667], method='exact LP')
    Bounds([0.3333, 0.6667], method='Tian-Pearl')
first cells: [(0, (0, 0)), (0, (0, 1)), (0, (1, 0))]
probability of the event under the lower witness: 0.3
margins of Y_0 and Y_1 under the witness: [0.7 0.3] [0.4 0.6]
probability under a known joint: 0.497
bounds at the margins of the joint: Bounds([0.3670, 0.6007], method='exact LP')
dual norms: (1.0, 1.0)
```

### 3.3 Treatments and outcomes with several values

`lp_bounds` covers every event for multi-valued treatments and outcomes. The closed forms cover two families. `li_pearl_theorem4` to `li_pearl_theorem7` reproduce the bounds with one hypothetical term of Li and Pearl (2024); `preservation_sharp` and `replacement_sharp` give the attained lower bounds for the quantities of Theorems 4 and 5. `shu_wang_li_pns` gives the closed-form bounds of Shu, Wang and Li (2026) on the probability of several potential outcomes at once. In the closed forms, `i` and `k` are outcome indices and `j` and `p` treatment indices, except in `li_pearl_theorem6`, where `k` is the chosen treatment.

**Example 6. Three treatments and three outcomes.**

```python
from ibstrata.bounds import (
    Event,
    Margins,
    li_pearl_theorem4,
    li_pearl_theorem5,
    li_pearl_theorem6,
    li_pearl_theorem7,
    lp_bounds,
    preservation_sharp,
    replacement_sharp,
    shu_wang_li_pns,
)

# Counts of a worked example of Li and Pearl (2024): rows are treatments, columns outcomes.
experimental_counts = [[80, 7, 213], [184, 29, 87], [87, 189, 24]]
observational_counts = [[238, 20, 7], [10, 77, 259], [147, 72, 70]]
margins = Margins.from_counts(experimental_counts, observational_counts)
print("compatible:", margins.is_compatible())

# Probability of Y_{x1} = y3, Y_{x2} = y1 and Y_{x3} = y2 at once.
query = [(0, 2), (1, 0), (2, 1)]  # (treatment index, outcome index)
print("three potential outcomes at once:")
print("  ", lp_bounds(margins, Event(do=dict(query))))
print("  ", shu_wang_li_pns(margins, query))

# One hypothetical term: Y_{x2} = y1 together with observed variables.
print("Y_{x2} = y1 with Y = y1:")
print("  ", li_pearl_theorem4(margins, i=0, j=1))
print("  ", preservation_sharp(margins, i=0, j=1))
print("  ", lp_bounds(margins, Event(do={1: 0}, y=0)))
print("Y_{x2} = y1 with Y = y3:")
print("  ", li_pearl_theorem5(margins, i=0, j=1, k=2))
print("  ", replacement_sharp(margins, i=0, j=1, k=2))
print("  ", lp_bounds(margins, Event(do={1: 0}, y=2)))
print("Y_{x2} = y1 with X = x3:")
print("  ", li_pearl_theorem6(margins, i=0, j=1, k=2))
print("  ", lp_bounds(margins, Event(do={1: 0}, x=2)))
print("Y_{x2} = y1 with X = x1 and Y = y3:")
print("  ", li_pearl_theorem7(margins, i=0, j=1, k=2, p=0))
print("  ", lp_bounds(margins, Event(do={1: 0}, x=0, y=2)))

# A conditional probability: Y_{x1} = y3 given X = x2 and Y = y3.
conditional = lp_bounds(margins, Event(do={0: 2}), given=Event(x=1, y=2))
joint = li_pearl_theorem7(margins, i=2, j=0, k=2, p=1)
p_given = margins.observational[1, 2]
print("Y_{x1} = y3 given X = x2 and Y = y3:")
print("  ", conditional)
print("   from Theorem 7:", round(joint.lower / p_given, 4), round(joint.upper / p_given, 4))
```

Output:

```text
compatible: True
three potential outcomes at once:
   Bounds([0.0633, 0.0989], method='exact LP')
   Bounds([0.0633, 0.0989], method='Shu-Wang-Li Theorem 2')
Y_{x2} = y1 with Y = y1:
   Bounds([0.0522, 0.4389], method='Li-Pearl Theorem 4 (as printed)')
   Bounds([0.4256, 0.4389], method='sharp single-term (preservation)')
   Bounds([0.4256, 0.4389], method='exact LP')
Y_{x2} = y1 with Y = y3:
   Bounds([0.0644, 0.0856], method='Li-Pearl Theorem 5 (as printed)')
   Bounds([0.0722, 0.0856], method='sharp single-term (replacement)')
   Bounds([0.0722, 0.0856], method='exact LP')
Y_{x2} = y1 with X = x3:
   Bounds([0.3078, 0.3211], method='Li-Pearl Theorem 6')
   Bounds([0.3078, 0.3211], method='exact LP')
Y_{x2} = y1 with X = x1 and Y = y3:
   Bounds([0.0000, 0.0078], method='Li-Pearl Theorem 7')
   Bounds([0.0000, 0.0078], method='exact LP')
Y_{x1} = y3 given X = x2 and Y = y3:
   Bounds([0.9884, 1.0000], method='exact LP')
   from Theorem 7: 0.9884 1.0
```

## 4. Stratified bounds

For a stratifier of pre-treatment covariates, randomization holds within every stratum. The bounds of each stratum are valid for the stratum, and the average of the stratum bounds, weighted by the probabilities of the strata, is valid for the population. The stratified interval lies inside the interval without covariates. `stratified_tian_pearl` averages the Tian-Pearl bounds, `stratified_lp` the exact bounds of any event, and `stratified` the bounds of any function of the margins; `mix_margins` pools the strata. Conditional probabilities (PN, PS) follow from the averaged bounds of the numerator divided by the averaged probability of the conditioning event.

**Example 7. Population bounds with and without strata.**

```python
from ibstrata.bounds import (
    Event,
    lp_bounds,
    mix_margins,
    stratified,
    stratified_lp,
    stratified_tian_pearl,
    tian_pearl,
)
from ibstrata.simulate import make_regime_dgp, purity_compositions

# A population of three regimes with known margins in every regime.
dgp = make_regime_dgp(k=3, type_probs=purity_compositions(3, 0.85), seed=3)
margins_by_regime = dgp.regime_margins()
weights = dgp.regime_probs

pooled = tian_pearl(mix_margins(margins_by_regime, weights))
by_regime = stratified_tian_pearl(margins_by_regime, weights)
print("truth:", {name: round(value, 4) for name, value in dgp.truth().items()})
for name in ("pns", "pn", "ps"):
    print(f"{name.upper():3s} without strata: {getattr(pooled, name)}")
    print(f"    with strata:    {getattr(by_regime, name)}")

event = Event(do={1: 1, 0: 0})
print("PNS by the linear program:", stratified_lp(margins_by_regime, weights, event))
print("PN by the linear program: ",
      stratified_lp(margins_by_regime, weights, Event(do={0: 0}), given=Event(x=1, y=1)))
print("PNS through stratified:   ",
      stratified(lambda mg: lp_bounds(mg, event), margins_by_regime, weights))
```

Output:

```text
truth: {'PNS': 0.3233, 'PN': 0.6782, 'PS': 0.4409}
PNS without strata: Bounds([0.2933, 0.5466], method='Tian-Pearl')
    with strata:    Bounds([0.2960, 0.3833], method='stratified Tian-Pearl')
PN  without strata: Bounds([0.6534, 1.0000], method='Tian-Pearl')
    with strata:    Bounds([0.6534, 0.7647], method='stratified Tian-Pearl')
PS  without strata: Bounds([0.3338, 1.0000], method='Tian-Pearl')
    with strata:    Bounds([0.3471, 0.5911], method='stratified Tian-Pearl')
PNS by the linear program: Bounds([0.2960, 0.3833], method='stratified exact LP')
PN by the linear program:  Bounds([0.6534, 0.7647], method='stratified exact LP')
PNS through stratified:    Bounds([0.2960, 0.3833], method='stratified exact LP')
```

The margins of Example 7 are exact, so the intervals are identification intervals without sampling error. Sections 5 to 10 treat the estimation of stratified bounds from a sample.

## 5. Plug-in estimates with cross-fitted strata

A stratifier is valid when the strata of a person are fixed without the outcome of the person. Strata fixed in advance satisfy the condition. Strata learned from the data satisfy the condition through cross-fitting: `crossfit` splits the persons into folds balanced within the design arms, fits one encoder per fold on the persons outside the fold, assigns the persons of the fold with the encoder, and aligns the strata of the fold encoders onto common labels. The result is a `CrossFit` object with the fold of every person; `out_of_fold_memberships` returns the cross-fitted memberships in one call.

The plug-in estimate evaluates the stratified Tian-Pearl bounds at the sample margins of the strata:

- `plain_bounds` gives the estimate without strata;
- `stratified_from_memberships` gives the estimate for given memberships, pools small strata and offers a bootstrap bias correction;
- `honest_bounds` runs cross-fitting and the estimate in one call (`mode="pooled"`), or averages the bounds of the folds (`mode="fold"`), and returns a `StratifiedEstimate`;
- `bootstrap` returns resampled endpoints of any estimator, and `imbens_manski` builds an interval from two estimates and two standard errors.

The endpoints of a plug-in estimate are maxima and minima of estimated terms and carry the drift of estimated maxima and minima. The functions of the section return no interval with a stated level; sections 8 and 10 give estimates without the drift and the intervals with a stated level.

**Example 8. Plug-in estimates.**

```python
import numpy as np

from ibstrata.simulate import make_regime_dgp, purity_compositions
from ibstrata.stratify import (
    KMeansEncoder,
    bootstrap,
    crossfit,
    fold_labels,
    honest_bounds,
    imbens_manski,
    out_of_fold_memberships,
    plain_bounds,
    pool_small_strata,
    stratified_from_memberships,
)

dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                      type_probs=purity_compositions(3, 0.85), seed=3)
data, regime = dgp.sample(1500, np.random.default_rng(0))
print("population bounds without covariates:", dgp.marginal_bounds().pns)
print("population bounds of the regimes:    ", dgp.oracle_bounds().pns)

# Without strata.
plain = plain_bounds(data)
print("plug-in without strata:", plain.pns)

# Cross-fitted strata, step by step.
cross_fit, fold_of = crossfit(data, KMeansEncoder(k=3), folds=2, seed=0)
memberships = cross_fit.memberships(data, fold_of)
print("fold sizes:", np.bincount(fold_of), "common strata:", cross_fit.k)
same = out_of_fold_memberships(data, KMeansEncoder(k=3), folds=2, seed=0)
print("out_of_fold_memberships gives the same memberships:", np.allclose(memberships, same))
bounds, incompatible, strata = stratified_from_memberships(data, memberships)
print("plug-in with strata:", bounds.pns)
print("incompatible strata:", incompatible, "strata after pooling:", strata)

# The same estimate in one call, and the variant averaging the bounds of the folds.
pooled = honest_bounds(data, KMeansEncoder(k=3), folds=2, seed=0)
by_fold = honest_bounds(data, KMeansEncoder(k=3), folds=2, seed=0, mode="fold")
print("pooled:", pooled.bounds.pns)
print("average of", len(by_fold.folds), "folds:", by_fold.bounds.pns)

# fold_labels draws the folds of crossfit, for strata fixed in advance.
print("same folds from fold_labels:", np.array_equal(fold_of, fold_labels(data, 2, seed=0)))

# Strata under five persons would be pooled before the margins are estimated.
print("memberships after pooling:", pool_small_strata(memberships, min_weight=5.0).shape)

# Resampled endpoints and an interval from two standard errors.
draws = bootstrap(data, plain_bounds, reps=200, seed=0)
se_lower, se_upper = draws.std(axis=0, ddof=1)
print("standard errors of the endpoints:", round(se_lower, 4), round(se_upper, 4))
interval = imbens_manski(plain.pns.lower, plain.pns.upper, se_lower, se_upper, level=0.95)
print("interval of Imbens and Manski:", tuple(round(float(v), 4) for v in interval))
```

Output:

```text
population bounds without covariates: Bounds([0.2933, 0.5466], method='Tian-Pearl')
population bounds of the regimes:     Bounds([0.2960, 0.3833], method='stratified Tian-Pearl')
plug-in without strata: Bounds([0.2689, 0.5700], method='stratified Tian-Pearl')
fold sizes: [751 749] common strata: 3
out_of_fold_memberships gives the same memberships: True
plug-in with strata: Bounds([0.2843, 0.4351], method='stratified Tian-Pearl')
incompatible strata: 0 strata after pooling: 3
pooled: Bounds([0.2843, 0.4351], method='stratified Tian-Pearl')
average of 2 folds: Bounds([0.2897, 0.4327], method='honest stratified Tian-Pearl')
same folds from fold_labels: True
memberships after pooling: (1500, 3)
standard errors of the endpoints: 0.0314 0.0235
interval of Imbens and Manski: (0.2173, 0.6086)
```

## 6. Relevance models

A relevance model estimates, for every person, the distribution of the arm-augmented outcome given the covariates. Every model has `fit(data)` and `predict(data)`; `predict` returns one row of eight cell probabilities per person, in which the cells of every design arm sum to the allocation probability of the arm. The fitted distributions feed the clustering rules of section 7 and the selection of terms per person of section 8. The package offers four relevance models and one wrapper:

| Model | Idea | Where |
|---|---|---|
| nearest neighbors | observed cells averaged over the nearest persons in feature space, assembled arm by arm | `knn_smoother`, `smoothed_relevance`, `relevance_weights`, `choose_neighbors`; used by `BottleneckEncoder(relevance="neighbors")` |
| logistic | one multinomial logistic regression per design arm | `LogisticRelevance` |
| any classifier | one classifier with `fit`, `predict_proba` and `classes_` per design arm | `ClassifierRelevance` |
| latent classes | a mixture of class distributions with class probabilities by regression, fitted on all arms at once | `LatentClassRelevance` |
| tuned | the candidate with the best predictive fit on an inner split | `TunedRelevance` (section 9) |

**Example 9. Nearest-neighbor relevance.**

```python
import numpy as np

from ibstrata.mib import knn_smoother, loo_log_likelihood
from ibstrata.simulate import make_regime_dgp, purity_compositions
from ibstrata.stratify import choose_neighbors, relevance_weights, smoothed_relevance

dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                      type_probs=purity_compositions(3, 0.85), seed=3)
data, regime = dgp.sample(1500, np.random.default_rng(0))

# One weight per covariate: information about the arm-augmented outcome less a bias term.
weights = relevance_weights(data)
print("relevance weights:")
print(weights.round(3))

# Neighborhood size with the largest leave-one-out log-likelihood.
k = choose_neighbors(data, candidates=(5, 15, 45))
print("neighbors:", k)
log_likelihood = loo_log_likelihood(data.features, data.cell(), data.n_cells, k)
print("leave-one-out log-likelihood:", round(log_likelihood, 2))

# Row i of the smoother spreads person i over the k nearest persons.
smoother = knn_smoother(data.features, k, weights=weights)
fitted = smoothed_relevance(data, smoother, alpha=0.05)
print("fitted distributions:", fitted.shape)
print("first row:", fitted[0].round(3))
error = np.abs(fitted - dgp.exact_relevance(data.features)).mean()
print("mean absolute error:", round(error, 4))
```

Output:

```text
relevance weights:
[0.042 0.001 0.04  0.056 0.04  0.001 0.023 0.022 0.052 0.    0.045 0.043
 0.001 0.    0.    0.   ]
neighbors: 45
leave-one-out log-likelihood: -2821.48
fitted distributions: (1500, 8)
first row: [0.185 0.149 0.14  0.194 0.036 0.068 0.162 0.068]
mean absolute error: 0.0375
```

**Example 10. Logistic relevance.**

```python
import numpy as np

from ibstrata.simulate import make_regime_dgp, purity_compositions
from ibstrata.stratify import LogisticRelevance

dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                      type_probs=purity_compositions(3, 0.85), seed=3)
data, regime = dgp.sample(1500, np.random.default_rng(0))

model = LogisticRelevance(penalty=1.0).fit(data)
fitted = model.predict(data)
print("fitted distributions:", fitted.shape)
print("first row:", fitted[0].round(3))
print("cells of the three arms sum to:", fitted[0, :2].sum().round(4),
      fitted[0, 2:4].sum().round(4), fitted[0, 4:].sum().round(4))
print("fitted effect of the first persons:", model.effect(data)[:3].round(3))
error = np.abs(fitted - dgp.exact_relevance(data.features)).mean()
print("mean absolute error:", round(error, 4))

# A model reading the first twelve covariates only.
narrow = LogisticRelevance(penalty=1.0, feature_columns=np.arange(12)).fit(data)
print("model on twelve covariates:", narrow.predict(data).shape)
```

Output:

```text
fitted distributions: (1500, 8)
first row: [0.294 0.039 0.171 0.162 0.127 0.04  0.075 0.091]
cells of the three arms sum to: 0.3333 0.3333 0.3333
fitted effect of the first persons: [0.369 0.3   0.263]
mean absolute error: 0.0276
model on twelve covariates: (1500, 8)
```

`ClassifierRelevance` takes a function returning a new classifier. The classifier needs `fit(features, labels)`, `predict_proba(features)` and the attribute `classes_`, the interface of scikit-learn classifiers. Example 11 wraps the multinomial regression of the package (`fit_softmax`, which returns a `SoftmaxModel`) and needs no further library; Example 12 uses a classifier of scikit-learn, a library outside the dependencies of `ibstrata`.

**Example 11. A relevance model from any classifier.**

```python
import numpy as np

from ibstrata.relevance import fit_softmax
from ibstrata.simulate import make_regime_dgp, purity_compositions
from ibstrata.strata import ClassifierRelevance
from ibstrata.stratify import LogisticRelevance


class SoftmaxClassifier:
    """Classifier with fit, predict_proba and classes_ around fit_softmax."""

    def fit(self, features, labels):
        self.classes_ = np.arange(int(labels.max()) + 1)
        self._model = fit_softmax(features, labels, self.classes_.size, penalty=1.0)
        return self

    def predict_proba(self, features):
        return self._model.predict(features)


dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                      type_probs=purity_compositions(3, 0.85), seed=3)
data, regime = dgp.sample(1500, np.random.default_rng(0))

model = ClassifierRelevance(SoftmaxClassifier).fit(data)
fitted = model.predict(data)
reference = LogisticRelevance(1.0).fit(data).predict(data)
print("fitted distributions:", fitted.shape)
print("agreement with LogisticRelevance:", np.allclose(fitted, reference))
```

Output:

```text
fitted distributions: (1500, 8)
agreement with LogisticRelevance: True
```

**Example 12. A scikit-learn classifier (needs `pip install scikit-learn`).**

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

from ibstrata.simulate import make_regime_dgp, purity_compositions
from ibstrata.strata import ClassifierRelevance

dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                      type_probs=purity_compositions(3, 0.85), seed=3)
data, regime = dgp.sample(1500, np.random.default_rng(0))

model = ClassifierRelevance(lambda: LogisticRegression(C=1.0, max_iter=1000)).fit(data)
fitted = model.predict(data)
print("fitted distributions:", fitted.shape, "all positive:", bool((fitted > 0).all()))
error = np.abs(fitted - dgp.exact_relevance(data.features)).mean()
print("mean absolute error:", round(error, 4))
```

Output:

```text
fitted distributions: (1500, 8) all positive: True
mean absolute error: 0.0272
```

`LatentClassRelevance` describes the dependence of the arm-augmented outcome on the covariates through `k` latent classes. The fitted distribution of a person is a mixture of `k` class distributions, so the model suits populations in which a few types of persons explain the heterogeneity. The classes also serve as strata through `memberships`.

**Example 13. The latent-class relevance model.**

```python
import numpy as np

from ibstrata.choice import log_probability
from ibstrata.latent import LatentClassRelevance
from ibstrata.simulate import make_regime_dgp, purity_compositions
from ibstrata.stratify import LogisticRelevance

dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                      type_probs=purity_compositions(3, 0.85), seed=3)
data, regime = dgp.sample(1500, np.random.default_rng(0))
new, _ = dgp.sample(2000, np.random.default_rng(1))

model = LatentClassRelevance(k=3, penalty=10.0).fit(data)
print("EM iterations:", len(model.history_) - 1)
print("penalized log-likelihood, first and last:",
      round(model.history_[0], 2), round(model.history_[-1], 2))
print("cell distributions of the classes, every arm summing to one:")
print(model.cells_.round(2))

classes = model.class_probabilities(data)  # persons by classes
fitted = model.predict(data)  # persons by cells
strata = model.memberships(data)  # hard classes
print("class probabilities:", classes.shape, "fitted distributions:", fitted.shape)
print("persons per class:", strata.sum(axis=0).astype(int))
error = np.abs(fitted - dgp.exact_relevance(data.features)).mean()
print("mean absolute error:", round(error, 4))

# Predictive fit on persons outside the fit, against the logistic model.
logistic = LogisticRelevance(10.0).fit(data)
print("predictive fit, latent classes:", round(model.log_probability(new), 4))
print("predictive fit, logistic:      ", round(log_probability(logistic, new), 4))

# EM from given starting memberships; default_start gives the default.
start = model.default_start(data)
again = LatentClassRelevance(k=3, penalty=10.0).fit(data, start=start)
print("same fit from the default start:", np.allclose(again.predict(data), fitted))
```

Output:

```text
EM iterations: 42
penalized log-likelihood, first and last: -1083.66 -1012.65
cell distributions of the classes, every arm summing to one:
[[0.91 0.09 0.06 0.94 0.23 0.   0.01 0.76]
 [0.89 0.11 0.91 0.09 0.34 0.04 0.62 0.01]
 [0.04 0.96 0.06 0.94 0.06 0.68 0.02 0.23]]
class probabilities: (1500, 3) fitted distributions: (1500, 8)
persons per class: [528 537 435]
mean absolute error: 0.0144
predictive fit, latent classes: -0.6751
predictive fit, logistic:       -0.7055
same fit from the default start: True
```

## 7. Strata from fitted distributions

An encoder has `fit(data)` and `memberships(data)`; the memberships of a person sum to one over the strata. The encoders differ in the object clustered and in the rule:

| Encoder | Strata | Memberships |
|---|---|---|
| `BottleneckEncoder` | information bottleneck on relevance distributions from nearest neighbors or from the logistic model | soft |
| `DistributionEncoder` | any rule of `RULES` on the fitted distributions of any relevance model | soft for `"bottleneck"` and `"term-pairs-soft"`, hard otherwise |
| `KMeansEncoder` | k-means on the covariates, optionally weighted by relevance | hard |
| `FittedKMeansEncoder` | k-means on the fitted distributions of the logistic model | hard |
| `EffectQuantileEncoder` | quantile groups of the fitted effect | hard |
| `TermPairEncoder` | the `k` pairs of terms with the narrowest bounds | hard |
| `ReachPracticeEncoder` | products of reach regimes and practice regimes from two groups of covariates | soft |
| `ProductEncoder` | combinations of the strata of several encoders | product of the parts |
| `AutoStrataEncoder` | any encoder family with the number of strata chosen inside the fitting sample | of the chosen encoder |
| `FixedEncoder` | a known function of the covariates | as returned by the function |
| `LatentClassRelevance` | the most probable latent class | hard |

**Example 14. The encoders of `ibstrata.stratify`.**

```python
import numpy as np

from ibstrata.simulate import make_regime_dgp, purity_compositions
from ibstrata.stratify import (
    BottleneckEncoder,
    EffectQuantileEncoder,
    FittedKMeansEncoder,
    FixedEncoder,
    KMeansEncoder,
    TermPairEncoder,
)

dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                      type_probs=purity_compositions(3, 0.85), seed=3)
data, regime = dgp.sample(600, np.random.default_rng(0))
betas = np.geomspace(0.5, 300, 20)  # a short annealing schedule keeps the example fast

encoders = {
    "bottleneck, neighbors": BottleneckEncoder(k=3, betas=betas, neighbors=25),
    "bottleneck, logistic": BottleneckEncoder(k=3, betas=betas, relevance="logistic"),
    "k-means on covariates": KMeansEncoder(k=3),
    "k-means on weighted covariates": KMeansEncoder(k=3, weighted=True),
    "k-means on fitted distributions": FittedKMeansEncoder(k=3),
    "quantiles of the fitted effect": EffectQuantileEncoder(k=3),
    "pairs of terms": TermPairEncoder(k=3),
    "fixed rule": FixedEncoder(lambda d: (d.features[:, 0] > 0.5).astype(int)),
}
for name, encoder in encoders.items():
    memberships = encoder.fit(data).memberships(data)
    print(f"{name:32s} {memberships.shape} shares {memberships.mean(axis=0).round(2)}")
```

Output:

```text
bottleneck, neighbors            (600, 3) shares [0.33 0.31 0.36]
bottleneck, logistic             (600, 3) shares [0.36 0.29 0.35]
k-means on covariates            (600, 3) shares [0.29 0.35 0.36]
k-means on weighted covariates   (600, 3) shares [0.35 0.32 0.33]
k-means on fitted distributions  (600, 3) shares [0.35 0.28 0.37]
quantiles of the fitted effect   (600, 3) shares [0.33 0.33 0.33]
pairs of terms                   (600, 3) shares [0.27 0.39 0.34]
fixed rule                       (600, 2) shares [0.42 0.58]
```

`DistributionEncoder` separates the relevance model from the clustering rule. `make_model` names the relevance model; the argument `model` of `fit` passes a model already fitted on the same persons, so one fit serves several rules. `max_fit` limits the number of fitted distributions entering the annealing of the bottleneck rule.

**Example 15. The clustering rules of `DistributionEncoder`.**

```python
import numpy as np

from ibstrata.latent import LatentClassRelevance
from ibstrata.simulate import make_regime_dgp, purity_compositions
from ibstrata.strata import RULES, DistributionEncoder
from ibstrata.stratify import LogisticRelevance

dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                      type_probs=purity_compositions(3, 0.85), seed=3)
data, regime = dgp.sample(1500, np.random.default_rng(0))

model = LogisticRelevance(1.0).fit(data)  # one fit serves every rule
for rule in RULES:
    encoder = DistributionEncoder(k=3, rule=rule, seed=1, betas=np.geomspace(0.5, 300, 20),
                                  max_fit=300)
    memberships = encoder.fit(data, model=model).memberships(data)
    hard = bool(np.isin(memberships, (0.0, 1.0)).all())
    print(f"{rule:16s} {memberships.shape} hard: {hard} "
          f"shares {memberships.mean(axis=0).round(2)}")

# Another relevance model enters through make_model.
classes = DistributionEncoder(k=3, rule="kmeans", seed=1,
                              make_model=lambda: LatentClassRelevance(k=3, penalty=10.0))
shares = classes.fit(data).memberships(data).mean(axis=0).round(2)
print("k-means on the distributions of the latent-class model, shares", shares)
```

Output:

```text
bottleneck       (1500, 3) hard: False shares [0.32 0.34 0.34]
kmeans           (1500, 3) hard: True shares [0.29 0.37 0.34]
kmeans-arm       (1500, 3) hard: True shares [0.29 0.37 0.34]
kmeans-root      (1500, 3) hard: True shares [0.34 0.31 0.35]
kmeans-terms     (1500, 3) hard: True shares [0.32 0.36 0.32]
term-pairs       (1500, 3) hard: True shares [0.36 0.45 0.19]
term-pairs-soft  (1500, 3) hard: False shares [0.36 0.45 0.19]
k-means on the distributions of the latent-class model, shares [0.31 0.34 0.35]
```

The width of the Tian-Pearl PNS bounds at a distribution is the smallest of sixteen pair widths, one per pair of a lower and an upper term. `pair_widths` returns the sixteen widths, and `best_term_pairs` the `k` pairs giving the narrowest bounds of `k` strata. `TermPairEncoder` and the rules `"term-pairs"` and `"term-pairs-soft"` assign every person to the narrowest chosen pair at the fitted distribution of the person.

**Example 16. Pairs of terms.**

```python
import numpy as np

from ibstrata.simulate import make_regime_dgp, purity_compositions
from ibstrata.stratify import TermPairEncoder, best_term_pairs, pair_widths, pns_terms

dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                      type_probs=purity_compositions(3, 0.85), seed=3)
data, regime = dgp.sample(1500, np.random.default_rng(0))

lower_terms, upper_terms = pns_terms()
print("coefficients of the terms:", lower_terms.shape, upper_terms.shape)

# Exact distributions of the simulated population at the covariates of the sample.
exact = dgp.exact_relevance(data.features)
widths = pair_widths(exact, data.pi)  # persons by sixteen pairs
print("width of the bounds of the full covariates:", round(widths.min(axis=1).mean(), 4))
for k in (1, 2, 3, 4):
    pairs, value = best_term_pairs(widths, k)
    print(k, "pairs:", [(int(c) // 4, int(c) % 4) for c in pairs], "width:", round(value, 4))

encoder = TermPairEncoder(k=3).fit(data)
print("pairs chosen at the fitted distributions:", encoder.pairs)
print("shares of the strata:", encoder.memberships(data).mean(axis=0).round(2))
```

Output:

```text
coefficients of the terms: (4, 8) (4, 8)
width of the bounds of the full covariates: 0.145
1 pairs: [(1, 2)] width: 0.253
2 pairs: [(1, 0), (1, 1)] width: 0.1464
3 pairs: [(1, 0), (1, 1), (2, 0)] width: 0.145
4 pairs: [(1, 0), (1, 1), (2, 0), (2, 1)] width: 0.145
pairs chosen at the fitted distributions: [(1, 0), (1, 1), (3, 2)]
shares of the strata: [0.36 0.45 0.19]
```

`ProductEncoder` crosses the strata of several encoders, for example one encoder per group of covariates. `ReachPracticeEncoder` fits two regimes jointly with the multivariate bottleneck: reach regimes from access covariates and practice regimes from practice covariates.

**Example 17. Product strata and the reach-practice encoder.**

```python
import numpy as np

from ibstrata.simulate import make_two_regime_dgp
from ibstrata.strata import DistributionEncoder, ProductEncoder
from ibstrata.stratify import LogisticRelevance, ReachPracticeEncoder

# Two binary regimes carried by two groups of ten covariates each.
dgp = make_two_regime_dgp(d_signal=8, d_noise=2, separation=0.7, seed=1)
data, regime = dgp.sample(600, np.random.default_rng(0))
access, practice = np.arange(10), np.arange(10, 20)

product = ProductEncoder([
    DistributionEncoder(k=2, rule="kmeans", make_model=lambda: LogisticRelevance(1.0, access)),
    DistributionEncoder(k=2, rule="kmeans", make_model=lambda: LogisticRelevance(1.0, practice)),
])
memberships = product.fit(data).memberships(data)
print("product strata:", memberships.shape, "shares", memberships.mean(axis=0).round(2))

encoder = ReachPracticeEncoder(access_columns=access, practice_columns=practice, k_a=2, k_m=2,
                               neighbors=15, betas=np.geomspace(1, 60, 15))
encoder.fit(data)
reach, practice_regimes = encoder.regime_memberships(data)
print("regime memberships:", reach.shape, practice_regimes.shape)
strata = encoder.memberships(data)
print("reach-practice strata:", strata.shape, "shares", strata.mean(axis=0).round(2))
```

Output:

```text
product strata: (600, 4) shares [0.22 0.21 0.28 0.29]
regime memberships: (600, 2) (600, 2)
reach-practice strata: (600, 4) shares [0.23 0.23 0.28 0.26]
```

The number of strata is a choice. `strata_gains` measures, on an inner split of the fitting sample, the gain in the width of the bounds of `k` strata against one pair of terms for all persons. `choose_strata` takes the smallest number within one standard error of the largest gain, and one stratum when no gain is positive; with the argument `threshold`, `choose_strata` also returns one stratum when the largest gain is at most `threshold` standard errors. `AutoStrataEncoder` makes the choice inside `fit`, so a cross-fitted encoder of the class stays a stratifier fitted out of fold.

The standard error of a gain falls with the number of persons of the inner split. Example 18 draws 6,000 persons: with 1,500 persons of the population the standard errors of the four gains lie near 0.06 and every gain lies under 0.02, so the gains separate no candidate from one pair of terms.

**Example 18. The number of strata chosen inside the fitting sample.**

```python
import numpy as np

from ibstrata.simulate import make_regime_dgp, purity_compositions
from ibstrata.strata import AutoStrataEncoder, DistributionEncoder, choose_strata, strata_gains
from ibstrata.stratify import crossfit

dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                      type_probs=purity_compositions(3, 0.85), seed=3)
data, regime = dgp.sample(6000, np.random.default_rng(0))


def make_encoder(k):
    return DistributionEncoder(k=k, rule="kmeans", seed=1)


gains = strata_gains(data, make_encoder, k_values=(2, 3, 4, 5), seed=0)
for k, (gain, standard_error) in gains.items():
    print(k, "gain:", round(gain, 4), "standard error:", round(standard_error, 4))
print("chosen number:", choose_strata(gains))
print("with a threshold of two standard errors:", choose_strata(gains, threshold=2.0))

auto = AutoStrataEncoder(make_encoder, k_values=(2, 3, 4, 5), seed=0).fit(data)
print("chosen by the encoder:", auto.k_, "memberships:", auto.memberships(data).shape)

# Cross-fitted: every fold encoder chooses the number on the persons outside the fold.
template = AutoStrataEncoder(make_encoder, k_values=(2, 3, 4, 5), seed=0)
cross_fit, fold_of = crossfit(data, template, folds=2, seed=0)
print("numbers chosen in the folds:", [encoder.k_ for encoder in cross_fit.encoders])
print("cross-fitted memberships:", cross_fit.memberships(data, fold_of).shape)
```

Output:

```text
2 gain: 0.0945 standard error: 0.0235
3 gain: 0.117 standard error: 0.0175
4 gain: 0.0948 standard error: 0.0237
5 gain: 0.1043 standard error: 0.0198
chosen number: 3
with a threshold of two standard errors: 3
chosen by the encoder: 3 memberships: (6000, 3)
numbers chosen in the folds: [3, 2]
cross-fitted memberships: (6000, 3)
```

## 8. Selection maps and estimates as sums of arm means

The Tian-Pearl lower bound on PNS is the largest of four terms and the upper bound the smallest of four terms; each term is an affine function of the arm-conditional cell probabilities (`pns_terms`). The estimates of `ibstrata.selection` rest on one property. A selection map sends the covariates of a person to one lower and one upper term. For any map fixed without the persons the map is evaluated on, the mean of the selected lower term lies at or under the lower bound of the full covariates and the mean of the selected upper term at or over the upper bound, so the pair of means is a valid pair of bounds. Because the design arm is independent of the covariates, each mean is a sum over the design arms of the mean of a score: the coefficient of the selected term at the observed cell of the person. The estimates are sums of sample means with standard errors in closed form.

The module covers three maps:

- one pair of terms for all persons: the bounds without covariates (`stratum_term_bounds` with one stratum);
- one pair of terms per stratum, selected from the stratum proportions of the persons outside the fold (`stratum_term_bounds`);
- one pair of terms per person, the pair binding at a fitted distribution from a relevance model fitted without the fold of the person (`unit_term_bounds`, the dual bounds of Ji, Lei and Spector, 2023, for a design with a free-choice arm).

Every function returns a `TermBounds` object: the estimates `lower` and `upper` with the standard errors, the intersection of the fold intervals (`ci_lower`, `ci_upper`), the pooled interval (`pooled_ci_lower`, `pooled_ci_upper`) and the estimates of the folds. With `adjust=True`, the default, fitted means of the scores lower the variance of the estimates and leave the target unchanged.

**Example 19. Three selection maps.**

```python
import numpy as np

from ibstrata.selection import crossfit_fitted, stratum_term_bounds, unit_term_bounds
from ibstrata.simulate import make_regime_dgp, purity_compositions
from ibstrata.strata import DistributionEncoder
from ibstrata.stratify import LogisticRelevance, crossfit, fold_labels

dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                      type_probs=purity_compositions(3, 0.85), seed=3)
data, regime = dgp.sample(1500, np.random.default_rng(0))
print("truth:", round(dgp.truth()["PNS"], 4))


def show(name, bounds):
    print(f"{name:20s} [{bounds.lower:.3f}, {bounds.upper:.3f}] "
          f"standard errors ({bounds.se_lower:.3f}, {bounds.se_upper:.3f}) "
          f"interval [{bounds.ci_lower:.3f}, {bounds.ci_upper:.3f}]")


# One pair of terms for all persons: one stratum.
fold_of = fold_labels(data, 2, seed=0)
show("one pair of terms", stratum_term_bounds(data, np.ones((data.n, 1)), fold_of))

# One pair of terms per stratum of a cross-fitted encoder.
encoder = DistributionEncoder(k=3, rule="kmeans", seed=1)
cross_fit, fold_of = crossfit(data, encoder, folds=2, seed=0)
memberships = cross_fit.memberships(data, fold_of)
training = cross_fit.training_memberships(data, fold_of)
show("terms per stratum", stratum_term_bounds(data, memberships, fold_of, training))

# One pair of terms per person at a cross-fitted distribution.
fitted, fold_of = crossfit_fitted(data, lambda: LogisticRelevance(10.0), folds=2, seed=0)
show("terms per person", unit_term_bounds(data, fitted, fold_of))
show("without adjustment", unit_term_bounds(data, fitted, fold_of, adjust=False))
```

Output:

```text
truth: 0.3233
one pair of terms    [0.269, 0.570] standard errors (0.030, 0.022) interval [0.225, 0.608]
terms per stratum    [0.274, 0.476] standard errors (0.027, 0.023) interval [0.226, 0.526]
terms per person     [0.265, 0.480] standard errors (0.026, 0.022) interval [0.231, 0.489]
without adjustment   [0.241, 0.470] standard errors (0.034, 0.030) interval [0.164, 0.508]
```

`crossfit`, `crossfit_fitted` and `fold_labels` draw the same folds for the same seed. `stratum_term_bounds` and `unit_term_bounds` are compositions of smaller functions: `fitted_terms` selects the binding terms at fitted distributions, `term_scores` and `stratum_scores` compute the scores, `term_fits` the fitted means of the scores, and `score_bounds` the estimates and intervals from any scores.

**Example 20. Scores, fitted means and `score_bounds`.**

```python
import numpy as np

from ibstrata.selection import (
    crossfit_fitted,
    fitted_terms,
    score_bounds,
    stratum_scores,
    term_fits,
    term_scores,
)
from ibstrata.simulate import make_regime_dgp, purity_compositions
from ibstrata.stratify import LogisticRelevance

dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                      type_probs=purity_compositions(3, 0.85), seed=3)
data, regime = dgp.sample(1500, np.random.default_rng(0))
fitted, fold_of = crossfit_fitted(data, lambda: LogisticRelevance(10.0), folds=2, seed=0)

# Terms per person: binding terms at the fitted distributions, scores and fitted means.
lower_term, upper_term = fitted_terms(fitted, data.pi)
print("persons per lower term:", np.bincount(lower_term, minlength=4))
print("persons per upper term:", np.bincount(upper_term, minlength=4))
lower_score, upper_score = term_scores(data, lower_term, upper_term)
lower_fit, upper_fit = term_fits(fitted, lower_term, upper_term, data.pi)
adjusted = score_bounds(data, lower_score, upper_score, fold_of,
                        lower_fit=lower_fit, upper_fit=upper_fit)
plain = score_bounds(data, lower_score, upper_score, fold_of)
print("adjusted estimate:", round(adjusted.lower, 4), round(adjusted.upper, 4))
print("plain estimate:   ", round(plain.lower, 4), round(plain.upper, 4))

# Without adjustment the estimate is the sum over the design arms of the mean score.
by_hand = sum(lower_score[data.arm == s].mean() for s in range(3))
print("plain lower estimate by hand:", round(by_hand, 4))

# One pair of terms for all persons, from the scores of one stratum.
one = np.ones((data.n, 1))
h_lo, h_hi, m_lo, m_hi = stratum_scores(data, one, fold_of, fits=True)
bounds = score_bounds(data, h_lo, h_hi, fold_of, lower_fit=m_lo, upper_fit=m_hi)
print("one pair of terms:", round(bounds.lower, 4), round(bounds.upper, 4))
```

Output:

```text
persons per lower term: [132 836 285 247]
persons per upper term: [449 456 404 191]
adjusted estimate: 0.2653 0.48
plain estimate:    0.2414 0.4699
plain lower estimate by hand: 0.2414
one pair of terms: 0.2694 0.5703
```

`fold_scores` computes the scores of maps which differ between the folds. Each fold takes a map fitted without the persons of the fold, in one of three forms: `None` for one pair of terms, `("strata", encoder)` for one pair per stratum and `("person", model)` for one pair per person. The family and the size of the map are free to differ from fold to fold.

**Example 21. Different maps in different folds.**

```python
import numpy as np

from ibstrata.selection import fold_scores, score_bounds
from ibstrata.simulate import make_regime_dgp, purity_compositions
from ibstrata.strata import DistributionEncoder
from ibstrata.stratify import LogisticRelevance, fold_labels

dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                      type_probs=purity_compositions(3, 0.85), seed=3)
data, regime = dgp.sample(1500, np.random.default_rng(0))
fold_of = fold_labels(data, 2, seed=0)

# Fold 0 takes strata, fold 1 terms per person; each map is fitted outside the fold.
outside_0 = data.subset(np.flatnonzero(fold_of != 0))
outside_1 = data.subset(np.flatnonzero(fold_of != 1))
maps = [
    ("strata", DistributionEncoder(k=3, rule="kmeans", seed=1).fit(outside_0)),
    ("person", LogisticRelevance(10.0).fit(outside_1)),
]
lower_score, upper_score, lower_fit, upper_fit = fold_scores(data, fold_of, maps)
bounds = score_bounds(data, lower_score, upper_score, fold_of,
                      lower_fit=lower_fit, upper_fit=upper_fit)
print("mixed maps:", round(bounds.lower, 4), round(bounds.upper, 4))
print("intersection of the fold intervals:",
      (round(bounds.ci_lower, 4), round(bounds.ci_upper, 4)))
print("fold estimates, lower:", np.round(bounds.fold_lower, 4),
      "upper:", np.round(bounds.fold_upper, 4))

# One pair of terms in both folds.
scores = fold_scores(data, fold_of, [None, None])
bounds = score_bounds(data, scores[0], scores[1], fold_of,
                      lower_fit=scores[2], upper_fit=scores[3])
print("one pair of terms:", round(bounds.lower, 4), round(bounds.upper, 4))
```

Output:

```text
mixed maps: 0.2739 0.4924
intersection of the fold intervals: (0.2307, 0.5259)
fold estimates, lower: [0.2492 0.2987] upper: [0.4569 0.5279]
one pair of terms: 0.2694 0.5703
```

`map_bounds` evaluates a fitted map at given distributions. With the exact distributions of a simulated population at the covariates of a large evaluation sample, the result is the population value of the bounds of the map: the target of the estimate in the fold the map serves. `fitted_average_bounds` averages the bounds evaluated at fitted distributions and returns an `AverageBounds` object. At exact distributions the averages equal the bounds of the full covariates. At fitted distributions the averages carry the error of the fit: noise moves the lower average upward and the upper average downward, and a fit shrunk toward the pooled distribution moves the averages the other way. The estimate carries no guarantee of validity and serves as a comparison: in Example 22 the lower average at the fitted distributions lies over the PNS of the population.

**Example 22. The population value of a selection map.**

```python
import numpy as np

from ibstrata.patterns import term_values
from ibstrata.selection import fitted_average_bounds, map_bounds
from ibstrata.simulate import make_regime_dgp, purity_compositions
from ibstrata.strata import DistributionEncoder
from ibstrata.stratify import LogisticRelevance

dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                      type_probs=purity_compositions(3, 0.85), seed=3)
train, _ = dgp.sample(1500, np.random.default_rng(0))
new, _ = dgp.sample(20000, np.random.default_rng(1))
exact = dgp.exact_relevance(new.features)  # exact distributions at the new covariates

lower, upper = term_values(exact, new.pi)
print(f"bounds of the full covariates: {lower.max(axis=1).mean():.4f} "
      f"{upper.min(axis=1).mean():.4f}")

encoder = DistributionEncoder(k=3, rule="kmeans", seed=1).fit(train)
model = LogisticRelevance(10.0).fit(train)
maps = {"one pair of terms": None, "terms per stratum": ("strata", encoder),
        "terms per person": ("person", model)}
for name, fold_map in maps.items():
    low, high = map_bounds(train, fold_map, new, exact)
    print(f"{name}: {low:.4f} {high:.4f}")

# The average of the bounds at fitted distributions carries no guarantee of validity.
at_exact = fitted_average_bounds(exact, new.pi)
at_fitted = fitted_average_bounds(model.predict(new), new.pi)
print(f"average at exact distributions:  {at_exact.lower:.4f} {at_exact.upper:.4f}")
print(f"average at fitted distributions: {at_fitted.lower:.4f} {at_fitted.upper:.4f}")
print("truth:", round(dgp.truth()["PNS"], 4))
```

Output:

```text
bounds of the full covariates: 0.2915 0.4356
one pair of terms: 0.2901 0.5444
terms per stratum: 0.2901 0.4503
terms per person: 0.2740 0.4617
average at exact distributions:  0.2915 0.4356
average at fitted distributions: 0.3238 0.4358
truth: 0.3233
```

## 9. Choices inside the fitting sample

Every map fixed without the persons of a fold gives valid bounds on the fold. The relevance model, the penalty, the number of strata or classes and the family of the map can therefore be chosen from the persons outside the fold, by any rule. `ibstrata.choice` and `ibstrata.strata` offer two criteria, both measured on one inner split of the fitting persons (`inner_split`: label 0 for the half candidates are fitted on, label 1 for the half candidates are judged on):

- the predictive fit of a relevance model: the mean log probability of the observed cells of the persons of the second half (`log_probability`, `tune_model`, `TunedRelevance`);
- the gain in the width of the bounds against one pair of terms for all persons, with a standard error (`strata_gains` for encoders, `person_gains` for relevance models, `map_gains` for maps already fitted), read by `choose_strata` and `choose_family`.

The gain estimates the width of the bounds of a map and leaves the sampling error of the selected map aside: a map with narrower bounds can come with a longer interval.

**Example 23. Predictive fit and tuned relevance models.**

```python
import numpy as np

from ibstrata.choice import TunedRelevance, inner_split, log_probability, tune_model
from ibstrata.latent import LatentClassRelevance
from ibstrata.selection import crossfit_fitted, unit_term_bounds
from ibstrata.simulate import make_regime_dgp, purity_compositions
from ibstrata.stratify import LogisticRelevance

dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                      type_probs=purity_compositions(3, 0.85), seed=3)
data, regime = dgp.sample(1500, np.random.default_rng(0))

# The inner split: label 0 for fitting, label 1 for judging.
inner = inner_split(data, seed=0)
fit_part = data.subset(np.flatnonzero(inner == 0))
judged = np.flatnonzero(inner == 1)
print("sizes of the two halves:", np.bincount(inner))

# Predictive fit of one model on the second half.
model = LogisticRelevance(10.0).fit(fit_part)
print("predictive fit:", round(log_probability(model, data, judged), 4))

# The penalty of the logistic model chosen by the predictive fit.
penalties = {p: (lambda p=p: LogisticRelevance(p)) for p in (0.1, 1.0, 10.0, 100.0)}
best, scores = tune_model(data, penalties, seed=0)
print("best penalty:", best, {key: round(value, 4) for key, value in scores.items()})

# A relevance model making the choice inside fit: here the number of latent classes.
classes = {k: (lambda k=k: LatentClassRelevance(k=k, penalty=10.0)) for k in (2, 3)}
tuned = TunedRelevance(classes, seed=0).fit(data)
print("chosen number of classes:", tuned.key_,
      {key: round(value, 4) for key, value in tuned.scores_.items()})
print("fitted distributions:", tuned.predict(data).shape,
      "memberships:", tuned.memberships(data).shape)

# Cross-fitted: every fold model makes the choice on the persons outside the fold.
fitted, fold_of = crossfit_fitted(data, lambda: TunedRelevance(classes, seed=0),
                                  folds=2, seed=0)
bounds = unit_term_bounds(data, fitted, fold_of)
print("estimate:", round(bounds.lower, 4), round(bounds.upper, 4))
print("intersection of the fold intervals:",
      (round(bounds.ci_lower, 4), round(bounds.ci_upper, 4)))
```

Output:

```text
sizes of the two halves: [751 749]
predictive fit: -0.7605
best penalty: 100.0 {0.1: -0.8106, 1.0: -0.8025, 10.0: -0.7605, 100.0: -0.7406}
chosen number of classes: 3 {2: -0.7889, 3: -0.7188}
fitted distributions: (1500, 8) memberships: (1500, 3)
estimate: 0.2712 0.4436
intersection of the fold intervals: (0.2382, 0.4682)
```

**Example 24. Gains in width, the number of strata and the family of the map.**

```python
import numpy as np

from ibstrata.choice import choose_family, inner_split, map_gains, person_gains
from ibstrata.latent import LatentClassRelevance
from ibstrata.simulate import make_regime_dgp, purity_compositions
from ibstrata.strata import DistributionEncoder, choose_strata, strata_gains
from ibstrata.stratify import LogisticRelevance

dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                      type_probs=purity_compositions(3, 0.85), seed=3)
data, regime = dgp.sample(6000, np.random.default_rng(0))


def make_encoder(k):
    return DistributionEncoder(k=k, rule="kmeans", seed=1)


def rounded(gains):
    return {key: (round(gain, 4), round(error, 4)) for key, (gain, error) in gains.items()}


# Gains of strata and of terms per person; both functions fit the candidates themselves.
cluster_gains = strata_gains(data, make_encoder, k_values=(2, 3, 4), seed=0)
print("clusters:", rounded(cluster_gains))
print("number of clusters:", choose_strata(cluster_gains))
models = {"logistic": lambda: LogisticRelevance(10.0),
          "three classes": lambda: LatentClassRelevance(k=3, penalty=10.0)}
print("terms per person:", rounded(person_gains(data, models, seed=0)))

# Gains of maps already fitted on the first half of one inner split.
inner = inner_split(data, seed=0)
fit_part = data.subset(np.flatnonzero(inner == 0))
maps = {("clusters", k): ("strata", make_encoder(k).fit(fit_part)) for k in (2, 3, 4)}
for k in (2, 3):
    model = LatentClassRelevance(k=k, penalty=10.0).fit(fit_part)
    maps[("classes", k)] = ("person", model)
maps["one pair"] = None
gains = map_gains(data, inner, maps)
for key, (gain, standard_error) in gains.items():
    print(key, "gain:", round(gain, 4), "standard error:", round(standard_error, 4))

# The family with the largest gain at the number chosen within the family.
by_family = {"clusters": {k: gains[("clusters", k)] for k in (2, 3, 4)},
             "classes": {k: gains[("classes", k)] for k in (2, 3)}}
family, numbers = choose_family(by_family)
print("family:", family, "numbers:", numbers)
```

Output:

```text
clusters: {2: (0.0945, 0.0235), 3: (0.117, 0.0175), 4: (0.0948, 0.0237)}
number of clusters: 3
terms per person: {'logistic': (0.1104, 0.0267), 'three classes': (0.1222, 0.0235)}
('clusters', 2) gain: 0.0945 standard error: 0.0235
('clusters', 3) gain: 0.117 standard error: 0.0175
('clusters', 4) gain: 0.0948 standard error: 0.0237
('classes', 2) gain: 0.0777 standard error: 0.0223
('classes', 3) gain: 0.1222 standard error: 0.0235
one pair gain: 0.0 standard error: 0.0
family: classes numbers: {'clusters': 3, 'classes': 3}
```

Example 25 puts the pieces together: within every fold the family and the size of the map are chosen on the persons outside the fold, the chosen map is fitted on all persons outside the fold, and `fold_scores` with `score_bounds` gives the estimate and the interval.

**Example 25. A cross-fitted estimate with the choice inside every fold.**

```python
import numpy as np

from ibstrata.choice import choose_family, inner_split, map_gains
from ibstrata.latent import LatentClassRelevance
from ibstrata.selection import fold_scores, score_bounds
from ibstrata.simulate import make_regime_dgp, purity_compositions
from ibstrata.strata import DistributionEncoder
from ibstrata.stratify import LogisticRelevance, fold_labels

dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                      type_probs=purity_compositions(3, 0.85), seed=3)
data, regime = dgp.sample(6000, np.random.default_rng(0))
fold_of = fold_labels(data, 2, seed=0)


def cluster_encoder(k):
    return DistributionEncoder(k=k, rule="kmeans", seed=1,
                               make_model=lambda: LogisticRelevance(10.0))


def choose_map(train, seed):
    """Selection map chosen and fitted on the persons of train alone."""
    inner = inner_split(train, seed)
    fit_part = train.subset(np.flatnonzero(inner == 0))
    logistic = LogisticRelevance(10.0).fit(fit_part)  # one fit serves the three encoders
    maps = {}
    for k in (2, 3, 4):
        maps[("clusters", k)] = ("strata", cluster_encoder(k).fit(fit_part, model=logistic))
    for k in (2, 3):
        maps[("classes", k)] = ("person", LatentClassRelevance(k=k, penalty=10.0).fit(fit_part))
    gains = map_gains(train, inner, maps)
    by_family = {"clusters": {k: gains[("clusters", k)] for k in (2, 3, 4)},
                 "classes": {k: gains[("classes", k)] for k in (2, 3)}}
    family, numbers = choose_family(by_family)
    if family is None:
        return None, "one pair of terms"
    k = numbers[family]
    if family == "clusters":
        return ("strata", cluster_encoder(k).fit(train)), f"{k} clusters"
    model = LatentClassRelevance(k=k, penalty=10.0).fit(train)
    return ("person", model), f"terms per person at {k} classes"


maps = []
for fold in (0, 1):
    train = data.subset(np.flatnonzero(fold_of != fold))
    fold_map, description = choose_map(train, seed=fold)
    print(f"fold {fold}: {description}")
    maps.append(fold_map)

lower_score, upper_score, lower_fit, upper_fit = fold_scores(data, fold_of, maps)
bounds = score_bounds(data, lower_score, upper_score, fold_of,
                      lower_fit=lower_fit, upper_fit=upper_fit)
print("truth:", round(dgp.truth()["PNS"], 4))
print("estimate:", round(bounds.lower, 4), round(bounds.upper, 4))
print("intersection of the fold intervals:",
      (round(bounds.ci_lower, 4), round(bounds.ci_upper, 4)))
```

Output:

```text
fold 0: terms per person at 2 classes
fold 1: 2 clusters
truth: 0.3233
estimate: 0.3131 0.4544
intersection of the fold intervals: (0.2871, 0.4714)
```

## 10. Intervals

An estimate of bounds comes with several intervals. The intervals differ in the target (the parameter or the whole identified set), in the persons used and in the statement about the level.

| Interval | Where | Statement |
|---|---|---|
| Intersection of the fold intervals | `ci_lower`, `ci_upper` of `TermBounds` and `SelectedBounds`; `SelectedBounds.fold_interval` | Each fold interval is an interval of Imbens and Manski (2004) at the level `1 - (1 - level) / folds`, given the persons outside the fold. The intersection covers the parameter with probability at least `level` whatever the dependence between the folds. `ci_lower > ci_upper` marks an empty intersection. |
| Pooled interval | `pooled_ci_lower`, `pooled_ci_upper` of `TermBounds`; `avg_ci_lower`, `avg_ci_upper` of `SelectedBounds` | Interval of Imbens and Manski on the estimates of all persons, with standard errors treating the folds as independent. |
| Whole-sample simultaneous interval | `simultaneous_interval`, returning a `SimultaneousInterval` | Bounds without covariates from all persons, with one critical value for all terms of a bound. In large samples the interval covers a parameter at one end of the identified set with probability at least `level`, with close or tied terms included. |
| Combined interval | `intersect` | The intersection of two intervals at the level `1 - alpha / 2` covers the parameter with probability at least `1 - alpha` whatever the dependence of the two intervals: for example the interval of a selection map and the whole-sample interval. |
| Normal interval for the identified set | `normal_interval` | Two one-sided normal bounds, each at the level `1 - (1 - level) / 2`. |
| Selection among candidates | `candidate_bounds`, returning a `CandidateBounds` | The largest lower and the smallest upper confidence bound of several candidate selections, with one critical value per side; covers the identified set with probability at least `level` in large samples under the conditions of Ji, Lei and Spector (2023). |
| Bounds per label | `label_bounds`, returning a list of `LabelBounds` | One interval per label; with `joint=True` the intervals hold the level for all labels at once by the Bonferroni inequality. |
| Percentile bootstrap per stratum | `selected_stratum_bounds`, returning a list of `StratumBounds` | Percentile interval of each endpoint of the bounds of a stratum, without a coverage statement in the source. |

**Example 26. The intervals of one estimate and the combined interval.**

```python
import numpy as np

from ibstrata.latent import LatentClassRelevance
from ibstrata.selection import (
    crossfit_fitted,
    intersect,
    normal_interval,
    simultaneous_interval,
    unit_term_bounds,
)
from ibstrata.simulate import make_regime_dgp, purity_compositions


def rounded(values):
    return tuple(round(float(value), 4) for value in values)


dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                      type_probs=purity_compositions(3, 0.85), seed=3)
data, regime = dgp.sample(1500, np.random.default_rng(0))
print("truth:", round(dgp.truth()["PNS"], 4))

fitted, fold_of = crossfit_fitted(data, lambda: LatentClassRelevance(k=3, penalty=10.0),
                                  folds=2, seed=0)
person = unit_term_bounds(data, fitted, fold_of, level=0.95)
print("estimate:", rounded((person.lower, person.upper)))
print("intersection of the fold intervals:", rounded((person.ci_lower, person.ci_upper)))
print("pooled interval:", rounded((person.pooled_ci_lower, person.pooled_ci_upper)))
normal = normal_interval(person.lower, person.upper, person.se_lower, person.se_upper, 0.95)
print("normal interval for the identified set:", rounded(normal))

# The whole-sample interval of the bounds without covariates.
whole = simultaneous_interval(data, level=0.95, draws=4000, seed=0)
print("bounds without covariates:", rounded((whole.lower, whole.upper)))
print("simultaneous interval:", rounded((whole.ci_lower, whole.ci_upper)))

# The combined interval at the level 0.95: both parts at the level 0.975.
person_part = unit_term_bounds(data, fitted, fold_of, level=0.975)
whole_part = simultaneous_interval(data, level=0.975, seed=0)
combined = intersect((person_part.ci_lower, person_part.ci_upper),
                     (whole_part.ci_lower, whole_part.ci_upper))
print("combined interval:", rounded(combined))
```

Output:

```text
truth: 0.3233
estimate: (0.2712, 0.4436)
intersection of the fold intervals: (0.2382, 0.4682)
pooled interval: (0.2275, 0.4785)
normal interval for the identified set: (0.2191, 0.4851)
bounds without covariates: (0.2695, 0.5703)
simultaneous interval: (0.2059, 0.6183)
combined interval: (0.2277, 0.4763)
```

**Example 27. Selection among candidates and bounds per label.**

```python
import numpy as np

from ibstrata.selection import (
    candidate_bounds,
    crossfit_fitted,
    fitted_terms,
    label_bounds,
    stratum_scores,
    term_scores,
)
from ibstrata.simulate import make_regime_dgp, purity_compositions
from ibstrata.strata import DistributionEncoder
from ibstrata.stratify import LogisticRelevance, crossfit

dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                      type_probs=purity_compositions(3, 0.85), seed=3)
data, regime = dgp.sample(1500, np.random.default_rng(0))

encoder = DistributionEncoder(k=3, rule="kmeans", seed=1)
cross_fit, fold_of = crossfit(data, encoder, folds=2, seed=0)
memberships = cross_fit.memberships(data, fold_of)
training = cross_fit.training_memberships(data, fold_of)
fitted, _ = crossfit_fitted(data, lambda: LogisticRelevance(10.0), folds=2, seed=0)

# Three candidates: one pair of terms, terms per stratum, terms per person.
one_pair = stratum_scores(data, np.ones((data.n, 1)), fold_of)
per_stratum = stratum_scores(data, memberships, fold_of, training)
per_person = term_scores(data, *fitted_terms(fitted, data.pi))
result = candidate_bounds(data, [one_pair, per_stratum, per_person], level=0.95, seed=0)
print("lower estimates:", np.round(result.lower, 3))
print("upper estimates:", np.round(result.upper, 3))
print("confidence bounds:", (round(result.ci_lower, 4), round(result.ci_upper, 4)))
print("candidates giving the bounds:", result.chosen_lower, result.chosen_upper)

# Bounds for the persons of every stratum, with a joint level over the strata.
labels = memberships.argmax(axis=1)
for item in label_bounds(data, labels, fold_of, per_stratum[0], per_stratum[1], level=0.95):
    print(f"stratum {item.label}: share {item.share:.2f} "
          f"bounds [{item.lower:.3f}, {item.upper:.3f}] "
          f"interval [{item.ci_lower:.3f}, {item.ci_upper:.3f}]")
```

Output:

```text
lower estimates: [0.269 0.25  0.241]
upper estimates: [0.57  0.499 0.47 ]
confidence bounds: (0.1985, 0.5407)
candidates giving the bounds: 0 2
stratum 0: share 0.38 bounds [0.622, 0.813] interval [0.537, 0.894]
stratum 1: share 0.28 bounds [0.130, 0.288] interval [0.024, 0.371]
stratum 2: share 0.34 bounds [0.022, 0.264] interval [0.000, 0.331]
```

`selected_term_bounds` estimates the same stratified target as `stratum_term_bounds` from stratum proportions, with bootstrap standard errors, and covers PN and PS (section 11). `selected_stratum_bounds` reports the bounds of every stratum.

**Example 28. The proportion form: `selected_term_bounds` and `selected_stratum_bounds`.**

```python
import numpy as np

from ibstrata.simulate import make_regime_dgp, purity_compositions
from ibstrata.strata import DistributionEncoder
from ibstrata.stratify import crossfit, selected_stratum_bounds, selected_term_bounds


def rounded(values):
    return tuple(round(float(value), 4) for value in values)


dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                      type_probs=purity_compositions(3, 0.85), seed=3)
data, regime = dgp.sample(1500, np.random.default_rng(0))

encoder = DistributionEncoder(k=3, rule="kmeans", seed=1)
cross_fit, fold_of = crossfit(data, encoder, folds=2, seed=0)
memberships = cross_fit.memberships(data, fold_of)
training = cross_fit.training_memberships(data, fold_of)

estimate = selected_term_bounds(data, memberships, fold_of, training, boot=200, seed=0,
                                level=0.95)
print("estimate:", rounded((estimate.lower, estimate.upper)))
print("fold bounds:", rounded(estimate.fold_lower), rounded(estimate.fold_upper))
print("intersection of the fold intervals:", rounded((estimate.ci_lower, estimate.ci_upper)))
print("interval on the averages:", rounded((estimate.avg_ci_lower, estimate.avg_ci_upper)))
print("intersection at the level 0.90:", rounded(estimate.fold_interval(0.90)))

for stratum in selected_stratum_bounds(data, memberships, fold_of, training, boot=200, seed=0):
    print(f"labels {stratum.labels} share {stratum.share:.2f} "
          f"bounds [{stratum.lower:.3f}, {stratum.upper:.3f}] "
          f"terms {stratum.terms_lower} {stratum.terms_upper}")
    print("  percentile intervals:", np.round(stratum.boot_lower, 3),
          np.round(stratum.boot_upper, 3))
```

Output:

```text
estimate: (0.2781, 0.4771)
fold bounds: (0.2547, 0.3015) (0.4648, 0.4894)
intersection of the fold intervals: (0.2276, 0.5298)
interval on the averages: (0.234, 0.5125)
intersection at the level 0.90: (0.2395, 0.5193)
labels [0] share 0.38 bounds [0.622, 0.813] terms [1, 1] [3, 1]
  percentile intervals: [0.534 0.694] [0.743 0.873]
labels [1] share 0.28 bounds [0.130, 0.288] terms [1, 1] [1, 1]
  percentile intervals: [0.033 0.225] [0.218 0.367]
labels [2] share 0.34 bounds [0.022, 0.264] terms [1, 2] [0, 0]
  percentile intervals: [-0.065  0.106] [0.21  0.329]
```

## 11. PN and PS

PN is `P(y'_{x'} | x, y)`: among persons who chose the treatment and showed the outcome, the probability of the other outcome under the other treatment. PS is `P(y_x | x', y')`: among persons who chose the other treatment and showed the other outcome, the probability of the outcome under the treatment. Both are ratios of a joint probability to the probability of an observed cell of the free-choice arm. The package bounds the numerator and divides by the probability of the conditioning cell:

- at given margins: the fields `pn`, `ps`, `pn_joint` and `ps_joint` of `tian_pearl`, and `lp_bounds` with the argument `given`;
- with strata: `stratified_tian_pearl` and `stratified_lp`, which average the bounds of the numerator and the probability of the conditioning cell over the strata;
- plug-in estimates: the fields `pn` and `ps` of `plain_bounds`, `stratified_from_memberships` and `honest_bounds`;
- terms selected out of fold, with intervals: `selected_term_bounds` with `quantity="pn"` or `quantity="ps"`; `bound_terms` lists the terms and the denominator.

The functions of `ibstrata.selection` estimate PNS.

**Example 29. Bounds and estimates of PN and PS.**

```python
import numpy as np

from ibstrata.bounds import Event, lp_bounds, tian_pearl
from ibstrata.simulate import make_regime_dgp, purity_compositions
from ibstrata.strata import DistributionEncoder
from ibstrata.stratify import (
    bound_terms,
    crossfit,
    plain_bounds,
    selected_term_bounds,
    stratified_from_memberships,
)

dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                      type_probs=purity_compositions(3, 0.85), seed=3)
data, regime = dgp.sample(1500, np.random.default_rng(0))
print("truth:", {name: round(value, 4) for name, value in dgp.truth().items()})
print("population PN without covariates:", dgp.marginal_bounds().pn)
print("population PN of the regimes:    ", dgp.oracle_bounds().pn)
print("population PS without covariates:", dgp.marginal_bounds().ps)
print("population PS of the regimes:    ", dgp.oracle_bounds().ps)

# Bounds at the sample margins: closed form and linear program.
margins = data.margins()
closed = tian_pearl(margins)
print("PN at the sample margins:", closed.pn)
print("                         ", lp_bounds(margins, Event(do={0: 0}), given=Event(x=1, y=1)))
print("PS at the sample margins:", closed.ps)
print("                         ", lp_bounds(margins, Event(do={1: 1}), given=Event(x=0, y=0)))

# Plug-in estimates without strata and with cross-fitted strata. The plug-in functions add
# the pseudo-count alpha = 0.5 to every cell; Design.margins adds no pseudo-count by default.
encoder = DistributionEncoder(k=3, rule="kmeans", seed=1)
cross_fit, fold_of = crossfit(data, encoder, folds=2, seed=0)
memberships = cross_fit.memberships(data, fold_of)
training = cross_fit.training_memberships(data, fold_of)
plug_in, _, _ = stratified_from_memberships(data, memberships)
for name in ("pn", "ps"):
    print(f"{name.upper()} plug-in without strata:", getattr(plain_bounds(data), name))
    print(f"{name.upper()} plug-in with strata:   ", getattr(plug_in, name))

# Terms selected out of fold, with the intersection of the fold intervals.
for quantity in ("pn", "ps"):
    lower_terms, upper_terms, denominator = bound_terms(quantity)
    print(quantity, "terms:", lower_terms.shape, upper_terms.shape,
          "conditioning cell:", int(denominator.argmax()))
    estimate = selected_term_bounds(data, memberships, fold_of, training, boot=200, seed=0,
                                    quantity=quantity)
    print("  estimate:", round(estimate.lower, 4), round(estimate.upper, 4))
    print("  interval:", (round(estimate.ci_lower, 4), round(estimate.ci_upper, 4)))
```

Output:

```text
truth: {'PNS': 0.3233, 'PN': 0.6782, 'PS': 0.4409}
population PN without covariates: Bounds([0.6534, 1.0000], method='Tian-Pearl')
population PN of the regimes:     Bounds([0.6534, 0.7647], method='stratified Tian-Pearl')
population PS without covariates: Bounds([0.3338, 1.0000], method='Tian-Pearl')
population PS of the regimes:     Bounds([0.3471, 0.5911], method='stratified Tian-Pearl')
PN at the sample margins: Bounds([0.5642, 1.0000], method='Tian-Pearl')
                          Bounds([0.5642, 1.0000], method='exact LP')
PS at the sample margins: Bounds([0.3316, 1.0000], method='Tian-Pearl')
                          Bounds([0.3316, 1.0000], method='exact LP')
PN plug-in without strata: Bounds([0.5635, 1.0000], method='stratified Tian-Pearl')
PN plug-in with strata:    Bounds([0.5495, 0.8419], method='stratified Tian-Pearl')
PS plug-in without strata: Bounds([0.3312, 1.0000], method='stratified Tian-Pearl')
PS plug-in with strata:    Bounds([0.4305, 0.7815], method='stratified Tian-Pearl')
pn terms: (2, 8) (2, 8) conditioning cell: 7
  estimate: 0.5462 0.843
  interval: (0.4119, 0.9505)
ps terms: (2, 8) (2, 8) conditioning cell: 4
  estimate: 0.383 0.828
  interval: (0.1445, 1.0)
```

## 12. Weights for design arms depending on covariates

The estimates assume allocation probabilities independent of the covariates. Some designs allocate with probabilities depending on covariates, for example a larger free-choice arm in one group. Given the covariates, the design arm stays independent of the choice and of the potential outcomes, so the estimates stay valid with every person weighted by the inverse of the probability of the design arm of the person given the covariates. The argument `weights` of `stratum_scores`, `score_bounds`, `stratum_term_bounds`, `unit_term_bounds`, `fold_scores`, `candidate_bounds`, `strata_gains`, `person_gains` and `map_gains` takes the weights; the functions scale the weights to mean one within every design arm. `map_bounds` takes weights of the fitting persons.

`CovariateArmDGP` simulates the situation, and `arm_probabilities` returns the allocation probabilities of every person. In a real design the probabilities are known from the allocation rule.

**Example 30. Weighted and unweighted estimates.**

```python
import numpy as np

from ibstrata.selection import stratum_term_bounds, unit_term_bounds
from ibstrata.simulate import make_regime_dgp, purity_compositions, with_covariate_arms
from ibstrata.stratify import fold_labels

base = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                       type_probs=purity_compositions(3, 0.85), seed=5)
dgp = with_covariate_arms(base, columns=[0, 1, 2], strength=0.8, seed=3)
data, regime = dgp.sample(50000, np.random.default_rng(10))
fold_of = fold_labels(data, 2, seed=10)

# Probability of the design arm of every person given the covariates.
arm_probabilities = dgp.arm_probabilities(data.features)
weights = 1.0 / arm_probabilities[np.arange(data.n), data.arm]
print("shares of the arms:", (np.bincount(data.arm) / data.n).round(3))

one = np.ones((data.n, 1))
weighted = stratum_term_bounds(data, one, fold_of, weights=weights)
unweighted = stratum_term_bounds(data, one, fold_of)
print("population bounds without covariates:", base.marginal_bounds().pns)
print("with weights:   ", round(weighted.lower, 4), round(weighted.upper, 4))
print("without weights:", round(unweighted.lower, 4), round(unweighted.upper, 4))

# Terms per person at the exact distributions, weighted in the same way.
person = unit_term_bounds(data, dgp.exact_relevance(data.features), fold_of, weights=weights)
print("terms per person, with weights:", round(person.lower, 4), round(person.upper, 4))
print("truth:", round(base.truth()["PNS"], 4))
```

Output:

```text
shares of the arms: [0.411 0.259 0.33 ]
population bounds without covariates: Bounds([0.2933, 0.5466], method='Tian-Pearl')
with weights:    0.2998 0.5498
without weights: 0.3155 0.4937
terms per person, with weights: 0.2902 0.442
truth: 0.3233
```

In the output of Example 30 the weighted estimates of the bounds without covariates lie within 0.007 of the population bounds, and the unweighted estimate of the upper bound lies 0.053 under the population bound.

## 13. Binding patterns and information measures

The binding pattern of a distribution over the arm-augmented outcome is the pair of the binding lower term and the binding upper term of the PNS bounds. A stratifier loses width against the full covariates exactly in the strata mixing several binding patterns. `ibstrata.patterns` computes the patterns and the loss at given distributions, one row per person or per value of the covariates:

- `term_values`, `binding_pattern` and `margin`: the values of the terms, the binding pair and the distance to a change of the pattern;
- `stratified_width` and `width_lost`: the bounds of a stratifier and the width lost against the full covariates;
- `pattern_cells`, `pattern_loss`, `pattern_error`: the refinement of a stratifier by the pattern, the same loss computed from the patterns, and the error of predicting the pattern from the stratum;
- `pattern_information` and `covariate_information`: the informations `I(B; V | T)` and `I(C; V | T)` in nats; `width_loss_certificate` in `ibstrata.bounds.arms` turns `I(C; V | T)` into an upper bound on the width lost (Theorem 1 of the method), with the constant of `tightness_constant`.

With the exact distributions of a simulated population the quantities are population values; with fitted distributions the same functions give plug-in values.

**Example 31. Binding patterns and the width lost by a stratifier.**

```python
import numpy as np

from ibstrata.bounds.arms import tightness_constant, width_loss_certificate
from ibstrata.patterns import (
    binding_pattern,
    covariate_information,
    margin,
    pattern_cells,
    pattern_error,
    pattern_information,
    pattern_loss,
    stratified_width,
    term_values,
    width_lost,
)
from ibstrata.simulate import make_regime_dgp, purity_compositions


def show(value):
    return round(float(value), 4) + 0.0  # the sum prints a rounded negative zero as 0.0


dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                      type_probs=purity_compositions(3, 0.85), seed=3)
data, regime = dgp.sample(1500, np.random.default_rng(0))
q = dgp.exact_relevance(data.features)  # exact distribution at the covariates of every person
pi = data.pi

lower, upper = term_values(q, pi)
print("bounds of the full covariates:", show(lower.max(axis=1).mean()),
      show(upper.min(axis=1).mean()))
i_lower, i_upper = binding_pattern(q, pi)
codes = 4 * i_lower + i_upper
values, counts = np.unique(codes, return_counts=True)
print("patterns (4 * lower + upper):", values, "shares:", (counts / data.n).round(3))
print("three smallest margins:", np.sort(margin(q, pi))[:3].round(5))

stratifiers = {
    "one stratum": np.ones((data.n, 1)),
    "most probable regime": np.eye(3)[dgp.posterior(data.features).argmax(axis=1)],
    "binding patterns": np.eye(16)[codes],
}
print("constant of the certificate:", tightness_constant(pi))
for name, memberships in stratifiers.items():
    low, high = stratified_width(q, memberships, pi)
    information = covariate_information(q, memberships)
    print(name)
    print("  bounds:", show(low), show(high))
    print("  width lost:", show(width_lost(q, memberships, pi)),
          "from the patterns:", show(pattern_loss(q, memberships, pi)))
    print("  I(B; V | T):", show(pattern_information(q, memberships, pi)),
          "I(C; V | T):", show(information))
    print("  certificate:", show(width_loss_certificate(information, pi)),
          "pattern error:", show(pattern_error(q, memberships, pi)))

# The cells of the refinement of a stratifier by the binding pattern.
p_tb, t_idx, b_idx, q_tb = pattern_cells(q, stratifiers["most probable regime"], pi)
print("weights of the cells:", p_tb.round(3))
print("strata:", t_idx, "patterns:", b_idx, "mean distributions:", q_tb.shape)
```

Output:

```text
bounds of the full covariates: 0.2956 0.4405
patterns (4 * lower + upper): [4 5 8 9] shares: [0.185 0.549 0.24  0.026]
three smallest margins: [0.00026 0.00026 0.00026]
constant of the certificate: 6.0
one stratum
  bounds: 0.2941 0.5471
  width lost: 0.1081 from the patterns: 0.1081
  I(B; V | T): 0.1374 I(C; V | T): 0.2223
  certificate: 2.0005 pattern error: 0.4507
most probable regime
  bounds: 0.2943 0.4463
  width lost: 0.007 from the patterns: 0.007
  I(B; V | T): 0.0067 I(C; V | T): 0.0286
  certificate: 0.7169 pattern error: 0.2107
binding patterns
  bounds: 0.2956 0.4405
  width lost: 0.0 from the patterns: 0.0
  I(B; V | T): 0.0 I(C; V | T): 0.085
  certificate: 1.2368 pattern error: 0.0
weights of the cells: [0.294 0.026 0.09  0.255 0.095 0.24 ]
strata: [0 0 1 1 2 2] patterns: [5 9 4 5 4 8] mean distributions: (6, 8)
```

In the output of Example 31 one stratum loses 0.1081 of width, the strata of the most probable regime lose 0.0070, and the strata of the binding patterns lose no width. Every certificate lies over the width lost by the stratifier of the certificate.

`ibstrata.info` holds the information measures of discrete distributions in nats. For a stratifier formed from the covariates alone, the information between the covariates and the outcome splits into the part kept by the strata and the part lost: `I(C; V) = I(T; V) + I(C; V | T)`.

**Example 32. Entropy, divergence and mutual information.**

```python
import numpy as np

from ibstrata.info import (
    compression_information,
    conditional_mutual_information,
    entropy,
    kl,
    mutual_information,
    relevant_information,
)

p_c = np.array([0.5, 0.3, 0.2])  # three values of the covariates
q_c = np.array([[0.8, 0.2], [0.3, 0.7], [0.5, 0.5]])  # distribution of V for every value
encoder = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])  # memberships in two strata

print("H(C) in nats:", round(entropy(p_c), 4), "in bits:", round(entropy(p_c) / np.log(2), 4))
print("row entropies of q_c:", entropy(q_c, axis=1).round(4))
print("D(q_0 || q_1):", round(kl(q_c[0], q_c[1]), 4))

kept = relevant_information(p_c, q_c, encoder)
lost = conditional_mutual_information(p_c, q_c, encoder)
print("I(C; V):", round(mutual_information(p_c[:, None] * q_c), 4))
print("I(T; V):", round(kept, 4), "I(C; V | T):", round(lost, 4), "sum:", round(kept + lost, 4))
print("I(C; T):", round(compression_information(p_c, encoder), 4))
```

Output:

```text
H(C) in nats: 1.0297 in bits: 1.4855
row entropies of q_c: [0.5004 0.6109 0.6931]
D(q_0 || q_1): 0.5341
I(C; V): 0.1048
I(T; V): 0.0805 I(C; V | T): 0.0243 sum: 0.1048
I(C; T): 0.5344
```

## 14. The bottleneck algorithms

The encoders of section 7 call the algorithms of `ibstrata.ib` and `ibstrata.mib`. The algorithms are also available directly. `ibstrata.ib` works on items with a probability and a conditional distribution of the relevance variable each. `iterate` runs the self-consistent equations at a fixed `beta` and returns an `IBSolution`. `anneal` follows the solutions over an increasing schedule of `beta` and returns an `AnnealingPath`, which records the values of `beta` at which strata separate. `agglomerative` merges items greedily and returns an `AgglomerativeTree`. `deterministic` returns a hard solution, `encode` assigns new items to a fitted solution, and `kl_rows` gives the divergences between two sets of distributions.

**Example 33. The information bottleneck on planted strata.**

```python
import numpy as np

from ibstrata import ib


def compact(labels):
    return "".join(str(int(label)) for label in labels)


rng = np.random.default_rng(1)
centers = rng.dirichlet(np.full(6, 0.4), size=3)  # three planted strata over six cells
rows = [c + 0.02 * rng.dirichlet(np.ones(6)) for c in centers for _ in range(20)]
q = np.array(rows)
q /= q.sum(axis=1, keepdims=True)
p_c = np.full(q.shape[0], 1.0 / q.shape[0])

# Iteration at a fixed beta from a random encoder with four strata.
start = rng.dirichlet(np.ones(4), size=q.shape[0])
solution = ib.iterate(p_c, q, start, beta=5.0)
print("strata:", solution.k, "I(C; T):", round(solution.compression, 4),
      "I(T; V):", round(solution.relevance, 4))
print("Lagrangian:", round(solution.lagrangian, 4), "iterations:", solution.n_iter,
      "converged:", solution.converged)

# Deterministic annealing: the path of solutions and the bifurcations.
path = ib.anneal(p_c, q, betas=np.geomspace(0.5, 200, 40), k_max=6, seed=1)
print("bifurcations (beta, strata):",
      [(round(float(beta), 3), k) for beta, k in path.bifurcations()])
print("last row of the curve (beta, I(C; T), I(T; V), strata):", path.curve[-1].round(4))
three = path.at_k(3)
print("hard strata of the first solution with three strata:")
print(compact(three.hard()))
print("memberships of two items under the solution:")
print(ib.encode(three, q[:2]).round(3))
print("divergences of two items from the strata:")
print(ib.kl_rows(q[:2], three.decoder).round(3))

# Agglomerative bottleneck: hard partitions for every number of strata.
tree = ib.agglomerative(p_c, q)
print("partition into three strata:")
print(compact(tree.labels_by_k[3]))
print("I(T; V) for one to four strata:", [round(tree.relevance_by_k[k], 4) for k in (1, 2, 3, 4)])
print("last two merges:", [(a, b, round(loss, 4)) for a, b, loss in tree.merges[-2:]])

# Deterministic bottleneck: the best of ten starts.
runs = [ib.deterministic(p_c, q, k=3, beta=50.0, seed=seed) for seed in range(10)]
best = min(runs, key=lambda run: run.lagrangian)
print("hard strata of the deterministic bottleneck:")
print(compact(best.hard()))
```

Output:

```text
strata: 4 I(C; T): 1.0982 I(T; V): 0.7208
Lagrangian: -2.5061 iterations: 11 converged: True
bifurcations (beta, strata): [(1.466, 2), (1.709, 3)]
last row of the curve (beta, I(C; T), I(T; V), strata): [200.       1.0986   0.7209   3.    ]
hard strata of the first solution with three strata:
222222222222222222221111111111111111111100000000000000000000
memberships of two items under the solution:
[[0.002 0.011 0.986]
 [0.002 0.011 0.986]]
divergences of two items from the strata:
[[3.445 2.61  0.021]
 [3.453 2.611 0.022]]
partition into three strata:
000000000000000000001111111111111111111122222222222222222222
I(T; V) for one to four strata: [0.0, 0.4327, 0.7209, 0.7213]
last two merges: [(115, 116, 0.2882), (117, 114, 0.4327)]
hard strata of the deterministic bottleneck:
111111111111111111110000000000000000000022222222222222222222
```

`ibstrata.mib` holds the multivariate bottleneck. `GenericMIB` evaluates the general update rule on a full joint tensor, for small problems and for verification. `ReachPracticeBottleneck` implements the reach-practice specification on persons, with two nearest-neighbor smoothers from `knn_smoother`; every solution is an `RPRSolution`, and `ReachPracticeEncoder` (Example 17) wraps the class for designs.

**Example 34. The multivariate bottleneck.**

```python
import numpy as np

from ibstrata.mib import GenericMIB, ReachPracticeBottleneck, knn_smoother

rng = np.random.default_rng(0)

# The generic engine on the original bottleneck: T compresses C and predicts V.
joint = rng.dirichlet(np.ones(12)).reshape(4, 3)  # joint distribution of C and V
engine = GenericMIB(observed={"C": 4, "V": 3}, joint=joint, compress={"T": (["C"], 2)},
                    g_out=[("T", "V")])
engine.initialize(np.random.default_rng(1))
before = engine.lagrangian(5.0)
for _ in range(50):
    engine.step("T", 5.0)
print("Lagrangian before and after 50 updates:", round(before, 4),
      round(engine.lagrangian(5.0), 4))
print("encoder of T:")
print(engine.encoders["T"].round(3))
print("distortion:", engine.distortion("T").shape, "full joint:", engine.full_joint().shape)
print("joint distribution of T and V:")
print(engine.marginal(engine.full_joint(), ["T", "V"]).round(3))

# The reach-practice specification on 60 persons with two groups of five binary features.
n = 60
access = rng.integers(0, 2, size=(n, 5)).astype(float)
practice = rng.integers(0, 2, size=(n, 5)).astype(float)
relevance = rng.dirichlet(np.ones(3), size=n)
model = ReachPracticeBottleneck(relevance, knn_smoother(access, 5), knn_smoother(practice, 5))
enc_a = rng.dirichlet(np.ones(2), size=n)  # a starting encoder of two reach regimes
enc_m = rng.dirichlet(np.ones(3), size=n)  # a starting encoder of three practice regimes
print("Lagrangian and the four informations:",
      tuple(round(float(value), 5) for value in model.lagrangian(enc_a, enc_m, 2.0)))
print("distortions:", model.distortion_a(enc_a, enc_m).shape,
      model.distortion_m(enc_a, enc_m).shape)
fixed = model.iterate(enc_a, enc_m, beta=2.0, record=True)
print("sweeps:", fixed.n_iter, "converged:", fixed.converged,
      "recorded values:", len(fixed.history))
path = model.anneal(np.geomspace(1, 60, 10), k_a_max=2, k_m_max=3, seed=1)
last = path[-1]
print("regimes:", last.k_a, last.k_m, "Lagrangian:", round(last.lagrangian, 4))
print("I(T_A; T_M):", round(last.relevance_link, 4), "I(V; T_A, T_M):", round(last.relevance_v, 4))
print("memberships in the product strata:", last.strata().shape)
```

Output:

```text
Lagrangian before and after 50 updates: 0.1568 -1.0759
encoder of T:
[[0.996 0.004]
 [0.    1.   ]
 [0.    1.   ]
 [0.999 0.001]]
distortion: (4, 2) full joint: (4, 3, 2)
joint distribution of T and V:
[[0.385 0.246 0.001]
 [0.039 0.075 0.254]]
Lagrangian and the four informations: (0.46162, 0.18834, 0.27457, 2e-05, 0.00062)
distortions: (60, 2) (60, 3)
sweeps: 10 converged: True recorded values: 11
regimes: 2 3 Lagrangian: -2.0911
I(T_A; T_M): 0.0381 I(V; T_A, T_M): 0.0108
memberships in the product strata: (60, 6)
```

## 15. Simulated populations

`ibstrata.simulate` holds populations with known probabilities of causation, for checks of estimators and for the design of studies. Every person has a response type: never, helped, hurt or always. PNS is the share of helped persons. The choice of treatment depends on the regime or the covariates and, through `confounding`, on the response type.

| Population | Covariates | Built by |
|---|---|---|
| latent regimes | binary features, signal and noise, optional decoy features | `make_regime_dgp` (`RegimeDGP`) |
| two regimes in two feature groups | binary features of an access group and of a practice group | `make_two_regime_dgp` (Example 17) |
| regimes expressed in tap-order blocks | anchor shares and precedence shares | `TapRegimeDGP` with `TapTaskModel` |
| continuous covariates without regimes | correlated normal covariates, smooth or interaction effects | `make_index_dgp` (`IndexDGP`) |
| allocation depending on covariates | binary features | `with_covariate_arms` (`CovariateArmDGP`, Example 30) |

**Example 35. Regime populations.**

```python
import numpy as np

from ibstrata.simulate import TYPES, make_regime_dgp, purity_compositions, rare_compositions

print(TYPES)  # response types as pairs of potential outcomes (Y under x', Y under x)

dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                      type_probs=purity_compositions(3, 0.85), seed=3)
print("response types by regime (never, helped, hurt, always):")
print(dgp.type_probs)
print("truth:", {name: round(value, 4) for name, value in dgp.truth().items()})
print("bounds without covariates:", dgp.marginal_bounds().pns)
print("bounds of the regimes:    ", dgp.oracle_bounds().pns)
print("probability of choosing x = 1 by regime and type:")
print(dgp.choice_prob().round(2))
print("distribution over the eight cells in every regime:")
print(dgp.regime_distributions().round(3))

data, regime = dgp.sample(1500, np.random.default_rng(0))
print("features:", data.features.shape, "arms:", np.bincount(data.arm),
      "regimes:", np.bincount(regime))
posterior = dgp.posterior(data.features)
print("most probable regime equals the regime:",
      round((posterior.argmax(axis=1) == regime).mean(), 3))
print("exact distributions:", dgp.exact_relevance(data.features).shape)

# Default response types: the helped share spreads across four regimes.
spread = make_regime_dgp(k=4, heterogeneity=1.0, confounding=0.5, seed=1)
print("default response types of four regimes:")
print(spread.type_probs.round(3))

# Decoy features: a strong structure in the features without relation to the effect.
decoys = make_regime_dgp(k=3, d_signal=6, d_noise=2, decoy_clusters=3, d_decoy=6, seed=2)
sample, _ = decoys.sample(200, np.random.default_rng(0))
print("features with decoys:", sample.features.shape)

# Regimes with rare outcomes and a required gain of the regimes over no covariates.
type_probs, choice_base = rare_compositions(np.random.default_rng(4), k=3, min_gain=0.3)
rare = make_regime_dgp(k=3, type_probs=type_probs, choice_base=choice_base, seed=0)
print("response types with rare outcomes:")
print(type_probs.round(3))
print("truth:", round(rare.truth()["PNS"], 4))
print("bounds without covariates:", rare.marginal_bounds().pns)
print("bounds of the regimes:    ", rare.oracle_bounds().pns)
```

Output:

```text
{'never': (0, 0), 'helped': (0, 1), 'hurt': (1, 0), 'always': (1, 1)}
response types by regime (never, helped, hurt, always):
[[0.06 0.06 0.03 0.85]
 [0.06 0.85 0.03 0.06]
 [0.85 0.06 0.03 0.06]]
truth: {'PNS': 0.3233, 'PN': 0.6782, 'PS': 0.4409}
bounds without covariates: Bounds([0.2933, 0.5466], method='Tian-Pearl')
bounds of the regimes:     Bounds([0.2960, 0.3833], method='stratified Tian-Pearl')
probability of choosing x = 1 by regime and type:
[[0.31 0.55 0.14 0.31]
 [0.5  0.73 0.27 0.5 ]
 [0.69 0.86 0.45 0.69]]
distribution over the eight cells in every regime:
[[0.04  0.293 0.03  0.303 0.023 0.204 0.008 0.099]
 [0.303 0.03  0.03  0.303 0.086 0.017 0.013 0.217]
 [0.303 0.03  0.293 0.04  0.091 0.012 0.2   0.031]]
features: (1500, 16) arms: [501 501 498] regimes: [476 498 526]
most probable regime equals the regime: 0.852
exact distributions: (1500, 8)
default response types of four regimes:
[[0.451 0.05  0.048 0.451]
 [0.372 0.217 0.039 0.372]
 [0.293 0.383 0.031 0.293]
 [0.214 0.55  0.022 0.214]]
features with decoys: (200, 14)
response types with rare outcomes:
[[0.827 0.127 0.002 0.043]
 [0.83  0.13  0.    0.039]
 [0.842 0.025 0.101 0.032]]
truth: 0.0943
bounds without covariates: Bounds([0.0600, 0.1324], method='Tian-Pearl')
bounds of the regimes:     Bounds([0.0852, 0.1324], method='stratified Tian-Pearl')
```

**Example 36. Continuous covariates without regimes.**

```python
import numpy as np

from ibstrata.patterns import term_values
from ibstrata.simulate import make_index_dgp

for kind in ("graded", "interaction"):
    dgp = make_index_dgp(kind, d=10, strength=1.2, seed=4)
    data, types = dgp.sample(2000, np.random.default_rng(0))
    exact = dgp.exact_relevance(data.features)
    lower, upper = term_values(exact, data.pi)
    truth = dgp.truth(n=200_000, seed=1)
    print(kind, data.features.shape, "types:", np.bincount(types, minlength=4))
    print("  truth:", {name: round(value, 4) for name, value in truth.items()})
    print("  bounds of the full covariates in the sample:",
          round(lower.max(axis=1).mean(), 4), round(upper.min(axis=1).mean(), 4))
    print("  type probabilities of the first person:", dgp.type_probs(data.features[:1]).round(3))
```

Output:

```text
graded (2000, 10) types: [596 618 383 403]
  truth: {'PNS': 0.3158, 'PN': 0.7139, 'PS': 0.3926}
  bounds of the full covariates in the sample: 0.2669 0.4244
  type probabilities of the first person: [[0.009 0.637 0.346 0.008]]
interaction (2000, 10) types: [518 634 238 610]
  truth: {'PNS': 0.3239, 'PN': 0.6025, 'PS': 0.4246}
  bounds of the full covariates in the sample: 0.2843 0.458
  type probabilities of the first person: [[0.447 0.022 0.298 0.232]]
```

**Example 37. Regimes expressed in tap-order blocks.**

```python
import numpy as np
import pandas as pd

from ibstrata.orders import TapTask
from ibstrata.simulate import TapRegimeDGP, TapTaskModel, dominant_type_probs

items = ["a", "b", "c", "d"]
blocks = [["a", "b", "c"], ["a", "b", "d"], ["a", "c", "d"], ["b", "c", "d"]]
value = TapTaskModel("value", items, blocks,
                     np.array([[2.0, 1.0, -1.0, -2.0], [-2.0, -1.0, 1.0, 2.0]]), "access")
episode = TapTaskModel("episode", items[:3], [items[:3]],
                       np.array([[1.0, 0.0, -1.0], [-1.0, 0.0, 1.0]]), "practice", anchor=None)
types = dominant_type_probs([["never", "helped"], ["helped", "always"]], 0.85)
dgp = TapRegimeDGP([value, episode], np.array([0.5, 0.5]),
                   np.array([[0.7, 0.3], [0.3, 0.7]]), types, np.zeros((2, 2)))

data, reach, practice, taps = dgp.sample(300, np.random.default_rng(1), orders=True)
print("features:", data.features.shape)
print("first names:", " ".join(dgp.feature_names()[:5]))
for group, columns in dgp.feature_groups().items():
    print(f"columns of the group {group}:", columns)
print("truth:", round(dgp.regimes.truth()["PNS"], 4))
print("bounds of the regimes:", dgp.regimes.oracle_bounds().pns)
print("tapped orders of the first person:")
for order in taps["value"][0]:
    print("  ", order)

# The features equal the statistics of ibstrata.orders on the same tapped orders.
rows = [{"response_uuid": f"p{i:03d}", "position": b, "cards": "|".join(order),
         "order": order, "gate": "", "attention": False}
        for i, person in enumerate(taps["value"]) for b, order in enumerate(person)]
task = TapTask("value", items, "ANCHOR", pd.DataFrame(rows))
expected = task.features().sort_index().to_numpy()
print("features equal the statistics of the orders:",
      np.allclose(data.features[:, :expected.shape[1]], expected))
```

Output:

```text
features: (300, 13)
first names: value:anchor:a value:anchor:b value:anchor:c value:anchor:d value:prec:a>b
columns of the group access: [0 1 2 3 4 5 6 7 8 9]
columns of the group practice: [10 11 12]
truth: 0.297
bounds of the regimes: Bounds([0.2711, 0.3570], method='stratified Tian-Pearl')
tapped orders of the first person:
   ['c', 'a', 'b', 'ANCHOR']
   ['d', 'ANCHOR', 'b', 'a']
   ['d', 'c', 'a', 'ANCHOR']
   ['d', 'c', 'b', 'ANCHOR']
features equal the statistics of the orders: True
```

## 16. Survey exports and card orders

`ibstrata.io` reads the data export of a Card Surveys survey (format `cardsurveys-export-1`), a folder or a ZIP file. `read_cardsurveys` returns a `SurveyExport` with the description, the survey bundle and six tables whose values are strings; `submitted` keeps the submitted responses and `module` returns the definition of one module.

`ibstrata.orders` computes the statistics of tap-order blocks per respondent. `tap_task` builds a `TapTask` from an export. `anchor_share`, `anchor_majority` and `precedence` give the shares, `copeland` the scores of the order of a respondent, `consistency` and `cyclic_triads` the quality of the order, `tau_b` the agreement with a reference order, and `gate_calibration` the accuracy of blocks marked sure against the other blocks. `features` joins the anchor shares and the precedence shares into the feature matrix of a stratifier: with the design arm, the received treatment and the outcome of every respondent, the matrix is the `features` argument of `Design`.

Example 38 reads the demonstration export of the test suite, 40 simulated respondents of a tap-order task with seven items and an anchor. The path is relative to the root of the source tree.

**Example 38. An export of Card Surveys and the statistics of a tap-order task.**

```python
from pathlib import Path

from ibstrata.io import TABLES, read_cardsurveys
from ibstrata.orders import tap_task

export = read_cardsurveys(Path("tests/data/cardsurveys_tap"))
print("format:", export.description["format"], "software:", export.description["software"])
print("rows of the tables:",
      ", ".join(f"{name} {len(getattr(export, name))}" for name in TABLES))
print("modules:", [module["key"] for module in export.survey["modules"]])

task = tap_task(export.submitted(), "value")
print("items:", task.items, "anchor:", task.anchor, "respondents:", len(task.respondents))

print("share of the blocks in which an item precedes the anchor:")
print(task.anchor_share().head(3).round(2))
print("side of the anchor in most blocks:")
print(task.anchor_majority().head(3))
print("share of the joint blocks in which the first item of a pair precedes the second:")
print(task.precedence().iloc[:3, :4])
print("Copeland scores:")
print(task.copeland().head(3))
consistency = task.consistency()
print("consistency: mean", round(consistency.mean(), 3), "minimum", round(consistency.min(), 3))
print("respondents by the number of cyclic triads:",
      task.cyclic_triads().value_counts().sort_index().to_dict())

# An order of the items in three tiers, chosen for the illustration.
reference = [["DBS", "LIBN"], ["SUP", "BOOK"], ["PEER", "CHAT", "FORUM"]]
print("Kendall's tau-b against the reference order:")
print(task.tau_b(reference).head(3).round(3))
print("accuracy of the blocks marked sure and of the other blocks:")
print(task.gate_calibration(reference).head(3).round(3).to_string())
print("features:", task.features().shape)
```

Output:

```text
format: cardsurveys-export-1 software: {'name': 'Card Surveys', 'version': '1.1.0'}
rows of the tables: responses 40, answers 0, blocks 400, pairs 2040, screens 440, allocations 0
modules: ['consent', 'practice', 'value', 'thanks']
items: ['SUP', 'PEER', 'DBS', 'LIBN', 'CHAT', 'FORUM', 'BOOK'] anchor: ANCHOR respondents: 40
share of the blocks in which an item precedes the anchor:
                                       SUP  PEER   DBS  LIBN  CHAT  FORUM  BOOK
015117c6-734e-4cb4-bd85-1f8173647dab  1.00  1.00  1.00  1.00   0.0   0.00  0.75
04328f44-fd52-4f19-8835-32cb44b47d65  0.67  0.25  0.67  0.33   1.0   0.33  0.25
07855e61-f7f7-48ce-91c8-bb90c57c3e13  1.00  0.67  0.67  0.75   1.0   1.00  1.00
side of the anchor in most blocks:
                                      SUP  PEER  DBS  LIBN  CHAT  FORUM  BOOK
015117c6-734e-4cb4-bd85-1f8173647dab  1.0   1.0  1.0   1.0  -1.0   -1.0   1.0
04328f44-fd52-4f19-8835-32cb44b47d65  1.0  -1.0  1.0  -1.0   1.0   -1.0  -1.0
07855e61-f7f7-48ce-91c8-bb90c57c3e13  1.0   1.0  1.0   1.0   1.0    1.0   1.0
share of the joint blocks in which the first item of a pair precedes the second:
                                      SUP>PEER  SUP>DBS  SUP>LIBN  SUP>CHAT
015117c6-734e-4cb4-bd85-1f8173647dab       1.0      1.0       1.0       1.0
04328f44-fd52-4f19-8835-32cb44b47d65       1.0      1.0       0.0       0.0
07855e61-f7f7-48ce-91c8-bb90c57c3e13       1.0      1.0       1.0       0.0
Copeland scores:
                                      SUP  PEER  DBS  LIBN  CHAT  FORUM  BOOK
015117c6-734e-4cb4-bd85-1f8173647dab  6.0   2.0  0.0   0.0  -6.0   -4.0   2.0
04328f44-fd52-4f19-8835-32cb44b47d65 -2.0  -3.0  0.0  -2.0   6.0    4.0  -3.0
07855e61-f7f7-48ce-91c8-bb90c57c3e13  4.0  -2.0  2.0  -4.0   4.0    0.0  -4.0
consistency: mean 0.908 minimum 0.5
respondents by the number of cyclic triads: {0: 12, 1: 13, 2: 9, 3: 4, 4: 1, 5: 1}
Kendall's tau-b against the reference order:
015117c6-734e-4cb4-bd85-1f8173647dab    0.172
04328f44-fd52-4f19-8835-32cb44b47d65   -0.115
07855e61-f7f7-48ce-91c8-bb90c57c3e13   -0.229
Name: value_tau_b, dtype: float64
accuracy of the blocks marked sure and of the other blocks:
                                      accuracy_sure  accuracy_unsure  calibration  share_sure
015117c6-734e-4cb4-bd85-1f8173647dab          0.708            0.625        0.083       0.500
04328f44-fd52-4f19-8835-32cb44b47d65          0.250            0.333       -0.083       0.250
07855e61-f7f7-48ce-91c8-bb90c57c3e13          0.000            0.476       -0.476       0.125
features: (40, 28)
```

**Example 39. A task from a data frame and the helper functions.**

```python
import numpy as np
import pandas as pd

from ibstrata.orders import TapTask, block_cards, block_positions, kendall_tau_b

print("cards:", block_cards("a|b|c"), block_cards('["a", "b"]'), block_cards(None))
# The anchor closed the block after one tap: a and b stay untapped and tied.
print("positions:", block_positions(["c", "ANCHOR"], "a|b|c|ANCHOR"))
tau = kendall_tau_b(np.array([1.0, 2.0, 2.0, 3.0]), np.array([1.0, 1.0, 2.0, 3.0]))
print("tau-b of two score vectors with ties:", round(tau, 4))

# One respondent ordering four items as c, a, d, b, with the anchor after two items.
items = ["a", "b", "c", "d"]
blocks = [["a", "b", "c"], ["a", "b", "d"], ["a", "c", "d"], ["b", "c", "d"]]
rank = {"c": 0, "a": 1, "d": 2, "b": 3}
rows = []
for position, block in enumerate(blocks):
    order = sorted(block, key=rank.get)
    before_anchor = [card for card in order if rank[card] < 2]
    after_anchor = [card for card in order if rank[card] >= 2]
    rows.append({"response_uuid": "r1", "position": position,
                 "cards": "|".join(block + ["ANCHOR"]),
                 "order": before_anchor + ["ANCHOR"] + after_anchor,
                 "gate": "yes", "attention": False})
task = TapTask("t", items, "ANCHOR", pd.DataFrame(rows))

print("anchor shares:")
print(task.anchor_share())
print("precedence shares:")
print(task.precedence())
print("Copeland scores:")
print(task.copeland())
print("consistency:", task.consistency().loc["r1"],
      "cyclic triads:", task.cyclic_triads().loc["r1"])
print("tau-b against the order c, a, d, b:", task.tau_b([["c"], ["a"], ["d"], ["b"]]).loc["r1"])
columns = task.features().columns.tolist()
print("feature columns:")
print("  ", " ".join(columns[:4]))
print("  ", " ".join(columns[4:]))
```

Output:

```text
cards: ['a', 'b', 'c'] ['a', 'b'] []
positions: {'c': 0, 'ANCHOR': 1, 'a': 2, 'b': 2}
tau-b of two score vectors with ties: 0.8
anchor shares:
      a    b    c    d
r1  1.0  0.0  1.0  0.0
precedence shares:
    a>b  a>c  a>d  b>c  b>d  c>d
r1  1.0  0.0  1.0  0.0  0.0  1.0
Copeland scores:
      a    b    c    d
r1  1.0 -3.0  3.0 -1.0
consistency: 1.0 cyclic triads: 0
tau-b against the order c, a, d, b: 1.0
feature columns:
   t:anchor:a t:anchor:b t:anchor:c t:anchor:d
   t:prec:a>b t:prec:a>c t:prec:a>d t:prec:b>c t:prec:b>d t:prec:c>d
```

## 17. Designs without the free-choice arm

A two-arm experiment allocates every person to one of the two forced-treatment arms. The same `Design` holds such an experiment with the allocation probability zero for the free-choice arm, `pi = (1/2, 1/2, 0)`, and the free-choice arm then holds no person. A two-arm design identifies the experimental margins only, so the selection functions serve the terms of the forced-treatment arms, `arms = "forced"`, the Frechet bounds `max{0, P(y_x) - P(y_x')}` and `min{P(y_x), P(y'_x')}`. `LogisticRelevance` and `LatentClassRelevance` fit a two-arm design and give the cells of the free-choice arm the probability zero; `fold_scores`, `score_bounds`, `map_bounds` and `simultaneous_interval` skip the arm. A call with the Tian-Pearl terms, `arms = "all"`, raises `ValueError` for a design without the free-choice arm. `make_regime_dgp` takes `level_selection`, which raises the logit of choosing `x` for always persons and lowers the logit for never persons; `dataclasses.replace` with the allocation `(1/2, 1/2, 0)` gives the two-arm design of the same population.

Example 40 draws a three-arm sample and a two-arm sample of 1,500 persons each from one population and computes the terms of every person at the tuned latent class model of `ibstrata.twostage.tuned_classes` with three sets of terms: the Tian-Pearl terms of the three-arm sample, the terms of the forced-treatment arms of the three-arm sample, and the terms of the forced-treatment arms of the two-arm sample. The interval intersects the intersection of the fold intervals with the whole-sample interval.

**Example 40. A two-arm design and the terms of the forced-treatment arms.**

```python
import dataclasses

import numpy as np

from ibstrata.selection import fold_scores, intersect, score_bounds, simultaneous_interval
from ibstrata.simulate import make_regime_dgp, purity_compositions
from ibstrata.stratify import fold_labels
from ibstrata.twostage import tuned_classes

dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5,
                      type_probs=purity_compositions(3, 0.85), level_selection=2.0, seed=7)
three, _ = dgp.sample(1500, np.random.default_rng(0))
two, _ = dataclasses.replace(dgp, pi=np.array([0.5, 0.5, 0.0])).sample(
    1500, np.random.default_rng(1))
print("persons per arm, three arms:", np.bincount(three.arm, minlength=3))
print("persons per arm, two arms:  ", np.bincount(two.arm, minlength=3))


def rounded(pair):
    return tuple(round(float(v), 4) for v in pair)


def combined(data, arms):
    """Terms of every person at the tuned latent class model of each fold, fold
    intersection at 0.975, intersected with the whole-sample interval at 0.975 per side."""
    fold_of = fold_labels(data, 2, seed=0)
    maps = []
    for f in (0, 1):
        part = data.subset(np.flatnonzero(fold_of != f))
        maps.append(("person", tuned_classes(part, np.random.SeedSequence([f]), 0).model))
    h_lo, h_hi, m_lo, m_hi = fold_scores(data, fold_of, maps, arms=arms)
    est = score_bounds(data, h_lo, h_hi, fold_of, 0.975, None, m_lo, m_hi)
    whole = simultaneous_interval(data, 0.975, seed=0, arms=arms)
    return (est.lower, est.upper), intersect((est.ci_lower, est.ci_upper),
                                             (whole.ci_lower, whole.ci_upper))


for label, data, arms in (("three arms, Tian-Pearl terms", three, "all"),
                          ("three arms, forced terms", three, "forced"),
                          ("two arms, forced terms", two, "forced")):
    bounds, interval = combined(data, arms)
    print(f"{label}: bounds {rounded(bounds)}, interval {rounded(interval)}")
try:
    simultaneous_interval(two, 0.95)
except ValueError as err:
    print("refused:", err)
print("truth:", round(dgp.truth()["PNS"], 4))
```

Output:

```text
persons per arm, three arms: [501 501 498]
persons per arm, two arms:   [738 762   0]
three arms, Tian-Pearl terms: bounds (0.2637, 0.3958), interval (0.199, 0.4641)
three arms, forced terms: bounds (0.2599, 0.4114), interval (0.21, 0.4547)
two arms, forced terms: bounds (0.2744, 0.4166), interval (0.2349, 0.4601)
refused: a design without the free-choice arm serves only the terms of the forced-treatment arms (arms = 'forced')
truth: 0.3233
```

In this sample the Tian-Pearl terms give the narrowest bounds, because the always persons choose `x` more often than the never persons, and the two-arm sample gives the shortest interval, because each forced-treatment arm holds half of the persons instead of one third.
