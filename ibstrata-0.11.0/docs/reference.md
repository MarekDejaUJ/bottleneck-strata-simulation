# ibstrata reference

The reference describes every public name of `ibstrata` 0.6.0: modules, classes, functions, methods, dataclass fields and module constants. A name is public when the `__all__` list of a module holds the name or when the name carries no leading underscore. The guide in [guide.md](guide.md) arranges the same functions by task with complete examples.

## Contents

| Section | Subject |
|---|---|
| [Conventions](#conventions) | Notation, the arm-augmented outcome, shared interfaces, estimates and intervals |
| [`ibstrata`](#ibstrata) | Package version |
| [`ibstrata.bounds`](#ibstratabounds) | Names exported by the subpackage of bounds |
| [`ibstrata.bounds.margins`](#ibstrataboundsmargins) | Experimental and observational margins, compatibility, projection |
| [`ibstrata.bounds.events`](#ibstrataboundsevents) | Events on the choice and the potential outcomes |
| [`ibstrata.bounds.lp`](#ibstrataboundslp) | Exact bounds by linear programming |
| [`ibstrata.bounds.closed_form`](#ibstrataboundsclosed_form) | Closed-form bounds for binary and multi-valued treatments and outcomes |
| [`ibstrata.bounds.arms`](#ibstrataboundsarms) | The arm-augmented outcome, the tightness constant and the certificate of the width lost |
| [`ibstrata.bounds.stratified`](#ibstrataboundsstratified) | Bounds averaged over strata |
| [`ibstrata.bounds.result`](#ibstrataboundsresult) | The result type of every bound |
| [`ibstrata.info`](#ibstratainfo) | Entropy, divergence and mutual information |
| [`ibstrata.ib`](#ibstrataib) | The information bottleneck |
| [`ibstrata.mib`](#ibstratamib) | The multivariate information bottleneck and nearest-neighbor smoothers |
| [`ibstrata.relevance`](#ibstratarelevance) | Multinomial logistic regression |
| [`ibstrata.stratify`](#ibstratastratify) | Design data, encoders, cross-fitting, stratified estimates and intervals |
| [`ibstrata.strata`](#ibstratastrata) | Strata from fitted distributions and the number of strata |
| [`ibstrata.selection`](#ibstrataselection) | Bounds with terms selected by a map of the covariates, as sums of arm means |
| [`ibstrata.patterns`](#ibstratapatterns) | Binding patterns and the width lost by a stratifier |
| [`ibstrata.latent`](#ibstratalatent) | Relevance model with latent classes |
| [`ibstrata.choice`](#ibstratachoice) | Choices inside the fitting sample |
| [`ibstrata.simulate`](#ibstratasimulate) | Simulated populations with known probabilities of causation |
| [`ibstrata.io`](#ibstrataio) | Reader of Card Surveys exports |
| [`ibstrata.orders`](#ibstrataorders) | Statistics of tap-order blocks |
| [Internal helpers used across modules](#internal-helpers-used-across-modules) | Underscore functions imported by other modules and by simulation scripts |

## Conventions

### Layout of an entry

Each module has one section and each public name one entry. An entry gives the signature as written in the source, the computation, every argument with type, default and meaning, the return value, the errors and, where one exists, the statistical meaning of the result. The signature block of a dataclass lists the fields in the order of the constructor arguments. A field with a leading underscore holds fitted state: `fit` fills the field, and callers leave the default at construction. A default shown as "required" marks an argument without a default.

### Notation

- `X` is the treatment with `m` values and `Y` the outcome with `n` values. `Y_x` is the potential outcome under treatment `x`. Treatment and outcome values are zero-based integer indices in every array and argument.
- For a binary treatment and a binary outcome, the arguments `x` and `y` name the treatment and the outcome of interest (defaults `x = 1`, `y = 1`); `x'` and `y'` denote `1 - x` and `1 - y`.
- PNS is `P(y_x, y'_{x'})`, the probability of necessity and sufficiency. PN is `P(y'_{x'} | x, y)`, the probability of necessity. PS is `P(y_x | x', y')`, the probability of sufficiency.
- `S` is the design arm. A forced arm sets the treatment of a person; the free-choice arm records the treatment the person chooses. `pi` holds the allocation probabilities of the arms: the forced arms in treatment order, then the free-choice arm.
- `C` denotes the pre-treatment covariates (the features of a person), `T` a stratum and `V` the arm-augmented outcome.
- A person is one unit of the data. Where an entry speaks of a sample, `n` also denotes the number of persons.
- Information measures use the natural logarithm and are in nats.

### The arm-augmented outcome

The arm-augmented outcome `V = (S, X, Y)` joins the design arm with the observed treatment and outcome. A distribution over `V` is a vector of `2 * m * n` cells. The first `m` blocks of `n` cells belong to the forced arms in treatment order; block `j` holds `pi[j]` times the distribution of `Y` in the forced arm of treatment `j`. The last block of `m * n` cells belongs to the free-choice arm and holds `pi[m]` times the joint distribution of `X` and `Y` in the arm, in row-major order with the treatment first. The cells of a binary design (`m = 2`, `n = 2`) are:

| Cell | Design arm | Observed values | Content |
|---|---|---|---|
| 0 | forced arm of treatment 0 | `Y = 0` | `pi[0]` times `P(Y_0 = 0)` |
| 1 | forced arm of treatment 0 | `Y = 1` | `pi[0]` times `P(Y_0 = 1)` |
| 2 | forced arm of treatment 1 | `Y = 0` | `pi[1]` times `P(Y_1 = 0)` |
| 3 | forced arm of treatment 1 | `Y = 1` | `pi[1]` times `P(Y_1 = 1)` |
| 4 | free-choice arm | `X = 0`, `Y = 0` | `pi[2]` times `P(X = 0, Y = 0)` |
| 5 | free-choice arm | `X = 0`, `Y = 1` | `pi[2]` times `P(X = 0, Y = 1)` |
| 6 | free-choice arm | `X = 1`, `Y = 0` | `pi[2]` times `P(X = 1, Y = 0)` |
| 7 | free-choice arm | `X = 1`, `Y = 1` | `pi[2]` times `P(X = 1, Y = 1)` |

The arm-conditional cell probabilities are the same vector with every arm normalized to one: the cells of arm `s` divided by `pi[s]`. `Design.cell` in `ibstrata.stratify` gives the cell of every person, `ibstrata.bounds.arms` converts between margins and distributions over `V`, and `pns_terms` in `ibstrata.stratify` gives the terms of the Tian-Pearl bounds as coefficient vectors on the arm-conditional cell probabilities.

### Interfaces shared by the modules

- A relevance model has `fit(data)`, which returns the model, and `predict(data)`, which returns one distribution over `V` per person: an array of shape `(data.n, data.n_cells)` in the layout of the arm-augmented outcome. `LogisticRelevance`, `ClassifierRelevance`, `LatentClassRelevance` and `TunedRelevance` are relevance models.
- An encoder (a stratifier) has `fit(data)`, which returns the encoder, and `memberships(data)`, which returns the memberships `P(t | person)`: an array of shape `(data.n, k)` whose rows sum to one. Hard strata are rows with a single one. `BottleneckEncoder`, `ReachPracticeEncoder`, `FixedEncoder`, `KMeansEncoder`, `FittedKMeansEncoder`, `EffectQuantileEncoder`, `TermPairEncoder`, `DistributionEncoder`, `ProductEncoder` and `AutoStrataEncoder` are encoders. `LatentClassRelevance` and `TunedRelevance` offer `memberships` beside `predict`.
- A selection map sends the covariates of a person to one lower and one upper term of the Tian-Pearl bounds on PNS. `fold_scores`, `map_bounds` and `map_gains` take a map in one of three forms: `None` (one pair of terms for all persons), `("strata", encoder)` (one pair per stratum of a fitted encoder) or `("person", model)` (the pair binding at the fitted distribution of the person under a fitted relevance model).
- A fold vector `fold_of` holds one fold label per person. `fold_labels`, `crossfit` and `crossfit_fitted` draw folds balanced within the design arms. Functions with an argument `train_memberships` index the list by the fold label, so the fold labels are the integers `0, ..., folds - 1`.

### Estimates, intervals and guarantees

Valid bounds contain the probability of causation of the population. Sharp bounds are the narrowest bounds the stated margins allow. The table lists the kinds of results and the statement the source makes about each kind.

| Result | Functions | Statement |
|---|---|---|
| Bounds at exact margins | `lp_bounds`, `tian_pearl`, the other closed forms, `stratified`, `stratified_lp`, `stratified_tian_pearl` | Identification intervals of a population with the given margins. Sampling error is absent. Each entry states validity and sharpness. |
| Plug-in estimate | `plain_bounds`, `stratified_from_memberships`, `honest_bounds` | Bounds at estimated margins. The endpoints are maxima and minima of estimated terms and carry the drift of estimated maxima and minima. The functions return no interval; `bootstrap` returns resampled endpoints and `imbens_manski` builds an interval from two standard errors. |
| Terms selected out of fold, proportion form | `selected_term_bounds` | The selected terms are fixed without the persons of the fold, so the fold bounds are smooth functions of sample proportions and target valid bounds. `ci_lower` and `ci_upper` (the intersection of the fold intervals) cover the parameter with probability at least `level` whatever the dependence between the folds. `avg_ci_lower` and `avg_ci_upper` rest on standard errors treating the folds as independent. |
| Terms selected out of fold, arm-mean form | `score_bounds`, `stratum_term_bounds`, `unit_term_bounds` | Sums over the design arms of sample means with standard errors in closed form. `ci_lower` and `ci_upper` are the intersection of the fold intervals, valid whatever the dependence between the folds. `pooled_ci_lower` and `pooled_ci_upper` rest on standard errors treating the folds as independent. |
| Whole-sample interval without covariates | `simultaneous_interval` | One critical value covers all terms of a bound. In large samples a parameter at one end of the identified set is covered with probability at least `level`, with close or tied terms included. |
| Combined interval | `intersect` | The intersection of two intervals, each at the level `1 - alpha / 2`, covers the parameter with probability at least `1 - alpha` whatever the dependence of the two intervals. |
| Selection among candidates | `candidate_bounds` | The largest lower and the smallest upper confidence bound of the candidates cover the identified set with probability at least `level` in large samples, under the conditions of the cross-fitted bounds of Ji, Lei and Spector (2023). |
| Two one-sided normal bounds | `normal_interval` | Interval for the identified set, each side at the level `1 - (1 - level) / 2`. |
| Bounds per label | `label_bounds` | One interval of Imbens and Manski (2004) per label. With `joint=True` the intervals cover the bounds of all labels at once with probability at least `level` by the Bonferroni inequality. |
| Bounds per stratum, proportion form | `selected_stratum_bounds` | Percentile bootstrap interval of each endpoint, given the memberships and the selections. The source attaches no coverage statement to the pair of intervals. |
| Average of fitted bounds | `fitted_average_bounds` | Estimate without a guarantee of validity: the fitted distributions enter as exact, so the averages carry the error of the fit. Noise in the fitted distributions moves the lower average upward and the upper average downward; a fit shrunk toward the pooled distribution moves the lower average downward and the upper average upward. |

## `ibstrata`

The top-level package holds the version string. Importing `ibstrata` imports no submodule; each submodule is imported by name, for example `from ibstrata.bounds import tian_pearl`.

### `__version__`

```python
__version__ = "0.11.0"
```

`__version__` is the version of the package as a string in the notation of PEP 440.

## `ibstrata.bounds`

The subpackage computes bounds on probabilities of causation from experimental and observational margins. `ibstrata.bounds` exports the names of the table from the submodules; the section of the defining submodule documents each name. The functions of `ibstrata.bounds.arms` are imported from the submodule `ibstrata.bounds.arms`.

| Name | Kind | Defined in |
|---|---|---|
| `BinaryBounds` | class | `ibstrata.bounds.closed_form` |
| `Bounds` | class | `ibstrata.bounds.result` |
| `Event` | class | `ibstrata.bounds.events` |
| `Margins` | class | `ibstrata.bounds.margins` |
| `event_probability` | function | `ibstrata.bounds.lp` |
| `li_pearl_theorem4` | function | `ibstrata.bounds.closed_form` |
| `li_pearl_theorem5` | function | `ibstrata.bounds.closed_form` |
| `li_pearl_theorem6` | function | `ibstrata.bounds.closed_form` |
| `li_pearl_theorem7` | function | `ibstrata.bounds.closed_form` |
| `lp_bounds` | function | `ibstrata.bounds.lp` |
| `lp_value_dual_norm` | function | `ibstrata.bounds.lp` |
| `mix_margins` | function | `ibstrata.bounds.stratified` |
| `monotonic_point` | function | `ibstrata.bounds.closed_form` |
| `monotonicity_violation` | function | `ibstrata.bounds.closed_form` |
| `project_compatible` | function | `ibstrata.bounds.margins` |
| `preservation_sharp` | function | `ibstrata.bounds.closed_form` |
| `replacement_sharp` | function | `ibstrata.bounds.closed_form` |
| `response_cells` | function | `ibstrata.bounds.margins` |
| `shu_wang_li_pns` | function | `ibstrata.bounds.closed_form` |
| `stratified` | function | `ibstrata.bounds.stratified` |
| `stratified_lp` | function | `ibstrata.bounds.stratified` |
| `stratified_tian_pearl` | function | `ibstrata.bounds.stratified` |
| `tian_pearl` | function | `ibstrata.bounds.closed_form` |

## `ibstrata.bounds.margins`

The module holds the margins of a treatment-outcome pair combined from experimental and observational data, the check of compatibility of the two kinds of margins, the enumeration of the cells of the joint of the choice and the potential outcomes, and the projection of estimated margins onto compatible margins.

### `Margins`

```python
@dataclass(frozen=True)
class Margins:
    experimental: np.ndarray
    observational: np.ndarray
    x_labels: tuple[str, ...] = field(default=())
    y_labels: tuple[str, ...] = field(default=())
```

`Margins` holds the two kinds of margins of one population: the distributions of the potential outcomes identified by the forced arms, and the joint distribution of the chosen treatment and the outcome among persons who choose the treatment. Every bound of `ibstrata.bounds` reads a `Margins` object. The object is immutable.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `experimental` | array of shape `(m, n)` | required | Row `j` is the distribution of the potential outcome `Y_{x_j}` over the `n` outcome values, identified by the forced arm of treatment `j`. Each row sums to one. |
| `observational` | array of shape `(m, n)` | required | Entry `[j, i]` is `P(X = x_j, Y = y_i)` in the population whose persons choose the treatment. The array sums to one. |
| `x_labels` | tuple of `str` | `()` | Labels of the treatment values. An empty tuple gives `("x1", ..., "xm")`. |
| `y_labels` | tuple of `str` | `()` | Labels of the outcome values. An empty tuple gives `("y1", ..., "yn")`. |

Construction converts both arrays to floating point (nested lists are accepted), checks the arrays and stores the arrays with entries between `-1e-9` and zero set to zero.

**Raises.** `ValueError` unless both arrays are two-dimensional with equal shape; `ValueError` when `m < 2` or `n < 2`; `ValueError` when an entry lies under `-1e-9`; `ValueError` unless every row of `experimental` and the total of `observational` equal one (checked by `numpy.allclose` and `numpy.isclose` with `atol=1e-7`); `ValueError` unless the tuples of labels have the lengths `m` and `n`.

#### `Margins.m`

```python
@property
def m(self) -> int
```

`m` is the number of treatment values, the number of rows of `experimental`.

#### `Margins.n`

```python
@property
def n(self) -> int
```

`n` is the number of outcome values, the number of columns of `experimental`.

#### `Margins.p_x`

```python
@property
def p_x(self) -> np.ndarray
```

`p_x` is the observational distribution of the chosen treatment, an array of shape `(m,)` with the row sums of `observational`.

#### `Margins.p_y`

```python
@property
def p_y(self) -> np.ndarray
```

`p_y` is the observational distribution of the outcome, an array of shape `(n,)` with the column sums of `observational`.

#### `Margins.compatibility_gap`

```python
def compatibility_gap(self) -> float
```

`compatibility_gap` returns the smallest value of `P(Y_x = y) - P(X = x, Y = y)` over all cells, the minimum of `experimental - observational`. Consistency forces `P(Y_x = y) >= P(X = x, Y = y)` in every cell. The two kinds of margins come from one population exactly when the gap is nonnegative: a joint distribution of the choice and all potential outcomes then reproduces both margins.

**Returns.** The gap as a `float`. A negative gap marks margins no population generates.

#### `Margins.is_compatible`

```python
def is_compatible(self, tol: float = 1e-9) -> bool
```

`is_compatible` tells whether the two kinds of margins can come from one population.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `tol` | `float` | `1e-9` | Tolerance of the check: the margins count as compatible when `compatibility_gap() >= -tol`. |

**Returns.** `True` for compatible margins, `False` otherwise.

#### `Margins.from_counts`

```python
@classmethod
def from_counts(
    cls,
    experimental_counts: Sequence[Sequence[float]],
    observational_counts: Sequence[Sequence[float]],
    **labels: tuple[str, ...],
) -> Margins
```

`from_counts` builds margins from counts. Each row of the experimental counts is divided by the row total, and the observational counts are divided by the grand total.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `experimental_counts` | sequence of `m` sequences of `n` numbers | required | Row `j` holds the outcome counts of the forced arm of treatment `j`. |
| `observational_counts` | sequence of `m` sequences of `n` numbers | required | Cross-table of the chosen treatment (rows) by the outcome (columns) in the free-choice arm. |
| `**labels` | tuples of `str` | none | The keyword arguments `x_labels` and `y_labels`, passed to the constructor. |

**Returns.** A `Margins` object.

**Raises.** `ValueError` when a forced arm or the free-choice arm holds no unit (a row total or the grand total at or under zero); the errors of the constructor.

**Statistical meaning.** The margins are sample proportions. Proportions of small samples can violate compatibility; `is_compatible` reports the violation and `project_compatible` repairs the margins.

#### `Margins.from_joint`

```python
@classmethod
def from_joint(cls, joint: np.ndarray) -> Margins
```

`from_joint` returns the margins implied by a joint distribution of the choice and all potential outcomes.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `joint` | array of shape `(m, n, ..., n)` with `m` outcome axes | required | Entry `joint[x, y_1, ..., y_m]` is `P(X = x, Y_{x_1} = y_1, ..., Y_{x_m} = y_m)`. The array sums to one. |

**Returns.** A `Margins` object with default labels. The experimental row `x` is the margin of `Y_x`. The observational row `x` holds `P(X = x, Y_x = y)` for every outcome `y`. Margins from a joint distribution are compatible.

**Raises.** `ValueError` unless the number of axes equals the length of the first axis plus one; the errors of the constructor, for example for a joint with a total other than one.

### `response_cells`

```python
def response_cells(m: int, n: int) -> list[tuple[int, tuple[int, ...]]]
```

`response_cells` enumerates the cells of the joint of the choice and the potential outcomes.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `m` | `int` | required | Number of treatment values. |
| `n` | `int` | required | Number of outcome values. |

**Returns.** A list of `m * n**m` cells `(x, (y_1, ..., y_m))`: the chosen treatment `x` and the potential outcome under each treatment. The order is the row-major order of an array of shape `(m, n, ..., n)`: `x` varies slowest and `y_m` fastest. The linear program of `lp_bounds` and the witnesses of a `Bounds` object use the same order.

### `project_compatible`

```python
def project_compatible(margins: Margins, n_experimental: np.ndarray | float = 1.0,
                       n_observational: float = 1.0) -> tuple[Margins, float]
```

`project_compatible` returns the compatible margins closest to `margins` in weighted l1 distance. Sampling noise can produce estimated margins with `P(Y_x = y) < P(X = x, Y = y)` in some cell. The projection solves a linear program over experimental rows summing to one and an observational table summing to one, under every compatibility inequality, and minimizes the sum of absolute changes of the cells, each change weighted by the sample size of the arm of the cell.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `margins` | `Margins` | required | Margins to project. |
| `n_experimental` | `float` or array of shape `(m,)` | `1.0` | Sample size of each forced arm, the weight of a change in the experimental row of the arm. A scalar applies to every forced arm. |
| `n_observational` | `float` | `1.0` | Sample size of the free-choice arm, the weight of a change in a cell of the observational table. |

**Returns.** A tuple `(projected, distance)`. `projected` is a `Margins` object with the labels of the input. `distance` is the weighted l1 distance moved. Margins compatible at tolerance zero come back as the same object with the distance `0.0`.

**Raises.** `ValueError` when the solver reports no optimum.

**Statistical meaning.** The projection repairs estimated margins before a bound is computed. With sample sizes as weights, a change in the proportions of a small arm costs less than the same change in a large arm. The projected margins are an estimate; bounds at the projected margins carry the sampling error of the proportions.

## `ibstrata.bounds.events`

The module defines events in the language of potential outcomes: conjunctions of conditions on potential outcomes, on the chosen treatment and on the observed outcome.

### `Event`

```python
@dataclass(frozen=True)
class Event:
    do: Mapping[int, int] = field(default_factory=dict)
    x: int | None = None
    y: int | None = None
```

`Event` is a conjunction of conditions on potential outcomes and on observed variables. The event of PNS for a binary treatment and outcome with `x = 1`, `y = 1` is `Event(do={1: 1, 0: 0})`; the numerator of PN is `Event(do={0: 0}, x=1, y=1)`. The object is immutable, and construction stores `do` as a read-only mapping.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `do` | mapping from `int` to `int` | empty mapping | Each item `j: i` states `Y_{x_j} = y_i`: the potential outcome under treatment `j` equals outcome `i`. |
| `x` | `int` or `None` | `None` | States the chosen treatment `X = x`. `None` leaves the choice free. |
| `y` | `int` or `None` | `None` | States the observed outcome `Y = y`, the potential outcome under the chosen treatment. `None` leaves the observed outcome free. |

#### `Event.holds`

```python
def holds(self, x: int, ys: tuple[int, ...]) -> bool
```

`holds` tells whether the event holds in one cell of the joint of the choice and the potential outcomes.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `x` | `int` | required | Chosen treatment of the cell. |
| `ys` | tuple of `m` `int` | required | Potential outcome under each treatment in the cell. |

**Returns.** `True` when every condition of `do` matches `ys`, the chosen treatment matches the field `x` (when set) and `ys[x]` matches the field `y` (when set).

#### `Event.observed_only`

```python
def observed_only(self) -> bool
```

`observed_only` returns `True` when the event involves no potential outcome, the case of an empty `do`. An event of observed variables alone can serve as the conditioning event of `lp_bounds`.

#### `Event.conjoin`

```python
def conjoin(self, other: Event) -> Event
```

`conjoin` returns the conjunction of two events.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `other` | `Event` | required | Event joined with the event of the call. |

**Returns.** A new `Event` with the conditions of both events.

**Raises.** `ValueError` when the two events state different outcomes for one treatment, different chosen treatments or different observed outcomes.

#### `Event.describe`

```python
def describe(self, x_labels: tuple[str, ...], y_labels: tuple[str, ...]) -> str
```

`describe` returns a readable form of the event, for example `P(y2_{x1}, y1_{x2}, x1, y2)`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `x_labels` | tuple of `str` | required | Labels of the treatment values, for example `margins.x_labels`. |
| `y_labels` | tuple of `str` | required | Labels of the outcome values, for example `margins.y_labels`. |

**Returns.** A string listing the potential outcomes in the order of the treatment index, then the chosen treatment and the observed outcome when set.

## `ibstrata.bounds.lp`

The module computes exact bounds by linear programming over the joint of the choice and the potential outcomes. The unknown of the program is the distribution `z` of `(X, Y_{x_1}, ..., Y_{x_m})` with `m * n**m` cells. Consistency ties the observed outcome to the potential outcome of the chosen treatment, so the observational margin fixes `P(X = x_j, Y_{x_j} = y_i)` and each forced arm fixes the margin of `Y_{x_j}`: `2 * m * n` equality constraints. The minimum and the maximum of the probability of an event over all `z` reproducing both margins are the sharp bounds of the event given the margins (the construction of Balke, used by Tian and Pearl, 2000). The module builds the constraint system of each pair `(m, n)` once and keeps the system for later calls. The solver is `scipy.optimize.linprog` with the method `"highs"`.

### `lp_bounds`

```python
def lp_bounds(margins: Margins, event: Event, given: Event | None = None) -> Bounds
```

`lp_bounds` returns the sharp bounds on `P(event)` or on `P(event | given)`. With `given`, the program bounds the joint probability of `event` and `given`, and the two endpoints are divided by the observational probability of `given`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `margins` | `Margins` | required | Margins of the population, compatible at the tolerance `1e-9`. Any number of treatment and outcome values. |
| `event` | `Event` | required | Event whose probability is bounded. |
| `given` | `Event` or `None` | `None` | Conditioning event. The conditioning event involves observed variables only: the fields `x` and `y`, with an empty `do`. |

**Returns.** A `Bounds` object with `method="exact LP"`. `lower_witness` and `upper_witness` are arrays of length `m * n**m`, in the order of `response_cells`: joint distributions of the choice and the potential outcomes which reproduce the margins and attain the two endpoints. With `given`, the witnesses attain the endpoints of the joint probability `P(event, given)`, and the upper endpoint of the conditional probability is cut at one.

**Raises.** `ValueError` for incompatible margins, with the gap in the message; `ValueError` when `given` holds a condition on a potential outcome; `ValueError` when `given` has probability zero; `ValueError` when `event` and `given` contradict each other; `ValueError` when the solver reports no optimum.

**Statistical meaning.** The interval is sharp given the margins: the witnesses are populations with the margins at the two endpoints, so no narrower interval follows from the margins alone. The margins enter as exact; with estimated margins the interval is a plug-in estimate.

### `lp_value_dual_norm`

```python
def lp_value_dual_norm(margins: Margins, event: Event) -> tuple[float, float]
```

`lp_value_dual_norm` returns the largest absolute dual value at the optimum of the lower program and of the upper program of `lp_bounds`. The optimal value of a linear program changes by at most the largest absolute dual value times the l1 change of the right-hand side, so each returned number is a local Lipschitz constant of one exact bound in the margins.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `margins` | `Margins` | required | Compatible margins. |
| `event` | `Event` | required | Event whose bounds are studied. |

**Returns.** A tuple `(lower_norm, upper_norm)` of two `float` values: the largest absolute dual value of the equality constraints of the minimization and of the maximization.

**Raises.** The function runs no compatibility check. For incompatible margins the program has no solution and the call fails with a `TypeError`.

### `event_probability`

```python
def event_probability(joint: np.ndarray, event: Event) -> float
```

`event_probability` returns the probability of an event under a joint distribution of the choice and the potential outcomes: the sum of the cells in which the event holds.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `joint` | array of shape `(m, n, ..., n)` with `m` outcome axes | required | Entry `joint[x, y_1, ..., y_m]` is `P(X = x, Y_{x_1} = y_1, ..., Y_{x_m} = y_m)`. The function reads the array as given, without normalization. |
| `event` | `Event` | required | Event to evaluate. |

**Returns.** The probability as a `float`. For a known joint distribution the value lies inside the interval of `lp_bounds` at the margins of `Margins.from_joint(joint)`.

## `ibstrata.bounds.closed_form`

The module holds the closed-form bounds on probabilities of causation from experimental and observational margins. In the formulas of the section, `P(y_i x_j)` denotes `P(Y_{x_j} = y_i)`, the probability identified by the forced arm of treatment `j`; `P(x_j, y_i)`, `P(x_j)` and `P(y_i)` are observational probabilities. The sources are:

- Tian, J., & Pearl, J. (2000). Probabilities of causation: Bounds and identification. Annals of Mathematics and Artificial Intelligence, 28(1–4), 287–313.
- Li, A., & Pearl, J. (2024). Probabilities of causation with nonbinary treatment and effect. Proceedings of the AAAI Conference on Artificial Intelligence, 38(18), 20465–20472. Theorems 4 to 7 (single hypothetical term).
- Shu, X., Wang, S., & Li, A. (2026). Identification of probabilities of causation: From recursive to closed-form bounds. Proceedings of IJCAI-26, 4063–4070. Theorem 2 (PNS with several hypothetical terms) and Theorem 4, whose lower bounds with one hypothetical term are the lower bounds of `preservation_sharp` and `replacement_sharp`.

The closed forms run no compatibility check. For incompatible margins a closed form can return a lower endpoint over the upper endpoint; `Margins.is_compatible` checks the margins beforehand. The functions for multi-valued treatments and outcomes take indices as given, without a range check beyond the indexing of the arrays.

### `BinaryBounds`

```python
@dataclass(frozen=True)
class BinaryBounds:
    pns: Bounds
    pn: Bounds
    ps: Bounds
    pn_joint: Bounds
    ps_joint: Bounds
```

`BinaryBounds` holds the bounds on PNS, PN and PS for a binary treatment and a binary outcome, with the bounds on the numerators of PN and PS. Stratified analyses average the numerators over the strata and divide by the population probability of the conditioning cell.

| Field | Type | Meaning |
|---|---|---|
| `pns` | `Bounds` | Bounds on PNS, `P(y_x, y'_{x'})`. |
| `pn` | `Bounds` | Bounds on PN, the conditional probability of `y'_{x'}` given `x` and `y`. |
| `ps` | `Bounds` | Bounds on PS, the conditional probability of `y_x` given `x'` and `y'`. |
| `pn_joint` | `Bounds` | Bounds on `P(y'_{x'}, x, y)`, the numerator of PN. |
| `ps_joint` | `Bounds` | Bounds on `P(y_x, x', y')`, the numerator of PS. |

### `tian_pearl`

```python
def tian_pearl(margins: Margins, x: int = 1, y: int = 1) -> BinaryBounds
```

`tian_pearl` returns the Tian-Pearl bounds on PNS, PN and PS for a binary treatment and a binary outcome (Tian and Pearl, 2000). With `P(y) = P(x, y) + P(x', y)`, the function evaluates:

- PNS: lower `max{0, P(y_x) - P(y_{x'}), P(y) - P(y_{x'}), P(y_x) - P(y)}`, upper `min{P(y_x), P(y'_{x'}), P(x, y) + P(x', y'), P(y_x) - P(y_{x'}) + P(x, y') + P(x', y)}`.
- Numerator of PN, `P(y'_{x'}, x, y)`: lower `max{0, P(y) - P(y_{x'})}`, upper `min{P(x, y), P(y'_{x'}) - P(x', y')}`.
- Numerator of PS, `P(y_x, x', y')`: lower `max{0, P(y_x) - P(y)}`, upper `min{P(x', y'), P(y_x) - P(x, y)}`.
- PN: the bounds of the numerator divided by `P(x, y)`, cut to `[0, 1]`. PS: the bounds of the numerator divided by `P(x', y')`, cut to `[0, 1]`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `margins` | `Margins` | required | Margins with two treatment values and two outcome values. |
| `x` | `int` | `1` | Index of the treatment of interest; the other treatment is `x' = 1 - x`. |
| `y` | `int` | `1` | Index of the outcome of interest; the other outcome is `y' = 1 - y`. |

**Returns.** A `BinaryBounds` object whose five `Bounds` carry `method="Tian-Pearl"`. The endpoints of `pn` are `nan` when `P(x, y) = 0`, and the endpoints of `ps` are `nan` when `P(x', y') = 0`.

**Raises.** `ValueError` unless the margins have two treatment values and two outcome values.

**Statistical meaning.** The three intervals are sharp given the margins: the test suite compares each interval with the exact linear program on random margins. The identification interval expresses what the two kinds of margins allow about PNS, PN and PS; sampling error is a separate matter of the estimates in `ibstrata.stratify` and `ibstrata.selection`.

### `monotonic_point`

```python
def monotonic_point(margins: Margins, x: int = 1, y: int = 1) -> dict[str, float]
```

`monotonic_point` returns the point values of PNS, PN and PS under monotonicity: the treatment never prevents the outcome, so `y_{x'}` implies `y_x` for every person. Under monotonicity the Tian-Pearl lower bounds are attained: `PNS = P(y_x) - P(y_{x'})`, `PN = [P(y) - P(y_{x'})] / P(x, y)` and `PS = [P(y_x) - P(y)] / P(x', y')`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `margins` | `Margins` | required | Margins with two treatment values and two outcome values. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |

**Returns.** A dictionary with the keys `"PNS"`, `"PN"` and `"PS"`. `"PN"` is `nan` when `P(x, y) = 0` and `"PS"` is `nan` when `P(x', y') = 0`. The function returns the values as computed, without a cut to `[0, 1]`; margins contradicting monotonicity give a negative `"PNS"`.

**Raises.** `ValueError` unless the margins have two treatment values and two outcome values.

**Statistical meaning.** The values are point identified under the assumption of monotonicity, which the margins alone cannot establish. `monotonicity_violation` reports the contradiction the margins can show.

### `monotonicity_violation`

```python
def monotonicity_violation(margins: Margins, x: int = 1, y: int = 1) -> float
```

`monotonicity_violation` returns `P(y_{x'}) - P(y_x)`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `margins` | `Margins` | required | Margins with two treatment values and two outcome values. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |

**Returns.** The difference as a `float`. A positive value contradicts monotonicity in the margins; monotonicity implies a value at or under zero.

**Raises.** `ValueError` unless the margins have two treatment values and two outcome values.

### `li_pearl_theorem4`

```python
def li_pearl_theorem4(margins: Margins, i: int, j: int) -> Bounds
```

`li_pearl_theorem4` returns the bounds on `P(y_i x_j, y_i)`, the probability of `Y_{x_j} = y_i` together with the observed outcome `Y = y_i` (the probability of preservation), as printed in Li and Pearl (2024, Theorem 4): lower `max{P(x_j, y_i), P(y_i x_j) + P(y_i) - 1}`, upper `min{P(y_i x_j), P(y_i)}`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `margins` | `Margins` | required | Margins with any number of treatment and outcome values. |
| `i` | `int` | required | Index of the outcome value `y_i`. |
| `j` | `int` | required | Index of the treatment value `x_j` of the hypothetical term. |

**Returns.** A `Bounds` object with `method="Li-Pearl Theorem 4 (as printed)"`.

**Statistical meaning.** The bounds are valid. The upper bound equals the exact linear program in the tests. The printed lower bound falls under the attainable value in part of the parameter space; `preservation_sharp` returns the attained lower bound. In the binary example of the test suite the printed lower bound is 0.50 and the attained lower bound 0.55.

### `li_pearl_theorem5`

```python
def li_pearl_theorem5(margins: Margins, i: int, j: int, k: int) -> Bounds
```

`li_pearl_theorem5` returns the bounds on `P(y_i x_j, y_k)` with `i != k`, the probability of `Y_{x_j} = y_i` together with the observed outcome `Y = y_k` (the probability of replacement), as printed in Li and Pearl (2024, Theorem 5): lower `max{0, P(y_i x_j) + P(y_k) - 1, sum over p != j of max{0, P(y_i x_j) + P(x_p, y_k) - 1 + P(x_j) - P(x_j, y_i)}}`, upper `min{P(y_i x_j) - P(x_j, y_i), P(y_k) - P(x_j, y_k)}`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `margins` | `Margins` | required | Margins with any number of treatment and outcome values. |
| `i` | `int` | required | Index of the outcome value of the hypothetical term. |
| `j` | `int` | required | Index of the treatment value of the hypothetical term. |
| `k` | `int` | required | Index of the observed outcome value, different from `i`. |

**Returns.** A `Bounds` object with `method="Li-Pearl Theorem 5 (as printed)"`.

**Raises.** `ValueError` when `i == k`; `li_pearl_theorem4` covers the case.

**Statistical meaning.** The bounds are valid. The upper bound equals the exact linear program in the tests. The printed lower bound falls under the attainable value in part of the parameter space; `replacement_sharp` returns the attained lower bound.

### `preservation_sharp`

```python
def preservation_sharp(margins: Margins, i: int, j: int) -> Bounds
```

`preservation_sharp` returns the bounds on `P(y_i x_j, y_i)` with the attained lower bound, the lower bound of Shu, Wang and Li (2026, Theorem 4) with one hypothetical term: lower `max{P(x_j, y_i), P(y_i x_j) + P(y_i) - 1 + P(x_j) - P(x_j, y_i)}`, upper `min{P(y_i x_j), P(y_i)}` (the printed upper bound of Li and Pearl, 2024, Theorem 4). Persons who chose `x_j` contribute exactly `P(x_j, y_i)`. Among persons who chose another treatment, the event `Y_{x_j} = y_i` has probability `P(y_i x_j) - P(x_j, y_i)` and the event `Y = y_i` has probability `P(y_i) - P(x_j, y_i)`, inside a region of probability `1 - P(x_j)`; the overlap of the two events is at least the excess of the two probabilities over the region, and an allocation attains the excess.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `margins` | `Margins` | required | Margins with any number of treatment and outcome values. |
| `i` | `int` | required | Index of the outcome value `y_i`. |
| `j` | `int` | required | Index of the treatment value `x_j` of the hypothetical term. |

**Returns.** A `Bounds` object with `method="sharp single-term (preservation)"`.

**Statistical meaning.** Both endpoints equal the exact linear program on the random margins of the test suite, for two to four treatment values and two or three outcome values.

### `replacement_sharp`

```python
def replacement_sharp(margins: Margins, i: int, j: int, k: int) -> Bounds
```

`replacement_sharp` returns the bounds on `P(y_i x_j, y_k)` with `i != k` and the attained lower bound, the lower bound of Shu, Wang and Li (2026, Theorem 4) with one hypothetical term: lower `max{0, P(y_i x_j) - P(x_j, y_i) + P(y_k) - P(x_j, y_k) - 1 + P(x_j)}`, upper `min{P(y_i x_j) - P(x_j, y_i), P(y_k) - P(x_j, y_k)}` (the printed upper bound of Li and Pearl, 2024, Theorem 5). Persons who chose `x_j` lie outside the event. Among the other persons, the event `Y_{x_j} = y_i` has probability `P(y_i x_j) - P(x_j, y_i)` and the event `Y = y_k` has probability `P(y_k) - P(x_j, y_k)`, inside a region of probability `1 - P(x_j)`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `margins` | `Margins` | required | Margins with any number of treatment and outcome values. |
| `i` | `int` | required | Index of the outcome value of the hypothetical term. |
| `j` | `int` | required | Index of the treatment value of the hypothetical term. |
| `k` | `int` | required | Index of the observed outcome value, different from `i`. |

**Returns.** A `Bounds` object with `method="sharp single-term (replacement)"`.

**Raises.** `ValueError` when `i == k`; `preservation_sharp` covers the case.

**Statistical meaning.** Both endpoints equal the exact linear program on the random margins of the test suite.

### `li_pearl_theorem6`

```python
def li_pearl_theorem6(margins: Margins, i: int, j: int, k: int) -> Bounds
```

`li_pearl_theorem6` returns the bounds on `P(y_i x_j, x_k)` with `j != k`, the probability of `Y_{x_j} = y_i` together with the chosen treatment `X = x_k` (Li and Pearl, 2024, Theorem 6): lower `max{0, P(y_i x_j) - P(x_j, y_i) - 1 + P(x_j) + P(x_k)}`, upper `min{P(y_i x_j) - P(x_j, y_i), P(x_k)}`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `margins` | `Margins` | required | Margins with any number of treatment and outcome values. |
| `i` | `int` | required | Index of the outcome value of the hypothetical term. |
| `j` | `int` | required | Index of the treatment value of the hypothetical term. |
| `k` | `int` | required | Index of the chosen treatment value, different from `j`. In `li_pearl_theorem6` the argument `k` is a treatment index. |

**Returns.** A `Bounds` object with `method="Li-Pearl Theorem 6"`.

**Raises.** `ValueError` when `j == k`; the probability `P(y_i x_j, x_j)` equals the observed `P(x_j, y_i)`.

**Statistical meaning.** Both endpoints equal the exact linear program on the random margins of the test suite.

### `li_pearl_theorem7`

```python
def li_pearl_theorem7(margins: Margins, i: int, j: int, k: int, p: int) -> Bounds
```

`li_pearl_theorem7` returns the bounds on `P(y_i x_j, y_k, x_p)` with `j != p`, the probability of `Y_{x_j} = y_i` together with the observed outcome `Y = y_k` and the chosen treatment `X = x_p` (Li and Pearl, 2024, Theorem 7): lower `max{0, P(y_i x_j) + P(x_p, y_k) - 1 + P(x_j) - P(x_j, y_i)}`, upper `min{P(y_i x_j) - P(x_j, y_i), P(x_p, y_k)}`. The quantity is the general form of the numerators of PN and PS; division by `P(x_p, y_k)` gives bounds on the conditional probability of `Y_{x_j} = y_i` given `x_p` and `y_k`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `margins` | `Margins` | required | Margins with any number of treatment and outcome values. |
| `i` | `int` | required | Index of the outcome value of the hypothetical term. |
| `j` | `int` | required | Index of the treatment value of the hypothetical term. |
| `k` | `int` | required | Index of the observed outcome value. |
| `p` | `int` | required | Index of the chosen treatment value, different from `j`. |

**Returns.** A `Bounds` object with `method="Li-Pearl Theorem 7"`.

**Raises.** `ValueError` when `j == p`.

**Statistical meaning.** Both endpoints equal the exact linear program on the random margins of the test suite.

### `shu_wang_li_pns`

```python
def shu_wang_li_pns(margins: Margins, pairs: Sequence[tuple[int, int]]) -> Bounds
```

`shu_wang_li_pns` returns closed-form bounds on `P(y_{i_1} x_{j_1}, ..., y_{i_k} x_{j_k})`, the probability of `k` potential outcomes under `k` distinct treatments at once (PNS with several hypothetical terms). Theorem 2 of Shu, Wang and Li (2026) is stated for equal numbers of treatment and outcome values and outcome indices aligned with treatment indices. Each term of the theorem is a Bonferroni or partition argument which holds for distinct treatments and any outcome values, the form the function implements. With `d_t = P(y_{i_t} x_{j_t}) - P(x_{j_t}, y_{i_t})`, the terms are:

- Lower terms: zero; the sum of `P(y_{i_t} x_{j_t})` over the query minus `k - 1`; for every member `t` of the query, `P(x_{j_t}, y_{i_t})` plus the sum over the other members `s` of `P(y_{i_s} x_{j_s}) + P(X = x_{j_s}, Y != y_{i_s})`, minus `k - 1`. The lower bound is the largest lower term.
- Upper terms: the sum of `P(x_{j_t}, y_{i_t})` over the query plus the probability of choosing a treatment outside the query; every `P(y_{i_t} x_{j_t})`; for `m = 1, ..., k - 1`, the sum of the `m + 1` smallest values of `d_t` divided by `m`. The upper bound is the smallest upper term.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `margins` | `Margins` | required | Margins with any number of treatment and outcome values. |
| `pairs` | sequence of tuples `(j, i)` | required | The query: each tuple holds a treatment index `j` and an outcome index `i` and states `Y_{x_j} = y_i`. The treatment indices are distinct. |

**Returns.** A `Bounds` object with `method="Shu-Wang-Li Theorem 2"`.

**Raises.** `ValueError` when a treatment index occurs twice.

**Statistical meaning.** The bounds are valid: on the random margins of the test suite the interval contains the interval of the exact linear program. Sharpness holds in the cases checked by the authors of the theorem; `lp_bounds` with `Event(do=dict(pairs))` gives the sharp interval for any query.

## `ibstrata.bounds.arms`

The module converts between margins and distributions of the arm-augmented outcome `V = (S, X, Y)` of a design with forced arms and a free-choice arm, in the layout of the section "The arm-augmented outcome", and holds the constant and the certificate of Theorem 1 of the method. Experimental and observational margins are linear in the vector of cell probabilities, the property which makes the stratified bounds convex or concave in the distribution of `V`. `ibstrata.bounds` leaves the names of the module out of the exported names; the import reads `from ibstrata.bounds.arms import ...`.

### `check_allocation`

```python
def check_allocation(pi: np.ndarray, m: int) -> np.ndarray
```

`check_allocation` validates the allocation probabilities of a design.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `pi` | array of shape `(m + 1,)` | required | Probabilities of the `m` forced arms in treatment order and of the free-choice arm. |
| `m` | `int` | required | Number of treatment values. |

**Returns.** The probabilities as a floating-point array.

**Raises.** `ValueError` unless `pi` holds `m + 1` positive probabilities summing to one.

### `to_arm_distribution`

```python
def to_arm_distribution(margins: Margins, pi: np.ndarray) -> np.ndarray
```

`to_arm_distribution` returns the distribution of `V` implied by margins and allocation probabilities: `pi[j]` times the experimental row `j` for the forced arms, then `pi[m]` times the observational table in row-major order.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `margins` | `Margins` | required | Margins of a population or of a stratum. |
| `pi` | array of shape `(m + 1,)` | required | Allocation probabilities: forced arms in treatment order, then the free-choice arm. |

**Returns.** An array of shape `(2 * m * n,)` summing to one.

**Raises.** `ValueError` from `check_allocation` for invalid allocation probabilities.

### `from_arm_distribution`

```python
def from_arm_distribution(q: np.ndarray, m: int, n: int, pi: np.ndarray) -> Margins
```

`from_arm_distribution` returns the margins identified by a distribution of `V`: every block of cells divided by the allocation probability of the arm of the block. The function inverts `to_arm_distribution`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `q` | array of shape `(2 * m * n,)` | required | Distribution of `V`. |
| `m` | `int` | required | Number of treatment values. |
| `n` | `int` | required | Number of outcome values. |
| `pi` | array of shape `(m + 1,)` | required | Allocation probabilities. |

**Returns.** A `Margins` object with default labels.

**Raises.** `ValueError` from `check_allocation`; `ValueError` when `q` has a length other than `2 * m * n`; the errors of the `Margins` constructor when the blocks of `q` disagree with `pi`.

### `arm_index`

```python
def arm_index(m: int, n: int) -> np.ndarray
```

`arm_index` returns the design arm of every cell of `V`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `m` | `int` | required | Number of treatment values. |
| `n` | `int` | required | Number of outcome values. |

**Returns.** An integer array of shape `(2 * m * n,)`: `0, ..., m - 1` for the cells of the forced arms and `m` for the cells of the free-choice arm. For a binary design the array is `[0, 0, 1, 1, 2, 2, 2, 2]`. Dividing a distribution `q` over `V` by `pi[arm_index(m, n)]` gives the arm-conditional cell probabilities.

### `tightness_constant`

```python
def tightness_constant(pi: np.ndarray, a: np.ndarray | float = 1.0,
                       b: np.ndarray | float = 1.0) -> float
```

`tightness_constant` returns the constant `kappa = sqrt(sum_s (a_s + b_s)^2 / pi_s)` of Theorem 1 of the method, the sum running over the design arms `s`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `pi` | array of shape `(m + 1,)` | required | Allocation probabilities of the design arms. |
| `a` | `float` or array of the shape of `pi` | `1.0` | Total-variation coefficient of the lower bound functional in each arm. The value one per arm fits the Tian-Pearl PNS bounds. |
| `b` | `float` or array of the shape of `pi` | `1.0` | Total-variation coefficient of the upper bound functional in each arm. The value one per arm fits the Tian-Pearl PNS bounds. |

**Returns.** The constant as a `float`. Three arms with equal allocation and the default coefficients give the constant 6.

### `width_loss_certificate`

```python
def width_loss_certificate(conditional_information: float, pi: np.ndarray,
                           a: np.ndarray | float = 1.0, b: np.ndarray | float = 1.0) -> float
```

`width_loss_certificate` returns the bound of Theorem 1 of the method on the width lost by a stratifier `T` against the full covariates `C`: `kappa * sqrt(I(C; V | T) / 2)` with `kappa` from `tightness_constant`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `conditional_information` | `float` | required | The conditional mutual information between `C` and `V` given `T`, in nats, for example from `ibstrata.info.conditional_mutual_information` or `ibstrata.patterns.covariate_information`. A negative value counts as zero. |
| `pi` | array of shape `(m + 1,)` | required | Allocation probabilities of the design arms. |
| `a` | `float` or array of the shape of `pi` | `1.0` | Coefficient of the lower bound functional in each arm, as in `tightness_constant`. |
| `b` | `float` or array of the shape of `pi` | `1.0` | Coefficient of the upper bound functional in each arm, as in `tightness_constant`. |

**Returns.** The certificate as a `float`.

**Statistical meaning.** The certificate is a population statement: the width of the stratified Tian-Pearl PNS bounds of `T` exceeds the width of the bounds of the full covariates by at most the certificate. The test suite checks the inequality on random populations.

## `ibstrata.bounds.stratified`

The module averages bounds over the strata of a pre-treatment variable. For a stratifier `T` which depends on pre-treatment covariates only, randomization holds within every stratum, so the bounds of each stratum are valid for the stratum and the average of the stratum bounds, weighted by `P(t)`, is valid for the population. Joint probabilities are averaged directly. A conditional probability, for example `PN = P(y'_{x'}, x, y) / P(x, y)`, follows from the averaged bounds of the numerator divided by the population probability of the conditioning event.

Every function of the module takes `weights`, one nonnegative number per stratum with a positive sum, and scales the weights to sum to one.

### `stratified`

```python
def stratified(
    bound: Callable[[Margins], Bounds],
    margins_by_stratum: Sequence[Margins],
    weights: Sequence[float],
) -> Bounds
```

`stratified` returns the weighted average of the bounds of a joint probability over strata.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `bound` | callable from `Margins` to `Bounds` | required | Bound of a joint probability at the margins of one stratum, for example `lambda mg: tian_pearl(mg).pns` or `lambda mg: lp_bounds(mg, event)`. |
| `margins_by_stratum` | sequence of `Margins` | required | Margins of every stratum. |
| `weights` | sequence of `float` | required | Probability or size of every stratum. |

**Returns.** A `Bounds` object without witnesses. The lower endpoint is the weighted average of the lower endpoints and the upper endpoint the weighted average of the upper endpoints. `method` is `"stratified "` followed by the method of the bounds of the first stratum.

**Raises.** `ValueError` unless `weights` holds one nonnegative number per stratum with a positive sum; the errors of `bound`.

**Statistical meaning.** The averaged interval is valid for every stratifier of pre-treatment covariates when `bound` is valid within a stratum. For a lower endpoint convex and an upper endpoint concave in the margins, the case of the Tian-Pearl bounds and of the exact linear program, the averaged interval is at least as narrow as the interval at the pooled margins.

### `stratified_lp`

```python
def stratified_lp(
    margins_by_stratum: Sequence[Margins],
    weights: Sequence[float],
    event: Event,
    given: Event | None = None,
) -> Bounds
```

`stratified_lp` returns stratified exact bounds on `P(event)` or on `P(event | given)`. The exact bounds of the joint event of `event` and `given` are computed in every stratum with `lp_bounds` and averaged with the weights. With `given`, the averaged endpoints are divided by the weighted average of the observational probability of `given`, and the upper endpoint is cut at one.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `margins_by_stratum` | sequence of `Margins` | required | Margins of every stratum, each compatible. |
| `weights` | sequence of `float` | required | Probability or size of every stratum. |
| `event` | `Event` | required | Event whose probability is bounded. |
| `given` | `Event` or `None` | `None` | Conditioning event on the observed variables `x` and `y`. The denominator reads the fields `x` and `y` of `given`. `stratified_lp` runs no check for conditions on potential outcomes in `given`; any condition of `do` joins the event. |

**Returns.** A `Bounds` object with `method="stratified exact LP"`, without witnesses.

**Raises.** `ValueError` for invalid weights; `ValueError` from `lp_bounds` for a stratum with incompatible margins; `ValueError` when `event` and `given` contradict each other; `ValueError` when the averaged probability of `given` is zero.

**Statistical meaning.** The interval is valid for every stratifier of pre-treatment covariates, for any number of treatment and outcome values. The test suite checks the nesting of the bounds of a stratifier between the bounds of the full covariates and the bounds without covariates.

### `stratified_tian_pearl`

```python
def stratified_tian_pearl(
    margins_by_stratum: Sequence[Margins],
    weights: Sequence[float],
    x: int = 1,
    y: int = 1,
) -> BinaryBounds
```

`stratified_tian_pearl` returns the stratified Tian-Pearl bounds on PNS, PN and PS (Mueller, Li and Pearl, 2022, Theorem 4, for PNS; PN and PS through the numerators). The bounds on PNS and on the two numerators are the weighted averages of the bounds of `tian_pearl` in the strata. The bounds on PN are the averaged bounds of the numerator divided by the weighted average of `P(x, y)`, and the bounds on PS the averaged bounds of the numerator divided by the weighted average of `P(x', y')`, each cut to `[0, 1]`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `margins_by_stratum` | sequence of `Margins` | required | Margins of every stratum, each with two treatment values and two outcome values. |
| `weights` | sequence of `float` | required | Probability or size of every stratum. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |

**Returns.** A `BinaryBounds` object whose five `Bounds` carry `method="stratified Tian-Pearl"`. The endpoints of `pn` or `ps` are `nan` when the averaged probability of the conditioning cell is zero.

**Raises.** `ValueError` for invalid weights; `ValueError` from `tian_pearl` for margins of another size.

**Statistical meaning.** The bounds are valid for every stratifier of pre-treatment covariates. The bounds of a stratifier lie between the bounds of the full covariates and the bounds without covariates; `ibstrata.patterns.width_lost` measures the distance to the bounds of the full covariates.

### `mix_margins`

```python
def mix_margins(margins_by_stratum: Sequence[Margins], weights: Sequence[float]) -> Margins
```

`mix_margins` returns the margins of the pooled population: the mixture of the stratum margins with the weights `P(t)`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `margins_by_stratum` | sequence of `Margins` | required | Margins of every stratum. |
| `weights` | sequence of `float` | required | Probability or size of every stratum. |

**Returns.** A `Margins` object with the labels of the first stratum. Bounds at the mixed margins are the bounds without covariates.

**Raises.** `ValueError` for invalid weights.

## `ibstrata.bounds.result`

The module defines the result type shared by every bound computation.

### `Bounds`

```python
@dataclass(frozen=True)
class Bounds:
    lower: float
    upper: float
    method: str
    lower_witness: np.ndarray | None = None
    upper_witness: np.ndarray | None = None
```

`Bounds` is an identification interval for one probability of causation. The object is immutable. Iteration yields `lower` and then `upper`, so `lower, upper = bounds` unpacks the interval. The printed form shows the endpoints with four decimals and the method, for example `Bounds([0.3000, 0.6000], method='exact LP')`.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `lower` | `float` | required | Lower endpoint. |
| `upper` | `float` | required | Upper endpoint. |
| `method` | `str` | required | Source of the interval. The functions of the package set the labels `"exact LP"`, `"Tian-Pearl"`, `"Li-Pearl Theorem 4 (as printed)"`, `"Li-Pearl Theorem 5 (as printed)"`, `"Li-Pearl Theorem 6"`, `"Li-Pearl Theorem 7"`, `"sharp single-term (preservation)"`, `"sharp single-term (replacement)"`, `"Shu-Wang-Li Theorem 2"`, `"stratified exact LP"`, `"stratified Tian-Pearl"`, `"bias-corrected stratified Tian-Pearl"`, `"honest stratified Tian-Pearl"` and, in `stratified`, `"stratified "` followed by the label of the stratum bounds. |
| `lower_witness` | array or `None` | `None` | Joint distribution of the choice and the potential outcomes which attains the lower endpoint, flattened in the order of `response_cells`. `lp_bounds` sets the witness; the other functions leave `None`. |
| `upper_witness` | array or `None` | `None` | Joint distribution which attains the upper endpoint, in the same order. |

#### `Bounds.width`

```python
@property
def width(self) -> float
```

`width` is the length of the interval, `upper - lower`.

#### `Bounds.contains`

```python
def contains(self, value: float, tol: float = 1e-9) -> bool
```

`contains` tells whether a value lies in the interval.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `value` | `float` | required | Value to test. |
| `tol` | `float` | `1e-9` | Tolerance added on both sides of the interval. |

**Returns.** `True` when `lower - tol <= value <= upper + tol`.

## `ibstrata.info`

The module computes entropy, divergence and mutual information of discrete distributions with the natural logarithm. Every function takes probability arrays and returns values in nats; division by `log(2)` gives bits. For a stratifier `T` formed from the covariates `C` alone (the Markov chain `T - C - V`), the three informations of the module satisfy `I(C; V) = I(T; V) + I(C; V | T)`.

### `entropy`

```python
def entropy(p: np.ndarray, axis: int | None = None) -> np.ndarray | float
```

`entropy` returns the Shannon entropy `-sum p log p`. Entries equal to zero contribute zero. The function reads `p` as given, without normalization.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `p` | array | required | Probabilities. |
| `axis` | `int` or `None` | `None` | Axis of the sum. `None` sums over all entries. |

**Returns.** A `float` for `axis=None`; otherwise an array with the entropy along `axis`.

### `kl`

```python
def kl(p: np.ndarray, q: np.ndarray) -> float
```

`kl` returns the Kullback-Leibler divergence `D(p || q)`, the sum of `p log(p / q)` over the entries with `p > 0`. Both arrays are flattened.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `p` | array | required | First distribution. |
| `q` | array of the size of `p` | required | Second distribution. |

**Returns.** The divergence as a `float`; `inf` when `p` has mass in an entry where `q` has none.

### `mutual_information`

```python
def mutual_information(joint: np.ndarray) -> float
```

`mutual_information` returns `I(A; B)` for a joint distribution of two variables, the divergence of the joint from the product of the two margins.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `joint` | array of shape `(na, nb)` | required | Joint array `P(a, b)`. The function divides the array by the total, so counts are accepted. |

**Returns.** The mutual information as a `float`.

### `conditional_mutual_information`

```python
def conditional_mutual_information(
    p_c: np.ndarray, q_c: np.ndarray, p_t_given_c: np.ndarray
) -> float
```

`conditional_mutual_information` returns `I(C; V | T)` when `T` is a stochastic function of `C` (Markov chain `T - C - V`): the sum over `c` and `t` of `P(c, t) D(q_c || q_t)`, where `q_t` is the mixture of the conditionals `q_c` with the weights `P(c | t)`. Strata with probability zero are skipped.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `p_c` | array of shape `(nc,)` | required | Distribution of `C`. |
| `q_c` | array of shape `(nc, nv)` | required | Conditional distributions of `V` given `c`, one row per value of `C`. |
| `p_t_given_c` | array of shape `(nc, nt)` | required | Encoder: row `c` holds the probabilities of the strata for the value `c`. |

**Returns.** The conditional mutual information as a `float`.

**Statistical meaning.** `I(C; V | T)` is the information about the arm-augmented outcome which the covariates hold beyond the stratum. `width_loss_certificate` in `ibstrata.bounds.arms` turns the information into a bound on the width lost by the stratifier.

### `relevant_information`

```python
def relevant_information(p_c: np.ndarray, q_c: np.ndarray, p_t_given_c: np.ndarray) -> float
```

`relevant_information` returns `I(T; V)` for `T` a stochastic function of `C` with the conditionals `q_c`: the mutual information of the joint of `T` and `V`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `p_c` | array of shape `(nc,)` | required | Distribution of `C`. |
| `q_c` | array of shape `(nc, nv)` | required | Conditional distributions of `V` given `c`. |
| `p_t_given_c` | array of shape `(nc, nt)` | required | Encoder, rows over the values of `C`. |

**Returns.** The relevant information as a `float`.

### `compression_information`

```python
def compression_information(p_c: np.ndarray, p_t_given_c: np.ndarray) -> float
```

`compression_information` returns `I(C; T)` for an encoder.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `p_c` | array of shape `(nc,)` | required | Distribution of `C`. |
| `p_t_given_c` | array of shape `(nc, nt)` | required | Encoder, rows over the values of `C`. |

**Returns.** The compression information as a `float`. A hard encoder gives the entropy of `T`.

## `ibstrata.ib`

The module implements the information bottleneck on items with conditional distributions of a relevance variable. Items are the values of the compressed variable `C` (persons or covariate configurations); each item has a probability and a conditional distribution `P(V | c)` of the relevance variable. A solution is an encoder `P(t | c)` minimizing `I(C; T) - beta I(T; V)` (Tishby, Pereira and Bialek, 1999). The module offers three algorithms:

- the iteration of the self-consistent equations at a fixed `beta` (`iterate`), with deterministic annealing over `beta` (`anneal`): duplication and perturbation of the strata and merging of the copies with equal decoders;
- the agglomerative bottleneck (`agglomerative`; Slonim and Tishby, 2000): greedy hard merges, each losing the least relevant information;
- the deterministic bottleneck (`deterministic`; Strouse and Schwab, 2017): a hard encoder minimizing `H(T) - beta I(T; V)`.

`iterate`, `anneal`, `agglomerative` and `deterministic` check the inputs and raise `ValueError` unless `q` is a two-dimensional array with one row per item, `p_c` is a probability vector and every row of `q` is a probability vector.

### `kl_rows`

```python
def kl_rows(p: np.ndarray, q: np.ndarray) -> np.ndarray
```

`kl_rows` returns the matrix of divergences `D(p_i || q_t)` between the rows of `p` and the rows of `q`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `p` | array of shape `(a, nv)` | required | Distributions in the first place of the divergence. |
| `q` | array of shape `(b, nv)` | required | Distributions in the second place of the divergence. |

**Returns.** An array of shape `(a, b)`. An entry of `q` equal to zero enters the logarithm as `1e-300`, so every divergence stays finite.

### `IBSolution`

```python
@dataclass
class IBSolution:
    beta: float
    encoder: np.ndarray
    p_t: np.ndarray
    decoder: np.ndarray
    compression: float
    relevance: float
    n_iter: int
    converged: bool
    history: list[float] = field(default_factory=list)
```

`IBSolution` is one solution of the bottleneck at a given `beta`.

| Field | Type | Meaning |
|---|---|---|
| `beta` | `float` | Trade-off parameter of the solution. |
| `encoder` | array of shape `(items, strata)` | Row `c` holds the memberships of item `c` in the strata. |
| `p_t` | array of shape `(strata,)` | Probabilities of the strata. |
| `decoder` | array of shape `(strata, nv)` | Row `t` holds the distribution of `V` in stratum `t`. |
| `compression` | `float` | `I(C; T)` in nats. |
| `relevance` | `float` | `I(T; V)` in nats. |
| `n_iter` | `int` | Number of iterations run. |
| `converged` | `bool` | `True` when the iteration stopped by the tolerance. `deterministic` sets `True` in every result. |
| `history` | list of `float` | Lagrangian of every iterate; the default is an empty list. |

#### `IBSolution.k`

```python
@property
def k(self) -> int
```

`k` is the number of strata with a probability over `1e-12`.

#### `IBSolution.lagrangian`

```python
@property
def lagrangian(self) -> float
```

`lagrangian` is the value `compression - beta * relevance` of the objective.

#### `IBSolution.hard`

```python
def hard(self) -> np.ndarray
```

`hard` returns the most probable stratum of every item, an integer array of shape `(items,)`.

### `iterate`

```python
def iterate(
    p_c: np.ndarray,
    q: np.ndarray,
    encoder: np.ndarray,
    beta: float,
    max_iter: int = 2000,
    tol: float = 1e-11,
) -> IBSolution
```

`iterate` iterates the self-consistent equations from a starting encoder at a fixed `beta`: `P(t | c) = P(t) exp(-beta D[P(V | c) || P(V | t)]) / Z(c, beta)`. The iteration stops when the largest absolute change of the encoder falls under `tol` or after `max_iter` iterations. A stratum whose probability reaches zero keeps a column of zeros.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `p_c` | array of shape `(items,)` | required | Probabilities of the items. |
| `q` | array of shape `(items, nv)` | required | Conditional distribution of `V` for every item. |
| `encoder` | array of shape `(items, k)` | required | Starting encoder with rows summing to one. The function works on a copy. |
| `beta` | `float` | required | Trade-off parameter; a larger `beta` favors relevant information. |
| `max_iter` | `int` | `2000` | Largest number of iterations. |
| `tol` | `float` | `1e-11` | Tolerance on the largest absolute change of the encoder. |

**Returns.** An `IBSolution`. `history` holds the Lagrangian before every update and after the last one, `n_iter + 1` values.

**Raises.** `ValueError` for inputs failing the checks of the module.

**Statistical meaning.** The iteration finds a stationary point of the Lagrangian, and the starting encoder decides which one. The Lagrangian never rises along the iteration, a property checked by the test suite.

### `AnnealingPath`

```python
@dataclass
class AnnealingPath:
    solutions: list[IBSolution]
```

`AnnealingPath` holds the solutions along an increasing schedule of `beta`, the information curve.

| Field | Type | Meaning |
|---|---|---|
| `solutions` | list of `IBSolution` | One solution per value of the schedule, in the order of the schedule. |

#### `AnnealingPath.betas`

```python
@property
def betas(self) -> np.ndarray
```

`betas` is the array of the `beta` values of the solutions.

#### `AnnealingPath.curve`

```python
@property
def curve(self) -> np.ndarray
```

`curve` is an array with one row `(beta, I(C; T), I(T; V), k)` per solution.

#### `AnnealingPath.at_k`

```python
def at_k(self, k: int) -> IBSolution | None
```

`at_k` returns the first solution on the path with `k` strata.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `k` | `int` | required | Number of strata, counted as in `IBSolution.k`. |

**Returns.** An `IBSolution`, or `None` when no solution of the path has `k` strata.

#### `AnnealingPath.bifurcations`

```python
def bifurcations(self) -> list[tuple[float, int]]
```

`bifurcations` returns the values of `beta` at which the number of strata grows, each with the count reached: a list of tuples `(beta, k)`, starting from one stratum.

### `anneal`

```python
def anneal(
    p_c: np.ndarray,
    q: np.ndarray,
    betas: np.ndarray,
    k_max: int = 8,
    perturbation: float = 0.05,
    merge_tol: float = 1e-4,
    seed: int | None = None,
    max_iter: int = 2000,
) -> AnnealingPath
```

`anneal` runs deterministic annealing over an increasing schedule of `beta`. The path starts from one stratum. At every `beta` each stratum is duplicated, the copies are perturbed by `P(t | c) (1/2 +/- alpha eps)`, with one `eps` per item and stratum drawn uniformly on `[-1/2, 1/2]` (Friedman et al., 2001, Section 8), the self-consistent equations are iterated, the copies whose decoders coincide are merged back, and the equations are iterated again from the merged encoder. The count of strata stays at or under `k_max`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `p_c` | array of shape `(items,)` | required | Probabilities of the items. |
| `q` | array of shape `(items, nv)` | required | Conditional distribution of `V` for every item. |
| `betas` | array | required | Increasing schedule of `beta`. |
| `k_max` | `int` | `8` | Cap on the number of strata. |
| `perturbation` | `float` | `0.05` | Size `alpha` of the perturbation of the copies. |
| `merge_tol` | `float` | `1e-4` | Two copies merge when the decoders differ by less than `merge_tol` in every cell. |
| `seed` | `int` or `None` | `None` | Seed of the perturbation. `None` draws a seed from the operating system, so two runs can differ. |
| `max_iter` | `int` | `2000` | Largest number of iterations of each call of `iterate`. |

**Returns.** An `AnnealingPath` with one solution per value of `betas`.

**Raises.** `ValueError` for inputs failing the checks of the module.

**Statistical meaning.** The path shows the trade-off between compression and relevance and the values of `beta` at which strata separate. On planted strata the test suite recovers the planted partition at the matching count of strata.

### `AgglomerativeTree`

```python
@dataclass
class AgglomerativeTree:
    merges: list[tuple[int, int, float]]  # (cluster a, cluster b, loss of I(T;V))
    labels_by_k: dict[int, np.ndarray]
    relevance_by_k: dict[int, float]
```

`AgglomerativeTree` holds the hard merges of the agglomerative bottleneck, from one stratum per item down to the smallest number of strata requested.

| Field | Type | Meaning |
|---|---|---|
| `merges` | list of tuples `(a, b, loss)` | The clusters merged at every step and the relevant information lost by the merge. The items carry the cluster numbers `0, ..., n - 1`, and the cluster formed by step `s` (counted from zero) carries the number `n + s`. |
| `labels_by_k` | dictionary from `int` to array | For every number of strata `k` on the way, the stratum of every item as an integer array of shape `(n,)` with values `0, ..., k - 1`. |
| `relevance_by_k` | dictionary from `int` to `float` | `I(T; V)` of the partition with `k` strata. |

### `agglomerative`

```python
def agglomerative(p_c: np.ndarray, q: np.ndarray, k_min: int = 1) -> AgglomerativeTree
```

`agglomerative` runs the agglomerative bottleneck (Slonim and Tishby, 2000). Every item starts as a stratum. Merging the strata `a` and `b` loses `(p_a + p_b) JS_w(P(V | a), P(V | b))` of relevant information, the Jensen-Shannon divergence with the weights `w = (p_a, p_b) / (p_a + p_b)`; every step merges the pair with the smallest loss.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `p_c` | array of shape `(n,)` | required | Probabilities of the items. |
| `q` | array of shape `(n, nv)` | required | Conditional distribution of `V` for every item. |
| `k_min` | `int` | `1` | Number of strata at which the merging stops. |

**Returns.** An `AgglomerativeTree` with the partitions of `n, n - 1, ..., k_min` strata. The function keeps a cost matrix of `n` by `n` entries.

**Raises.** `ValueError` for inputs failing the checks of the module.

**Statistical meaning.** The loss of every merge equals the drop of `I(T; V)` between the two consecutive partitions, an identity checked by the test suite. The merges are greedy, so a partition of the tree can differ from the partition with the largest relevant information at the same number of strata.

### `deterministic`

```python
def deterministic(
    p_c: np.ndarray,
    q: np.ndarray,
    k: int,
    beta: float,
    seed: int | None = None,
    max_iter: int = 500,
) -> IBSolution
```

`deterministic` runs the deterministic bottleneck (Strouse and Schwab, 2017) with the hard assignment `t(c) = argmax_t [log P(t) - beta D(P(V | c) || P(V | t))]`. The labels start at random and the assignment repeats until no label changes or `max_iter` iterations have run.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `p_c` | array of shape `(items,)` | required | Probabilities of the items. |
| `q` | array of shape `(items, nv)` | required | Conditional distribution of `V` for every item. |
| `k` | `int` | required | Largest number of strata. |
| `beta` | `float` | required | Trade-off parameter. |
| `seed` | `int` or `None` | `None` | Seed of the starting labels. `None` draws a seed from the operating system. |
| `max_iter` | `int` | `500` | Largest number of iterations. |

**Returns.** An `IBSolution` with a one-hot `encoder` of shape `(items, k)`. `compression` equals the entropy of `T` for the hard encoder, so `lagrangian` is `H(T) - beta I(T; V)`. `history` is empty, and `converged` is `True` in every result, also after a stop by `max_iter`.

**Raises.** `ValueError` for inputs failing the checks of the module.

**Statistical meaning.** The result is a local optimum which depends on the starting labels; the test suite keeps the solution with the smallest Lagrangian over several seeds.

### `encode`

```python
def encode(solution: IBSolution, q_new: np.ndarray) -> np.ndarray
```

`encode` returns the memberships `P(t | c)` of new items from the conditional distributions of the items, with the fitted `P(t)` and `P(V | t)` of a solution held fixed: one step of the self-consistent equations.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `solution` | `IBSolution` | required | Fitted solution; `beta`, `p_t` and `decoder` are read. |
| `q_new` | array of shape `(rows, nv)` or `(nv,)` | required | Conditional distribution of `V` for every new item. A single distribution counts as one row. |

**Returns.** An array of shape `(rows, strata)` with rows summing to one. The columns of strata with a probability at or under `1e-12` are zero. Applied to the fitting items of a converged solution, `encode` reproduces the encoder of the solution.

## `ibstrata.mib`

The module implements the multivariate information bottleneck (Friedman, Mosenzon, Slonim and Tishby, 2001) in two forms sharing one definition, and the nearest-neighbor smoothers the bottleneck encoders use.

`GenericMIB` holds the full joint tensor of the observed and the compression variables and evaluates the distortion of Theorem 7.1 term by term for any pair of networks `G_in` and `G_out`. The tensor grows with the product of the cardinalities, so the class serves small problems and verification.

`ReachPracticeBottleneck` implements one specification at the scale of a survey:

- `G_in`: the reach regime `T_A` compresses the access configuration `A`, and the practice regime `T_M` compresses the practice configuration `M`;
- `G_out`: `T_A -> T_M` and `(T_A, T_M) -> V`, with `V` the relevance variable;
- Lagrangian `I(T_A; A) + I(T_M; M) - beta [I(T_A; T_M) + I(V; T_A, T_M)]`.

Persons are the items. Every person carries a relevance distribution: a point mass on the observed cell of `V`, or a fitted distribution. Two row-stochastic smoothers `W_A` and `W_M`, built from access features and from practice features, link `A` and `M` to the persons: `P(i, a, m, v) = P(i) W_A[i, a] W_M[i, m] P(v | i)`. The smoothers make the joint a proper distribution in which `A` carries what the access features of the neighbors of a person carry, so `T_A` gains no access to the practice of the person through the degenerate empirical joint of configurations unique to one person.

### `knn_smoother`

```python
def knn_smoother(features: np.ndarray, k: int, query: np.ndarray | None = None,
                 metric: str = "l1", weights: np.ndarray | None = None) -> np.ndarray
```

`knn_smoother` returns a row-stochastic smoother of the `k` nearest neighbors. Row `r` puts the mass `1 / k` on the `k` training persons nearest to query `r`. Ties are broken by the index of the person, the lower index first, so training persons with identical features and lower indices can fill all `k` places of a row.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `features` | array of shape `(n, d)` | required | Features of the training persons. |
| `k` | `int` | required | Number of neighbors, between 1 and `n`. |
| `query` | array of shape `(r, d)` or `None` | `None` | Features of the persons to smooth. `None` takes the training persons; a training person is then a candidate at distance zero in the own row. |
| `metric` | `str` | `"l1"` | Distance: `"l1"` (the Hamming distance for binary features) or `"l2"`. |
| `weights` | array of shape `(d,)` or `None` | `None` | Nonnegative feature weights. The weighted l1 distance is the sum of `weights[j] * abs(a[j] - b[j])`; the weighted l2 distance is the square root of the sum of `weights[j] * (a[j] - b[j])**2`. |

**Returns.** A dense array of shape `(r, n)`, or `(n, n)` for `query=None`, with rows summing to one.

**Raises.** `ValueError` unless `1 <= k <= n`; `ValueError` for a metric other than `"l1"` and `"l2"`.

### `loo_log_likelihood`

```python
def loo_log_likelihood(features: np.ndarray, observed: np.ndarray, n_cells: int, k: int,
                       alpha: float = 0.5, metric: str = "l1") -> float
```

`loo_log_likelihood` returns the leave-one-out log-likelihood of the observed cells of `V` under a nearest-neighbor smoother, the criterion of `choose_neighbors` for the number of neighbors. The function builds the smoother of `min(k + 1, n)` neighbors on the training persons, removes the weight of every person on the own row and renormalizes the rows. The predicted distribution of a person is the average of the one-hot cells of the neighbors plus `alpha / n` per cell, normalized.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `features` | array of shape `(n, d)` | required | Features of the persons. |
| `observed` | integer array of shape `(n,)` | required | Observed cell of `V` of every person. |
| `n_cells` | `int` | required | Number of cells of `V`. |
| `k` | `int` | required | Number of neighbors. |
| `alpha` | `float` | `0.5` | Dirichlet smoothing constant, entering as `alpha / n` per cell. |
| `metric` | `str` | `"l1"` | Distance of the smoother, `"l1"` or `"l2"`. |

**Returns.** The sum over the persons of the logarithm of the predicted probability of the observed cell, a `float`.

**Raises.** The errors of `knn_smoother`.

### `GenericMIB`

```python
@dataclass
class GenericMIB:
    observed: dict[str, int]
    joint: np.ndarray
    compress: dict[str, tuple[list[str], int]]
    g_out: list[tuple[str, str]]
    encoders: dict[str, np.ndarray] = field(default_factory=dict)
```

`GenericMIB` is the full-tensor multivariate bottleneck for small discrete problems. The network `G_in` follows from `compress`: every compression variable has the listed observed variables as parents. Construction divides `joint` by the total.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `observed` | dictionary from `str` to `int` | required | Ordered mapping from the names of the observed variables to the cardinalities. |
| `joint` | array | required | Joint distribution of the observed variables, with the axes in the order of `observed`. |
| `compress` | dictionary from `str` to a tuple `(parents, cardinality)` | required | For every compression variable, the list of the parents in `G_in` (observed variables) and the number of values. |
| `g_out` | list of tuples `(parent, child)` | required | Edges of `G_out` among observed and compression variables. |
| `encoders` | dictionary from `str` to array | empty dictionary | Encoder of every compression variable: an array of shape `(configurations of the parents, cardinality)` with rows summing to one, the configurations in row-major order. `initialize` fills the dictionary with random encoders; a caller can assign encoders directly. |

Construction also sets four attributes:

| Attribute | Type | Meaning |
|---|---|---|
| `names` | list of `str` | The observed variables followed by the compression variables; the order of the axes of `full_joint`. |
| `letter` | dictionary from `str` to `str` | Index letter of every variable in the tensor contractions. |
| `card` | dictionary from `str` to `int` | Cardinality of every variable. |
| `out` | `networkx.DiGraph` | The graph `G_out`. |

**Raises.** `ValueError` for more than 52 variables; `ValueError` when `G_out` holds a cycle; `ValueError` unless the shape of `joint` equals the cardinalities of `observed`.

#### `GenericMIB.initialize`

```python
def initialize(self, rng: np.random.Generator) -> None
```

`initialize` draws a random encoder for every compression variable: one row from the Dirichlet distribution with unit parameters for every configuration of the parents.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `rng` | `numpy.random.Generator` | required | Random generator of the draw. |

**Returns.** `None`; the encoders are stored in `encoders`.

#### `GenericMIB.full_joint`

```python
def full_joint(self) -> np.ndarray
```

`full_joint` returns the joint distribution of every variable: the joint of the observed variables times the encoder of every compression variable.

**Returns.** An array with one axis per variable in the order of `names`.

**Raises.** `KeyError` when a compression variable has no encoder in `encoders`.

#### `GenericMIB.marginal`

```python
def marginal(self, full: np.ndarray, keep: list[str]) -> np.ndarray
```

`marginal` returns the margin of some variables from a full joint.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `full` | array | required | Joint of every variable, as returned by `full_joint`. |
| `keep` | list of `str` | required | Names of the variables to keep. |

**Returns.** An array with one axis per kept variable in the order of `keep`.

#### `GenericMIB.lagrangian`

```python
def lagrangian(self, beta: float) -> float
```

`lagrangian` returns the value of the multivariate objective at the encoders in `encoders`: the sum over the compression variables of the mutual information between the variable and the parents of the variable in `G_in`, minus `beta` times the sum over all variables of the mutual information between the variable and the parents of the variable in `G_out`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `beta` | `float` | required | Trade-off parameter. |

**Returns.** The Lagrangian as a `float`.

#### `GenericMIB.distortion`

```python
def distortion(self, t: str) -> np.ndarray
```

`distortion` returns the distortion `d(t, u)` of Theorem 7.1 of Friedman et al. (2001) for one compression variable. The distortion sums one term per child of `t` in `G_out`, the expected divergence between the distribution of the child given the other parents of the child and `u` and the distribution of the child given the other parents and `t`, and one term for the parents of `t` in `G_out`, the divergence between the distribution of the parents given `u` and the distribution of the parents given `t`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `t` | `str` | required | Name of the compression variable. |

**Returns.** An array of shape `(configurations of the parents of t in G_in, cardinality of t)`. A value of `t` without probability gets `inf` in the terms of the children.

**Raises.** `ValueError` when a child of `t` in `G_out`, or another parent of the child, is among the parents of `t` in `G_in`.

**Statistical meaning.** For one compression variable `T` of `C` with the edge `T -> V`, the distortion equals `D(P(V | c) || P(V | t))`, the distortion of the original bottleneck; the test suite checks the equality.

#### `GenericMIB.step`

```python
def step(self, t: str, beta: float) -> None
```

`step` runs one asynchronous update of the encoder of one compression variable by Theorem 7.1: `P(t | u)` proportional to `P(t) exp(-beta d(t, u))`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `t` | `str` | required | Name of the compression variable to update. |
| `beta` | `float` | required | Trade-off parameter. |

**Returns.** `None`; the updated encoder replaces `encoders[t]`.

### `RPRSolution`

```python
@dataclass
class RPRSolution:
    beta: float
    enc_a: np.ndarray  # P(t_A | a), rows over training persons as values of A
    enc_m: np.ndarray  # P(t_M | m)
    person_a: np.ndarray  # P(t_A | person)
    person_m: np.ndarray  # P(t_M | person)
    lagrangian: float
    compression_a: float
    compression_m: float
    relevance_link: float  # I(T_A; T_M)
    relevance_v: float  # I(V; T_A, T_M)
    n_iter: int
    converged: bool
    history: list[float] = field(default_factory=list)
```

`RPRSolution` is one solution of the reach-practice bottleneck at a given `beta`.

| Field | Type | Meaning |
|---|---|---|
| `beta` | `float` | Trade-off parameter of the solution. |
| `enc_a` | array of shape `(n, K_A)` | Encoder of the reach regime: row `a` holds the memberships of the access configuration of training person `a`. |
| `enc_m` | array of shape `(n, K_M)` | Encoder of the practice regime, rows over the practice configurations of the training persons. |
| `person_a` | array of shape `(n, K_A)` | Memberships of every person in the reach regimes, `W_A` times `enc_a`. |
| `person_m` | array of shape `(n, K_M)` | Memberships of every person in the practice regimes, `W_M` times `enc_m`. |
| `lagrangian` | `float` | Value of the objective. |
| `compression_a` | `float` | `I(T_A; A)` in nats. |
| `compression_m` | `float` | `I(T_M; M)` in nats. |
| `relevance_link` | `float` | `I(T_A; T_M)` in nats. |
| `relevance_v` | `float` | `I(V; T_A, T_M)` in nats. |
| `n_iter` | `int` | Number of sweeps run. |
| `converged` | `bool` | `True` when the iteration stopped by the tolerance. |
| `history` | list of `float` | Lagrangian of every sweep when the iteration ran with `record=True`; otherwise empty. |

#### `RPRSolution.k_a`

```python
@property
def k_a(self) -> int
```

`k_a` is the number of reach regimes whose mean membership over the persons exceeds `1e-9`.

#### `RPRSolution.k_m`

```python
@property
def k_m(self) -> int
```

`k_m` is the number of practice regimes whose mean membership over the persons exceeds `1e-9`.

#### `RPRSolution.strata`

```python
def strata(self) -> np.ndarray
```

`strata` returns the memberships of the joint stratifier, the products of the memberships in a reach regime and in a practice regime.

**Returns.** An array of shape `(n, K_A * K_M)` with rows summing to one; column `t_A * K_M + t_M` holds the combination of reach regime `t_A` and practice regime `t_M`.

### `ReachPracticeBottleneck`

```python
class ReachPracticeBottleneck:
    def __init__(self, relevance: np.ndarray, w_a: np.ndarray, w_m: np.ndarray,
                 p_person: np.ndarray | None = None) -> None
```

`ReachPracticeBottleneck` is the reach-practice specification on persons with the smoothers `W_A` and `W_M`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `relevance` | array of shape `(n, nv)` | required | Relevance distribution of every person over the cells of `V`. |
| `w_a` | array of shape `(n, n)` | required | Row-stochastic smoother of the access configurations: `w_a[i, a]` is the probability of representing person `i` by the configuration of training person `a`. |
| `w_m` | array of shape `(n, n)` | required | Row-stochastic smoother of the practice configurations. |
| `p_person` | array of shape `(n,)` or `None` | `None` | Weights of the persons; `None` gives equal weights. |

The constructor sets the attributes `q` (the relevance distributions), `w_a` and `w_m` (the smoothers as sparse matrices), `p_i` (the person weights), `p_a` and `p_m` (the distributions of `A` and `M`), and `qa` and `qm` (the distributions of the persons given every value of `A` and of `M`, as sparse matrices).

#### `ReachPracticeBottleneck.lagrangian`

```python
def lagrangian(self, enc_a, enc_m, beta)
```

`lagrangian` evaluates the objective at two encoders.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `enc_a` | array of shape `(n, K_A)` | required | Encoder of the reach regime, rows over the values of `A`. |
| `enc_m` | array of shape `(n, K_M)` | required | Encoder of the practice regime, rows over the values of `M`. |
| `beta` | `float` | required | Trade-off parameter. |

**Returns.** A tuple of five `float` values: the Lagrangian, `I(T_A; A)`, `I(T_M; M)`, `I(T_A; T_M)` and `I(V; T_A, T_M)`.

#### `ReachPracticeBottleneck.distortion_a`

```python
def distortion_a(self, enc_a, enc_m)
```

`distortion_a` returns the distortion of Theorem 7.1 for the reach regime: the divergence between the distribution of `T_M` given `a` and the distribution of `T_M` given `t_A`, plus the expected divergence, over `T_M` given `a`, between the distribution of `V` given `t_M` and `a` and the distribution of `V` given `t_A` and `t_M`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `enc_a` | array of shape `(n, K_A)` | required | Encoder of the reach regime. |
| `enc_m` | array of shape `(n, K_M)` | required | Encoder of the practice regime. |

**Returns.** An array of shape `(n, K_A)`, rows over the values of `A`. The test suite checks the equality with `GenericMIB.distortion` on small problems.

#### `ReachPracticeBottleneck.distortion_m`

```python
def distortion_m(self, enc_a, enc_m)
```

`distortion_m` returns the distortion of Theorem 7.1 for the practice regime: the divergence between the distribution of `T_A` given `m` and the distribution of `T_A` given `t_M`, plus the expected divergence, over `T_A` given `m`, between the distribution of `V` given `t_A` and `m` and the distribution of `V` given `t_A` and `t_M`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `enc_a` | array of shape `(n, K_A)` | required | Encoder of the reach regime. |
| `enc_m` | array of shape `(n, K_M)` | required | Encoder of the practice regime. |

**Returns.** An array of shape `(n, K_M)`, rows over the values of `M`.

#### `ReachPracticeBottleneck.iterate`

```python
def iterate(self, enc_a, enc_m, beta, max_iter=300, tol=1e-8,
            record: bool = False) -> RPRSolution
```

`iterate` alternates the updates of the two encoders at a fixed `beta`. Every sweep updates the encoder of the reach regime and then the encoder of the practice regime at the updated reach regime. The iteration stops when the largest absolute change of both encoders falls under `tol` or after `max_iter` sweeps.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `enc_a` | array of shape `(n, K_A)` | required | Starting encoder of the reach regime. The function works on a copy. |
| `enc_m` | array of shape `(n, K_M)` | required | Starting encoder of the practice regime. The function works on a copy. |
| `beta` | `float` | required | Trade-off parameter. |
| `max_iter` | `int` | `300` | Largest number of sweeps. |
| `tol` | `float` | `1e-8` | Tolerance on the largest absolute change of the encoders. |
| `record` | `bool` | `False` | `True` stores the Lagrangian before every sweep and after the last one in `history`. |

**Returns.** An `RPRSolution`.

**Statistical meaning.** The updates are asynchronous. For `beta` under one the Lagrangian never rises along the sweeps (Friedman et al., 2001, Theorem 8.1), a property checked by the test suite.

#### `ReachPracticeBottleneck.anneal`

```python
def anneal(self, betas, k_a_max=4, k_m_max=4, perturbation=0.05, merge_tol=1e-4,
           seed=None, max_iter=300, split="first", min_share=0.01) -> list[RPRSolution]
```

`anneal` runs deterministic annealing with duplication of both regime variables. The path starts from one reach regime and one practice regime. At every `beta` the regimes of each variable are duplicated and perturbed while the count stays under the cap, the encoders are iterated, the copies with equal normalized encoder columns are merged and empty regimes dropped, and the encoders are iterated again. When the cap allows fewer copies than there are regimes, `split = "first"` copies the first regimes; `split = "best"` iterates every choice of the regimes to copy, of both variables together, keeps the choice whose solution has the smallest value of the objective, and after every `beta` drops the regimes whose share of the persons is below `min_share`, so a copy that ends nearly empty frees its place for a later split.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `betas` | array | required | Increasing schedule of `beta`. |
| `k_a_max` | `int` | `4` | Cap on the number of reach regimes. |
| `k_m_max` | `int` | `4` | Cap on the number of practice regimes. |
| `perturbation` | `float` | `0.05` | Size of the perturbation of the copies. |
| `merge_tol` | `float` | `1e-4` | Two copies merge when the encoder columns, each scaled to sum to one, differ by less than `merge_tol` in every row. |
| `seed` | `int` or `None` | `None` | Seed of the perturbation. `None` draws a seed from the operating system. |
| `max_iter` | `int` | `300` | Largest number of sweeps of each call of `iterate`. |
| `split` | `str` | `"first"` | Rule for the regimes copied when the cap binds: `"first"` or `"best"`. Another value raises `ValueError`. |
| `min_share` | `float` | `0.01` | With `split = "best"`, the smallest share of the persons a regime keeps after every `beta`; smaller regimes are dropped. Unused with `"first"`, which drops empty regimes only. |

**Returns.** A list with one `RPRSolution` per value of `betas`; the last element is the solution at the end of the schedule.

## `ibstrata.relevance`

The module fits a multinomial logistic regression for the conditional distribution of a categorical target. The relevance model of the bottleneck needs the distribution of the observed cell given the covariates within every design arm; `fit_softmax` estimates one conditional distribution of the kind by penalized maximum likelihood, and `LogisticRelevance` in `ibstrata.stratify` assembles the arms.

### `SoftmaxModel`

```python
@dataclass
class SoftmaxModel:
    coef: np.ndarray  # (n_classes, d)
    intercept: np.ndarray  # (n_classes,)
    center: np.ndarray  # (d,)
    scale: np.ndarray  # (d,)
```

`SoftmaxModel` is a fitted multinomial logistic regression on standardized features.

| Field | Type | Meaning |
|---|---|---|
| `coef` | array of shape `(n_classes, d)` | Coefficients of the standardized features. |
| `intercept` | array of shape `(n_classes,)` | Intercepts of the classes. |
| `center` | array of shape `(d,)` | Means of the features in the fitting sample. |
| `scale` | array of shape `(d,)` | Standard deviations of the features in the fitting sample; one for a constant feature. |

#### `SoftmaxModel.predict`

```python
def predict(self, features: np.ndarray) -> np.ndarray
```

`predict` returns the class probabilities given the features: the features are standardized with `center` and `scale`, and the softmax of the linear scores gives the probabilities.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `features` | array of shape `(rows, d)` | required | Features in the columns of the fitting sample. |

**Returns.** An array of shape `(rows, n_classes)` with rows summing to one.

### `fit_softmax`

```python
def fit_softmax(features: np.ndarray, target: np.ndarray, n_classes: int,
                penalty: float = 1.0, pseudo: float = 0.05,
                max_iter: int = 500) -> SoftmaxModel
```

`fit_softmax` fits a multinomial logistic regression by penalized maximum likelihood. The objective is the negative log-likelihood of `target`, plus `penalty / 2` times the squared norm of the coefficients of the standardized features, plus `pseudo` observations of every class at the mean of the features. The pseudo-observations keep the probability of a class absent from the sample positive. The intercepts carry no penalty. Constant features are centered and left unscaled. The optimizer is L-BFGS-B, started from zero coefficients and the logarithms of the smoothed class shares.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `features` | array of shape `(n, d)` | required | Features of the units. |
| `target` | integer array of shape `(n,)` | required | Class of every unit, between `0` and `n_classes - 1`. |
| `n_classes` | `int` | required | Number of classes. |
| `penalty` | `float` | `1.0` | Weight of the ridge penalty on the coefficients. A larger penalty shrinks the fitted probabilities toward the class shares. |
| `pseudo` | `float` | `0.05` | Number of pseudo-observations of every class at the mean of the features. |
| `max_iter` | `int` | `500` | Largest number of iterations of the optimizer. |

**Returns.** A `SoftmaxModel` holding the point reached by the optimizer.

**Raises.** `ValueError` unless `features` is a matrix with one row per target value; `ValueError` for an empty sample; `ValueError` for a target value outside `0, ..., n_classes - 1`.

## `ibstrata.stratify`

The module holds the person-level data of a design, the encoders which turn pre-treatment features into strata, cross-fitting, the stratified estimates of the Tian-Pearl bounds and the intervals. Data come from a design with randomized arms: `m` forced arms, each setting one treatment, and one free-choice arm. A stratifier is an encoder from pre-treatment features to soft memberships `P(t | person)`. The encoder is fitted on one part of the persons and applied to the other part; the stratified margins of the other part give valid bounds for the population (Proposition 4 of the method). Two estimates follow: the plug-in bounds at the margins of the strata, and the bounds with the binding term of every stratum selected out of fold (Proposition 5 of the method), whose fold bounds are averaged.

The entries follow the order of the source: the design data, relevance weights and models, the encoders, cross-fitting and plug-in estimates, intervals, the terms of the bounds, the estimates with terms selected out of fold, and the strata defined by pairs of terms.

### `Design`

```python
@dataclass
class Design:
    arm: np.ndarray
    x: np.ndarray
    y: np.ndarray
    features: np.ndarray
    m: int = 2
    n_y: int = 2
    pi: np.ndarray | None = None
    groups: dict[str, np.ndarray] = field(default_factory=dict)
```

`Design` holds the person-level data of a randomized design with forced arms and a free-choice arm. Every estimator of `ibstrata.stratify`, `ibstrata.strata`, `ibstrata.selection`, `ibstrata.latent` and `ibstrata.choice` reads a `Design`. Construction converts `arm`, `x` and `y` to integer arrays and `features` to a floating-point array.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `arm` | integer array of shape `(n,)` | required | Design arm of every person: `j` for the forced arm of treatment `j`, and `m` for the free-choice arm. |
| `x` | integer array of shape `(n,)` | required | Received treatment: the treatment of the arm in a forced arm, the chosen treatment in the free-choice arm. |
| `y` | integer array of shape `(n,)` | required | Outcome of every person. |
| `features` | array of shape `(n, d)` | required | Pre-treatment covariates of every person. |
| `m` | `int` | `2` | Number of treatment values. |
| `n_y` | `int` | `2` | Number of outcome values. |
| `pi` | array of shape `(m + 1,)` or `None` | `None` | Allocation probabilities of the arms, forced arms in treatment order and the free-choice arm last. `None` takes the shares of the arms among the persons. |
| `groups` | dictionary from `str` to array of shape `(n,)` | empty dictionary | Further variables of the persons under names chosen by the caller. `subset` carries the variables along; no estimator of the package reads `groups`. |

**Raises.** `ValueError` unless `x` and `y` hold one value per person and `features` one row per person; `ValueError` when the received treatment of a person in a forced arm differs from the arm.

**Statistical meaning.** The estimators assume random allocation to the arms with the probabilities `pi`, independent of the covariates, the choice and the potential outcomes. The functions of `ibstrata.selection` with an argument `weights` cover allocation probabilities which depend on the covariates.

#### `Design.n`

```python
@property
def n(self) -> int
```

`n` is the number of persons.

#### `Design.n_cells`

```python
@property
def n_cells(self) -> int
```

`n_cells` is the number of cells of the arm-augmented outcome, `2 * m * n_y`.

#### `Design.cell`

```python
def cell(self) -> np.ndarray
```

`cell` returns the cell of the arm-augmented outcome `V = (S, X, Y)` of every person, in the layout of `ibstrata.bounds.arms`: `arm * n_y + y` in a forced arm and `m * n_y + x * n_y + y` in the free-choice arm.

**Returns.** An integer array of shape `(n,)`. For a binary design the cells run from 0 to 7 as in the table of the section "The arm-augmented outcome".

#### `Design.relevance`

```python
def relevance(self) -> np.ndarray
```

`relevance` returns the point-mass relevance distributions of the persons: one row per person with a one in the observed cell.

**Returns.** An array of shape `(n, n_cells)`.

#### `Design.subset`

```python
def subset(self, idx: np.ndarray) -> Design
```

`subset` returns the design of some persons.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `idx` | integer array or Boolean array of shape `(n,)` | required | Indices of the persons to keep, or a mask of the persons to keep. |

**Returns.** A new `Design` with the selected rows of `arm`, `x`, `y`, `features` and of every entry of `groups`, and with the `m`, `n_y` and `pi` of the design of the call. The allocation probabilities are carried over unchanged.

#### `Design.margins`

```python
def margins(self, weights: np.ndarray | None = None, alpha: float = 0.0) -> Margins
```

`margins` returns the weighted margins of the persons. The experimental row `j` is the weighted distribution of the outcome in the forced arm of treatment `j`; the observational table is the weighted joint distribution of the chosen treatment and the outcome in the free-choice arm.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `weights` | array of shape `(n,)` or `None` | `None` | Weight of every person, for example the memberships in one stratum. `None` gives every person the weight one. |
| `alpha` | `float` | `0.0` | Dirichlet pseudo-count added to every cell of every forced arm and of the free-choice arm. |

**Returns.** A `Margins` object with default labels.

**Raises.** `ValueError` when a forced arm or the free-choice arm carries no weight and `alpha` is zero.

**Statistical meaning.** The margins are sample proportions, valid estimates of the population margins under random allocation. Estimated margins can be incompatible; `project_compatible` repairs the margins.

### `smoothed_relevance`

```python
def smoothed_relevance(data: Design, smoother: np.ndarray, alpha: float = 0.5,
                       balanced: bool = True) -> np.ndarray
```

`smoothed_relevance` returns the relevance distributions `P(V | a)` for the values `a` of a smoothed variable. With `balanced=True` the distribution of a value is assembled from the design: `pi[s]` times the distribution of the observed cell in arm `s`, estimated from the persons of arm `s` linked to the value. Random imbalance of the arms among the neighbors therefore stays out of the relevance variable; the result is the `q_c` of Theorem 1 of the method. With `balanced=False` the distribution of a value is the average of the point-mass distributions of the persons linked to the value.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons with the observed cells. |
| `smoother` | array of shape `(n, A)` | required | `smoother[i, a]` links person `i` to value `a`, for example the output of `knn_smoother`. The function scales every column to sum to one. |
| `alpha` | `float` | `0.5` | Pseudo-count added to every cell of an arm before the normalization within the arm, on the scale of the column weights (the weights of all persons linked to a value sum to one). Used with `balanced=True`. |
| `balanced` | `bool` | `True` | `True` assembles the arms with the design probabilities; `False` averages the observed cells directly. |

**Returns.** An array of shape `(A, n_cells)`; every row is a distribution over `V`.

### `relevance_weights`

```python
def relevance_weights(data: Design, columns: np.ndarray | None = None,
                      max_levels: int = 10) -> np.ndarray
```

`relevance_weights` returns one weight per feature: `max(0, I(F; V) - bias)`, the mutual information in nats between the feature `F` and the observed cell of the arm-augmented outcome `V`, less the Miller-Madow bias `(|F| - 1)(|V| - 1) / (2 n)` with `|F|` the number of levels of the feature and `|V|` the number of observed cells. A feature with more than `max_levels` distinct values is cut into quantile bins.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons with features and observed cells. |
| `columns` | integer array or `None` | `None` | Columns of `data.features` to weight. `None` weights all columns. |
| `max_levels` | `int` | `10` | Largest number of levels of a feature before binning, and the largest number of quantile bins. |

**Returns.** An array with one nonnegative weight per selected column. A feature without information about `V` beyond the bias gets the weight zero.

**Statistical meaning.** The weights rank the features by the dependence with the arm-augmented outcome in the sample of the call. An encoder which reads the weights uses the outcomes of the fitting persons, the reason for fitting encoders out of fold.

### `choose_neighbors`

```python
def choose_neighbors(data: Design, columns: np.ndarray | None = None,
                     candidates: Sequence[int] = (5, 10, 15, 20, 30, 45, 60)) -> int
```

`choose_neighbors` returns the neighborhood size with the largest leave-one-out log-likelihood of the observed cells of `V`, computed by `loo_log_likelihood` of `ibstrata.mib`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons with features and observed cells. |
| `columns` | integer array or `None` | `None` | Columns of `data.features` entering the distances. `None` takes all columns. |
| `candidates` | sequence of `int` | `(5, 10, 15, 20, 30, 45, 60)` | Neighborhood sizes to compare. Candidates at or over the number of persons are left out; at least one candidate under the number of persons is needed. |

**Returns.** The chosen candidate as an `int`, the first one among equals.

**Raises.** `ValueError` of NumPy (argmax of an empty sequence) when every candidate is at or over the number of persons.

### `Encoder`

```python
class Encoder(Protocol):
```

`Encoder` is the protocol of a stratifier: any object with the two methods of the protocol serves as an encoder in `crossfit`, `honest_bounds` and `out_of_fold_memberships`.

#### `Encoder.fit`

```python
def fit(self, data: Design) -> Encoder
```

`fit` fits the encoder on the persons of `data` and returns the encoder.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Fitting persons. |

#### `Encoder.memberships`

```python
def memberships(self, data: Design) -> np.ndarray
```

`memberships` returns the memberships of the persons of `data` in the strata of the fitted encoder.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons to assign; an encoder reads the features. |

**Returns.** An array of shape `(data.n, k)` with rows summing to one.

### `LogisticRelevance`

```python
@dataclass
class LogisticRelevance:
    penalty: float = 1.0
    feature_columns: np.ndarray | None = None
    _models: list[SoftmaxModel] | None = None
    _shape: tuple[int, int] = (2, 2)
    _pi: np.ndarray | None = None
```

`LogisticRelevance` is the relevance model by regression. Within every design arm a multinomial logistic regression (`fit_softmax`) predicts the observed cell from the features: the outcome in a forced arm and the pair of chosen treatment and outcome in the free-choice arm. The arms are assembled with the design probabilities into `q_c(s, x, y) = pi_s P(x, y | s, c)`.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `penalty` | `float` | `1.0` | Ridge penalty of every regression, passed to `fit_softmax`. |
| `feature_columns` | integer array or `None` | `None` | Columns of the features the model reads. `None` takes all columns. |

#### `LogisticRelevance.fit`

```python
def fit(self, data: Design) -> LogisticRelevance
```

`fit` fits one regression per design arm on the persons of the arm and stores the allocation probabilities `data.pi`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Fitting persons, with any number of treatment and outcome values. |

**Returns.** The fitted model.

**Raises.** `ValueError` when a design arm of positive allocation probability holds no person. An arm of allocation probability zero, the free-choice arm of a two-arm design, gets no regression, and the fitted distributions give its cells the probability zero.

#### `LogisticRelevance.predict`

```python
def predict(self, data: Design) -> np.ndarray
```

`predict` returns the fitted distributions of the arm-augmented outcome in the layout of `ibstrata.bounds.arms`. The fitted probabilities are floored at `1e-12` and every row is scaled to sum to one.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons to predict; the model reads the features. |

**Returns.** An array of shape `(data.n, n_cells)`. The cells of arm `s` sum to the allocation probability `pi[s]` of the fitting design.

#### `LogisticRelevance.effect`

```python
def effect(self, data: Design, x: int = 1, y: int = 1) -> np.ndarray
```

`effect` returns the fitted effect `P(Y_x = y | c) - P(Y_{x'} = y | c)` of a binary treatment, the difference of the fitted probabilities of the two forced arms.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons to predict. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |

**Returns.** An array of shape `(data.n,)`.

### `BottleneckEncoder`

```python
@dataclass
class BottleneckEncoder:
    k: int = 3
    neighbors: int | None = None
    betas: Sequence[float] = tuple(np.geomspace(0.5, 3000, 50))
    seed: int = 0
    feature_columns: np.ndarray | None = None
    balanced: bool = True
    alpha: float = 0.05
    weighted: bool = True
    relevance: str = "neighbors"
    penalty: float = 1.0
    _train: np.ndarray | None = None
    _enc: np.ndarray | None = None
    _k_nn: int = 15
    _wf: np.ndarray | None = None
    _model: LogisticRelevance | None = None
    _sol: ib.IBSolution | None = None
```

`BottleneckEncoder` is the single-variable bottleneck on estimated relevance distributions; the relevance variable is the arm-augmented outcome. `relevance` names the relevance model. `"neighbors"` smooths the observed cells over the nearest neighbors in feature space (`knn_smoother` and `smoothed_relevance`), and a new person receives the average assignment of the nearest fitting persons. `"logistic"` fits `LogisticRelevance`, and a new person is assigned by the stationary equation of the bottleneck at the fitted distribution of the person (`ibstrata.ib.encode`). The encoder keeps the solution at the end of the annealing schedule: the last solution of the path with at most `k` strata.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `k` | `int` | `3` | Largest number of strata. |
| `neighbors` | `int` or `None` | `None` | Number of neighbors of the smoother. `None` takes `max(10, round(sqrt(n)))`; a given value is capped at the number of fitting persons. Used with `relevance="neighbors"`. |
| `betas` | sequence of `float` | 50 values from 0.5 to 3000 in geometric steps | Annealing schedule. |
| `seed` | `int` | `0` | Seed of the annealing. |
| `feature_columns` | integer array or `None` | `None` | Columns of the features the encoder reads. `None` takes all columns. |
| `balanced` | `bool` | `True` | Assembly of the smoothed relevance with the design probabilities, as in `smoothed_relevance`. Used with `relevance="neighbors"`. |
| `alpha` | `float` | `0.05` | Pseudo-count of `smoothed_relevance`. Used with `relevance="neighbors"`. |
| `weighted` | `bool` | `True` | `True` weights the features in the distances by `relevance_weights`; when all weights are zero the distances use equal weights. Used with `relevance="neighbors"`. |
| `relevance` | `str` | `"neighbors"` | Relevance model: `"neighbors"` or `"logistic"`. |
| `penalty` | `float` | `1.0` | Ridge penalty of the logistic relevance model. Used with `relevance="logistic"`. |

#### `BottleneckEncoder.fit`

```python
def fit(self, data: Design) -> BottleneckEncoder
```

`fit` estimates the relevance distributions of the fitting persons and runs `ibstrata.ib.anneal` with the cap `k` and the seed of the encoder.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Fitting persons. |

**Returns.** The fitted encoder.

**Raises.** `ValueError` for a value of `relevance` other than `"neighbors"` and `"logistic"`; the errors of `LogisticRelevance.fit` and of `knn_smoother`.

#### `BottleneckEncoder.memberships`

```python
def memberships(self, data: Design) -> np.ndarray
```

`memberships` returns the memberships of the persons of `data` in the strata of the fitted encoder.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons to assign. |

**Returns.** An array of shape `(data.n, strata)` with rows summing to one and at most `k` columns: the strata with positive probability at the fitted solution. The memberships are soft.

### `ReachPracticeEncoder`

```python
@dataclass
class ReachPracticeEncoder:
    access_columns: np.ndarray
    practice_columns: np.ndarray
    k_a: int = 2
    k_m: int = 2
    neighbors: int | None = None
    betas: Sequence[float] = tuple(np.geomspace(0.5, 3000, 50))
    seed: int = 0
    weighted: bool = True
    starts: int = 1
    split: str = "first"
    _fa: np.ndarray | None = None
    _fm: np.ndarray | None = None
    _wa: np.ndarray | None = None
    _wm: np.ndarray | None = None
    _k_nn: int = 15
    _sol: object = None
```

`ReachPracticeEncoder` forms reach regimes from the access features and practice regimes from the practice features with `ReachPracticeBottleneck`; the strata are the combinations of a reach regime and a practice regime. The relevance distribution of a person is the point mass on the observed cell.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `access_columns` | integer array | required | Columns of the access features. |
| `practice_columns` | integer array | required | Columns of the practice features. |
| `k_a` | `int` | `2` | Largest number of reach regimes. |
| `k_m` | `int` | `2` | Largest number of practice regimes. |
| `neighbors` | `int` or `None` | `None` | Number of neighbors of both smoothers. `None` takes `max(10, round(sqrt(n)))`; a given value is capped at the number of fitting persons. |
| `betas` | sequence of `float` | 50 values from 0.5 to 3000 in geometric steps | Annealing schedule. |
| `seed` | `int` | `0` | Seed of the annealing. |
| `weighted` | `bool` | `True` | `True` weights the features of each group in the distances by `relevance_weights`. |
| `starts` | `int` | `1` | Number of runs of the annealing: the first with `seed`, run `j` with the seed sequence `(seed, j)`. The fit keeps the solution with the smallest value of the objective (`RPRSolution.lagrangian`) at the end of the schedule. A value below 1 raises `ValueError`. |
| `split` | `str` | `"first"` | Rule of the annealing for the regimes copied when the cap binds, passed to `ReachPracticeBottleneck.anneal`: `"first"` (the rule of 0.7.0) or `"best"`. |

#### `ReachPracticeEncoder.fit`

```python
def fit(self, data: Design) -> ReachPracticeEncoder
```

`fit` builds the two nearest-neighbor smoothers, runs `ReachPracticeBottleneck.anneal` with the caps `k_a` and `k_m` `starts` times and keeps the solution at the end of the schedule with the smallest value of the objective. With `starts = 1` the fit equals the fit of 0.7.0.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Fitting persons. |

**Returns.** The fitted encoder.

#### `ReachPracticeEncoder.regime_memberships`

```python
def regime_memberships(self, data: Design) -> tuple[np.ndarray, np.ndarray]
```

`regime_memberships` returns the memberships of the persons in the reach regimes and in the practice regimes: the average assignment of the nearest fitting persons in the access features and in the practice features.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons to assign. |

**Returns.** A tuple of two arrays of shapes `(data.n, K_A)` and `(data.n, K_M)`.

#### `ReachPracticeEncoder.memberships`

```python
def memberships(self, data: Design) -> np.ndarray
```

`memberships` returns the memberships in the product strata, the products of the two regime memberships.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons to assign. |

**Returns.** An array of shape `(data.n, K_A * K_M)`; column `t_A * K_M + t_M` holds the combination of reach regime `t_A` and practice regime `t_M`.

### `FixedEncoder`

```python
@dataclass
class FixedEncoder:
    rule: Callable[[Design], np.ndarray]
```

`FixedEncoder` is a stratifier given by a known function of the features: regimes known in a simulation, clusters fitted elsewhere, or a single stratum.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `rule` | callable from `Design` to array | required | Function returning an integer label per person, an array of shape `(n,)`, or a membership matrix of shape `(n, k)`. |

#### `FixedEncoder.fit`

```python
def fit(self, data: Design) -> FixedEncoder
```

`fit` returns the encoder unchanged; the rule needs no fitting.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Ignored. |

#### `FixedEncoder.memberships`

```python
def memberships(self, data: Design) -> np.ndarray
```

`memberships` applies the rule to the persons of `data`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons to assign. |

**Returns.** A membership matrix returned by the rule as given, or one-hot memberships for labels, with as many columns as the largest label among the persons of `data` plus one.

### `KMeansEncoder`

```python
@dataclass
class KMeansEncoder:
    k: int = 3
    starts: int = 10
    seed: int = 0
    weighted: bool = False
    _centers: np.ndarray | None = None
    _scale: np.ndarray | None = None
```

`KMeansEncoder` clusters the features by k-means: Lloyd iterations from several random starts, keeping the start with the smallest within-cluster sum of squares. With `weighted=False` the clusters ignore the outcome: the comparison stratifier without relevance. With `weighted=True` every feature is scaled by the square root of the relevance weight of the feature, so squared distances weight the features as the nearest-neighbor smoother of the bottleneck does.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `k` | `int` | `3` | Number of clusters. |
| `starts` | `int` | `10` | Number of random starts; every start draws `k` persons as centers. |
| `seed` | `int` | `0` | Seed of the starts. |
| `weighted` | `bool` | `False` | `True` scales the features by the square roots of `relevance_weights`; when all weights are zero the features stay unscaled. |

#### `KMeansEncoder.fit`

```python
def fit(self, data: Design) -> KMeansEncoder
```

`fit` computes the scaling of the features (with `weighted=True`) and the cluster centers.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Fitting persons, at least `k`. |

**Returns.** The fitted encoder.

#### `KMeansEncoder.memberships`

```python
def memberships(self, data: Design) -> np.ndarray
```

`memberships` assigns every person to the nearest center.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons to assign. |

**Returns.** One-hot memberships of shape `(data.n, k)`.

### `FittedKMeansEncoder`

```python
@dataclass
class FittedKMeansEncoder:
    k: int = 3
    starts: int = 10
    seed: int = 0
    penalty: float = 1.0
    _centers: np.ndarray | None = None
    _model: LogisticRelevance | None = None
```

`FittedKMeansEncoder` clusters the fitted distributions of the arm-augmented outcome from the logistic relevance model by k-means with the squared Euclidean distance.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `k` | `int` | `3` | Number of clusters. |
| `starts` | `int` | `10` | Number of random starts. |
| `seed` | `int` | `0` | Seed of the starts. |
| `penalty` | `float` | `1.0` | Ridge penalty of the logistic relevance model. |

#### `FittedKMeansEncoder.fit`

```python
def fit(self, data: Design) -> FittedKMeansEncoder
```

`fit` fits `LogisticRelevance(penalty)` on all features and clusters the fitted distributions of the fitting persons.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Fitting persons. |

**Returns.** The fitted encoder.

#### `FittedKMeansEncoder.memberships`

```python
def memberships(self, data: Design) -> np.ndarray
```

`memberships` assigns every person to the center nearest to the fitted distribution of the person.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons to assign. |

**Returns.** One-hot memberships of shape `(data.n, k)`.

### `EffectQuantileEncoder`

```python
@dataclass
class EffectQuantileEncoder:
    k: int = 3
    x: int = 1
    y: int = 1
    penalty: float = 1.0
    _cuts: np.ndarray | None = None
    _model: LogisticRelevance | None = None
```

`EffectQuantileEncoder` forms quantile groups of the fitted effect `P(Y_x = y | c) - P(Y_{x'} = y | c)` from the logistic relevance model: a summary of the features through one predicted quantity.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `k` | `int` | `3` | Number of quantile groups. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |
| `penalty` | `float` | `1.0` | Ridge penalty of the logistic relevance model. |

#### `EffectQuantileEncoder.fit`

```python
def fit(self, data: Design) -> EffectQuantileEncoder
```

`fit` fits `LogisticRelevance(penalty)` and takes the quantiles `1 / k, ..., (k - 1) / k` of the fitted effects of the fitting persons as cut points.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Fitting persons of a design with a binary treatment. |

**Returns.** The fitted encoder.

#### `EffectQuantileEncoder.memberships`

```python
def memberships(self, data: Design) -> np.ndarray
```

`memberships` assigns every person to the group of the fitted effect of the person.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons to assign. |

**Returns.** One-hot memberships of shape `(data.n, k)`; group 0 holds the smallest effects.

### `StratifiedEstimate`

```python
@dataclass
class StratifiedEstimate:
    bounds: BinaryBounds
    folds: list[BinaryBounds]
    incompatible_strata: int
    strata: int
```

`StratifiedEstimate` is the result of `honest_bounds`: the cross-fitted stratified bounds with the details of the folds.

| Field | Type | Meaning |
|---|---|---|
| `bounds` | `BinaryBounds` | The estimate of the bounds on PNS, PN and PS. |
| `folds` | list of `BinaryBounds` | The bounds of every fold in the mode `"fold"`; a list with the single estimate in the mode `"pooled"`. |
| `incompatible_strata` | `int` | Number of strata with incompatible estimated margins, summed over the folds in the mode `"fold"`. |
| `strata` | `int` | Number of strata after the pooling of small strata; the largest number over the folds in the mode `"fold"`. |

### `pool_small_strata`

```python
def pool_small_strata(memberships: np.ndarray, min_weight: float) -> np.ndarray
```

`pool_small_strata` merges the strata whose expected size, the column sum of the memberships, lies under `min_weight` persons into one stratum, and merges the pooled stratum into the largest stratum when the pooled stratum is still too small. Merging is a coarsening, so the stratified bounds stay valid (Proposition 1 of the method).

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `memberships` | array of shape `(n, k)` | required | Memberships of the persons. |
| `min_weight` | `float` | required | Smallest expected size of a stratum in persons. |

**Returns.** A membership array with `n` rows. Without a small stratum the memberships come back unchanged. Otherwise the strata at or over `min_weight` keep the order of the columns and the pooled stratum is the last column; when every stratum is small the result is one stratum holding all persons.

### `fold_labels`

```python
def fold_labels(data: Design, folds: int = 2, seed: int = 0) -> np.ndarray
```

`fold_labels` returns the fold of every person, balanced within the design arms: the persons of every arm are shuffled and dealt to the folds in turn, so the sizes of the folds within an arm differ by at most one. The folds equal the folds `crossfit` draws with the same `seed`, for use with strata fixed in advance.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons to split. |
| `folds` | `int` | `2` | Number of folds. |
| `seed` | `int` | `0` | Seed of the shuffle. |

**Returns.** An integer array of shape `(n,)` with the labels `0, ..., folds - 1`.

### `CrossFit`

```python
@dataclass
class CrossFit:
    encoders: list
    maps: list[np.ndarray]
    k: int
```

`CrossFit` holds the fold encoders of `crossfit` with the strata mapped onto common labels.

| Field | Type | Meaning |
|---|---|---|
| `encoders` | list of encoders | `encoders[f]` is fitted without the persons of fold `f` and assigns the persons of fold `f`. |
| `maps` | list of integer arrays | `maps[f][t]` is the common label of stratum `t` of encoder `f`. |
| `k` | `int` | Number of common labels. |

#### `CrossFit.memberships`

```python
def memberships(self, data: Design, fold_of: np.ndarray) -> np.ndarray
```

`memberships` returns the out-of-fold memberships: every person is assigned by the encoder fitted without the fold of the person, on the common labels.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | The persons of the cross-fit. |
| `fold_of` | integer array of shape `(n,)` | required | Fold of every person, as returned by `crossfit`. |

**Returns.** An array of shape `(n, k)` with rows summing to one.

#### `CrossFit.training_memberships`

```python
def training_memberships(self, data: Design, fold_of: np.ndarray) -> list[np.ndarray]
```

`training_memberships` returns, for every fold encoder, the memberships of the persons the encoder was fitted on, in the common labels. The result is the argument `train_memberships` of `selected_term_bounds`, `selected_stratum_bounds`, `stratum_scores` and `stratum_term_bounds`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | The persons of the cross-fit. |
| `fold_of` | integer array of shape `(n,)` | required | Fold of every person. |

**Returns.** A list with one array of shape `(n, k)` per fold. In element `f` the rows of the persons outside fold `f` hold the memberships under encoder `f`, and the rows of the persons of fold `f` are zero.

### `crossfit`

```python
def crossfit(data: Design, encoder: Encoder, folds: int = 2, seed: int = 0,
             align: bool = True) -> tuple[CrossFit, np.ndarray]
```

`crossfit` fits one encoder per fold on the persons of the other folds and aligns the strata of the fold encoders. Every fold encoder is a deep copy of `encoder`, so the object passed stays unfitted. Alignment matches the strata of every encoder to the strata of the first encoder by the agreement of the memberships over all persons (Hungarian assignment on `sum_i P_0(t | i) P_f(t' | i)`); a stratum without a partner gets a separate label. Merging matched strata is a coarsening of the stratifier indexed by the fold, so the bounds stay valid; the map uses the features of the persons through the fitted encoders only.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons to split and to fit on. |
| `encoder` | encoder | required | Template of the fold encoders, an object with `fit` and `memberships`. |
| `folds` | `int` | `2` | Number of folds. |
| `seed` | `int` | `0` | Seed of the folds, as in `fold_labels`. |
| `align` | `bool` | `True` | `True` maps the strata of the fold encoders onto common labels. `False` gives the strata of every fold encoder separate labels, so `k` is the sum of the numbers of strata. |

**Returns.** A tuple `(cross_fit, fold_of)`: the `CrossFit` object and the fold of every person, an integer array of shape `(n,)`.

**Statistical meaning.** The memberships of a person come from an encoder fitted without the outcome of the person, the condition under which stratified bounds on the fold are valid for any encoder (Proposition 4 of the method).

### `out_of_fold_memberships`

```python
def out_of_fold_memberships(data: Design, encoder: Encoder, folds: int = 2,
                            seed: int = 0, align: bool = True) -> np.ndarray
```

`out_of_fold_memberships` returns the memberships of every person from the encoder fitted without the fold of the person, on strata aligned across the folds: `crossfit` followed by `CrossFit.memberships`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons to split and to fit on. |
| `encoder` | encoder | required | Template of the fold encoders. |
| `folds` | `int` | `2` | Number of folds. |
| `seed` | `int` | `0` | Seed of the folds. |
| `align` | `bool` | `True` | Alignment of the strata, as in `crossfit`. |

**Returns.** An array of shape `(n, k)` with rows summing to one.

### `stratified_from_memberships`

```python
def stratified_from_memberships(data: Design, memberships: np.ndarray, x: int = 1,
                                y: int = 1, alpha: float = 0.5, min_weight: float = 5.0,
                                bias_correction: int = 0, seed: int = 0,
                                project: bool = False
                                ) -> tuple[BinaryBounds, int, int]
```

`stratified_from_memberships` returns the plug-in estimate of the stratified Tian-Pearl bounds for fixed memberships. Small strata are pooled with `pool_small_strata`, the weight of a stratum is the mean membership, the margins of a stratum are `data.margins` with the memberships as weights, and `stratified_tian_pearl` combines the strata. With `bias_correction = B > 0` every endpoint is corrected by the bootstrap, `2 * estimate - mean over B resamples`, with the memberships held fixed and the persons resampled within the arms; a corrected lower endpoint is cut at zero and a corrected upper endpoint at one.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons of a design with a binary treatment and a binary outcome. |
| `memberships` | array of shape `(n, k)` | required | Memberships of the persons, fixed in advance or fitted without the fold of the person. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |
| `alpha` | `float` | `0.5` | Dirichlet pseudo-count per cell of the margins of every stratum. A positive value keeps the margins of a stratum defined when a design arm carries no weight in the stratum. |
| `min_weight` | `float` | `5.0` | Smallest expected size of a stratum; smaller strata are pooled. |
| `bias_correction` | `int` | `0` | Number of bootstrap resamples of the correction; zero gives the estimate without correction. |
| `seed` | `int` | `0` | Seed of the bootstrap of the correction. |
| `project` | `bool` | `False` | `True` replaces the incompatible margins of a stratum by the projection of `project_compatible`, weighted by the membership weight of the stratum in every arm. |

**Returns.** A tuple `(bounds, incompatible, strata)`: the `BinaryBounds` estimate (method `"stratified Tian-Pearl"`, or `"bias-corrected stratified Tian-Pearl"` with the correction), the number of strata with incompatible estimated margins and the number of strata after pooling.

**Raises.** `ValueError` from `Design.margins` when `alpha` is zero and a stratum carries no weight in a design arm; `ValueError` from `tian_pearl` for a design of another size.

**Statistical meaning.** The estimate is a plug-in: the bounds at estimated stratum margins. For memberships fixed without the outcomes of the persons the target is a valid stratified bound. The endpoints are maxima and minima of estimated terms and carry the drift of estimated maxima and minima; in the test suite the upper endpoint falls under the population endpoint on average when the upper terms are tied. The function returns no interval; `selected_term_bounds` and `stratum_term_bounds` give estimates without the drift, with intervals.

### `honest_bounds`

```python
def honest_bounds(data: Design, encoder: Encoder, x: int = 1, y: int = 1, folds: int = 2,
                  seed: int = 0, alpha: float = 0.5, min_weight: float = 5.0,
                  mode: str = "pooled", bias_correction: int = 0) -> StratifiedEstimate
```

`honest_bounds` returns cross-fitted stratified Tian-Pearl bounds in one call. In the mode `"pooled"` every person receives the memberships of the encoder fitted without the fold of the person (`out_of_fold_memberships`), and one set of stratified bounds is computed on the whole sample with `stratified_from_memberships`. In the mode `"fold"` the encoder is fitted for each fold on the other folds, the bounds are computed on the fold alone, and the fold bounds are averaged (Proposition 4 of the method).

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons of a design with a binary treatment and a binary outcome. |
| `encoder` | encoder | required | Stratifier to cross-fit. The mode `"pooled"` fits deep copies and leaves the object unfitted; the mode `"fold"` fits the object passed, fold after fold. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |
| `folds` | `int` | `2` | Number of folds. |
| `seed` | `int` | `0` | Seed of the folds and of the bootstrap of the bias correction; fold `f` of the mode `"fold"` uses the seed `seed + f` for the correction. |
| `alpha` | `float` | `0.5` | Dirichlet pseudo-count per cell of every stratum. |
| `min_weight` | `float` | `5.0` | Smallest expected size of a stratum; smaller strata are pooled, a coarsening. |
| `mode` | `str` | `"pooled"` | `"pooled"` or `"fold"`. |
| `bias_correction` | `int` | `0` | Number of bootstrap resamples of the bias correction of `stratified_from_memberships`. |

**Returns.** A `StratifiedEstimate`. The bounds carry the method `"stratified Tian-Pearl"` in the mode `"pooled"` and `"honest stratified Tian-Pearl"` in the mode `"fold"`.

**Raises.** `ValueError` for a mode other than `"pooled"` and `"fold"`.

**Statistical meaning.** The estimate is a plug-in with strata fitted out of fold, so the target is a valid stratified bound; the statement of `stratified_from_memberships` on the drift of the endpoints applies. The function returns no interval.

### `plain_bounds`

```python
def plain_bounds(data: Design, x: int = 1, y: int = 1, alpha: float = 0.5,
                 project: bool = False) -> BinaryBounds
```

`plain_bounds` returns the Tian-Pearl bounds without strata from the pooled margins of the sample, `data.margins(alpha=alpha)`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons of a design with a binary treatment and a binary outcome. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |
| `alpha` | `float` | `0.5` | Dirichlet pseudo-count per cell of the margins. With the default the result differs slightly from `tian_pearl(data.margins())`; `alpha=0.0` gives the bounds at the sample proportions. |
| `project` | `bool` | `False` | `True` projects incompatible margins onto the compatible set with `project_compatible`, weighted by the sizes of the arms. |

**Returns.** A `BinaryBounds` object. The function evaluates one stratum with `stratified_tian_pearl`, so the method label is `"stratified Tian-Pearl"`.

**Statistical meaning.** The result is the plug-in estimate of the bounds without covariates. `simultaneous_interval` gives the interval for the same bounds.

### `bootstrap`

```python
def bootstrap(data: Design, estimator: Callable[[Design], BinaryBounds], reps: int = 200,
              seed: int = 0, quantity: str = "pns") -> np.ndarray
```

`bootstrap` returns the endpoints of one quantity over bootstrap resamples. Every resample draws the persons of each design arm with replacement, keeping the size of the arm, and applies `estimator` to the resampled design.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons to resample. |
| `estimator` | callable from `Design` to `BinaryBounds` | required | Estimator applied to every resample, for example `plain_bounds` or `lambda d: honest_bounds(d, encoder).bounds`. |
| `reps` | `int` | `200` | Number of resamples. |
| `seed` | `int` | `0` | Seed of the resampling. |
| `quantity` | `str` | `"pns"` | Field of `BinaryBounds` to collect: `"pns"`, `"pn"`, `"ps"`, `"pn_joint"` or `"ps_joint"`. |

**Returns.** An array of shape `(reps, 2)` with the lower endpoints in column 0 and the upper endpoints in column 1.

**Statistical meaning.** The standard deviations of the two columns estimate the standard errors of the endpoints and feed `imbens_manski`. The source attaches no coverage statement to intervals built from resampled plug-in bounds; the intervals with a stated level come from `selected_term_bounds`, `score_bounds` and `simultaneous_interval`.

### `imbens_manski`

```python
def imbens_manski(lower: float, upper: float, se_lower: float, se_upper: float,
                  level: float = 0.95) -> tuple[float, float]
```

`imbens_manski` returns the confidence interval for a partially identified parameter (Imbens and Manski, 2004): `[L - c se_L, U + c se_U]` with `c` solving `Phi(c + (U - L) / max(se_L, se_U)) - Phi(-c) = level`. The function finds `c` by bisection on `[0, 10]` and cuts the interval to `[0, 1]`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `lower` | `float` | required | Estimate `L` of the lower bound. |
| `upper` | `float` | required | Estimate `U` of the upper bound. |
| `se_lower` | `float` | required | Standard error of `L`. |
| `se_upper` | `float` | required | Standard error of `U`. |
| `level` | `float` | `0.95` | Confidence level. |

**Returns.** A tuple `(ci_lower, ci_upper)` inside `[0, 1]`. A negative width `U - L` counts as zero in the equation of `c`.

**Statistical meaning.** The interval targets the parameter inside the identified interval. The critical value moves between two limits: the two-sided normal value (1.96 at the level 0.95) for an identified interval of width zero, and the one-sided normal value (1.645 at the level 0.95) for an identified interval wide against the standard errors. The estimates enter as normal with the given standard errors.

### `pns_terms`

```python
def pns_terms(x: int = 1, y: int = 1, arms: str = "all") -> tuple[np.ndarray, np.ndarray]
```

`pns_terms` returns the coefficients of the four lower and the four upper terms of the Tian-Pearl PNS bounds on the arm-conditional cell probabilities of a binary design (the layout of `ibstrata.bounds.arms`, every arm normalized to one). The lower bound is the largest of the lower terms and the upper bound the smallest of the upper terms. With `P(y) = P(x, y) + P(x', y)`, the terms are:

| Index | Lower term | Upper term |
|---|---|---|
| 0 | `0` | `P(y_x)` |
| 1 | `P(y_x) - P(y_{x'})` | `P(y'_{x'})` |
| 2 | `P(y) - P(y_{x'})` | `P(x, y) + P(x', y')` |
| 3 | `P(y_x) - P(y)` | `P(y_x) - P(y_{x'}) + P(x, y') + P(x', y)` |

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |
| `arms` | `str` | `"all"` | Terms of the bounds: `"all"` for the Tian-Pearl terms of all design arms, `"forced"` for the terms of the two forced-treatment arms only, the Frechet bounds `max{0, P(y_x) - P(y_x')}` and `min{P(y_x), P(y'_x')}`, valid without the free-choice arm and without the assumption on the mode of assignment. |

**Returns.** A tuple `(lower, upper)` of two arrays of shape `(4, 8)`. Row `i` holds the coefficients of term `i` on the eight cells, so `lower @ p` and `upper @ p` give the values of the terms at a vector `p` of arm-conditional cell probabilities.

**Statistical meaning.** Every term is an affine function of the cell probabilities. A single lower term lies at or under the lower bound and a single upper term at or over the upper bound, the property on which the estimates with selected terms rest.

### `bound_terms`

```python
def bound_terms(quantity: str = "pns", x: int = 1, y: int = 1
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]
```

`bound_terms` returns the coefficients of the lower terms, of the upper terms and of the denominator of the Tian-Pearl bounds on PNS, PN or PS, on the arm-conditional cell probabilities of a binary design. For PNS the terms are the terms of `pns_terms`. For PN the terms bound the numerator `P(y'_{x'}, x, y)`: the lower terms `0` and `P(y) - P(y_{x'})`, the upper terms `P(x, y)` and `P(y'_{x'}) - P(x', y')`, with the denominator `P(x, y)`. For PS the terms bound the numerator `P(y_x, x', y')`: the lower terms `0` and `P(y_x) - P(y)`, the upper terms `P(x', y')` and `P(y_x) - P(x, y)`, with the denominator `P(x', y')`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `quantity` | `str` | `"pns"` | `"pns"`, `"pn"` or `"ps"`. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |

**Returns.** A tuple `(lower, upper, denominator)`. For `"pns"` the two arrays have the shape `(4, 8)` and the denominator is `None`. For `"pn"` and `"ps"` the two arrays have the shape `(2, 8)` and the denominator is an array of shape `(8,)` with a one in the conditioning cell of the free-choice arm.

**Raises.** `ValueError` for another value of `quantity`.

### `SelectedBounds`

```python
@dataclass
class SelectedBounds:
    lower: float
    upper: float
    se_lower: float
    se_upper: float
    ci_lower: float
    ci_upper: float
    avg_ci_lower: float
    avg_ci_upper: float
    fold_lower: list[float]
    fold_upper: list[float]
    strata: int
    fold_se_lower: list[float] = field(default_factory=list)
    fold_se_upper: list[float] = field(default_factory=list)
```

`SelectedBounds` is the result of `selected_term_bounds`: bounds with binding terms selected out of fold, with the intervals.

| Field | Type | Meaning |
|---|---|---|
| `lower` | `float` | Estimate of the lower bound, the average of the fold bounds. |
| `upper` | `float` | Estimate of the upper bound, the average of the fold bounds. |
| `se_lower` | `float` | Standard error of `lower`, treating the folds as independent. |
| `se_upper` | `float` | Standard error of `upper`, treating the folds as independent. |
| `ci_lower` | `float` | Lower end of the intersection of the fold intervals, each fold interval at the level `1 - (1 - level) / folds`. |
| `ci_upper` | `float` | Upper end of the intersection of the fold intervals. `ci_lower > ci_upper` marks an empty intersection. |
| `avg_ci_lower` | `float` | Lower end of the interval of Imbens and Manski built on `lower`, `upper` and the two standard errors. |
| `avg_ci_upper` | `float` | Upper end of the interval built on the averages. |
| `fold_lower` | list of `float` | Lower bound of every fold. |
| `fold_upper` | list of `float` | Upper bound of every fold. |
| `strata` | `int` | Largest number of strata of a fold after the merging of small strata. |
| `fold_se_lower` | list of `float` | Standard error of the lower bound of every fold; the default is an empty list. |
| `fold_se_upper` | list of `float` | Standard error of the upper bound of every fold; the default is an empty list. |

**Statistical meaning.** `ci_lower` and `ci_upper` cover the parameter with probability at least `level` whatever the dependence between the folds. `avg_ci_lower` and `avg_ci_upper` rest on standard errors which treat the folds as independent.

#### `SelectedBounds.fold_interval`

```python
def fold_interval(self, level: float = 0.95) -> tuple[float, float]
```

`fold_interval` returns the intersection of the fold intervals of Imbens and Manski at any level, each fold interval at the level `1 - (1 - level) / folds`, from the stored fold bounds and fold standard errors.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `level` | `float` | `0.95` | Level of the intersection. |

**Returns.** A tuple `(ci_lower, ci_upper)`. At the level of the call of `selected_term_bounds` the result equals the stored `ci_lower` and `ci_upper`.

### `selected_term_bounds`

```python
def selected_term_bounds(data: Design, memberships: np.ndarray, fold_of: np.ndarray,
                         train_memberships: Sequence[np.ndarray] | None = None,
                         x: int = 1, y: int = 1, min_arm: float = 2.0,
                         shrink: float = 20.0, boot: int = 200, seed: int = 0,
                         level: float = 0.95, quantity: str = "pns") -> SelectedBounds
```

`selected_term_bounds` estimates the stratified Tian-Pearl bounds on PNS, PN or PS with the binding term of every stratum selected out of fold. For every fold, the term of the lower bound and the term of the upper bound are selected within every stratum from the persons outside the fold, and the selected terms are evaluated at the stratum margins of the persons of the fold; the fold bounds are averaged. The selection reads the stratum proportions of the persons outside the fold, shrunk toward the pooled proportions of the same persons with the weight of `shrink` persons per design arm. Within a fold, strata are merged until every stratum holds at least `min_arm` persons (membership weight) of every design arm: the stratum with the smallest weight in an arm joins the stratum with the largest total weight.

For PN and PS the terms are the terms of the numerators `P(y'_{x'}, x, y)` and `P(y_x, x', y')`. The fold bounds divide the stratum-weighted selected terms by the stratum-weighted share of the conditioning cell in the free-choice arm of the fold, so numerator and denominator come from the persons of the fold.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons of a design with a binary treatment and a binary outcome. |
| `memberships` | array of shape `(n, k)` | required | Memberships of every person from an encoder fitted without the fold of the person (`CrossFit.memberships`), or fixed strata. |
| `fold_of` | integer array of shape `(n,)` | required | Fold of every person, with the labels `0, ..., folds - 1`. |
| `train_memberships` | sequence of arrays of shape `(n, k)` or `None` | `None` | Element `f` holds, in the rows of the persons outside fold `f`, the memberships under the encoder of fold `f` (`CrossFit.training_memberships`). `None` reads `memberships`, the case of strata fixed in advance. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |
| `min_arm` | `float` | `2.0` | Smallest membership weight of a stratum in every design arm of a fold; strata under the value are merged. |
| `shrink` | `float` | `20.0` | Weight, in persons per design arm, of the pooled proportions in the selection of the terms. |
| `boot` | `int` | `200` | Number of bootstrap resamples for the standard errors. A value at or under one gives standard errors of zero. |
| `seed` | `int` | `0` | Seed of the bootstrap. |
| `level` | `float` | `0.95` | Level of the intervals. |
| `quantity` | `str` | `"pns"` | `"pns"`, `"pn"` or `"ps"`. |

**Returns.** A `SelectedBounds` object. For PN and PS the estimates are left outside `[0, 1]` when the selected terms fall there, and an estimate is `nan` when the share of the conditioning cell in a fold is zero; the intervals are cut to `[0, 1]`.

**Raises.** `ValueError` unless the design has a binary treatment and a binary outcome; `ValueError` for an unknown `quantity`.

**Statistical meaning.** Every selection gives valid bounds, because a single term of a maximum lies under the maximum and a single term of a minimum over the minimum. Given the persons outside the fold, the fold bounds are smooth functions of sample proportions, so the estimates carry no drift of estimated maxima and minima. The standard errors of the fold bounds come from `boot` resamples of the persons of the fold within the design arms, with memberships and selections held fixed. Given the persons outside a fold, the interval of Imbens and Manski of the fold at the level `1 - (1 - level) / folds` covers the parameter with at least the same probability, so the intersection of the fold intervals (`ci_lower`, `ci_upper`) covers the parameter with probability at least `level` whatever the dependence between the folds. `stratum_term_bounds` in `ibstrata.selection` estimates the same target for PNS with standard errors in closed form.

### `StratumBounds`

```python
@dataclass
class StratumBounds:
    labels: list[int]
    share: float
    size: float
    lower: float
    upper: float
    se_lower: float
    se_upper: float
    boot_lower: tuple[float, float]
    boot_upper: tuple[float, float]
    half_width_lower: float
    half_width_upper: float
    fold_lower: list[float]
    fold_upper: list[float]
    terms_lower: list[int]
    terms_upper: list[int]
```

`StratumBounds` holds the PNS bounds of one stratum with binding terms selected out of fold, an element of the result of `selected_stratum_bounds`.

| Field | Type | Meaning |
|---|---|---|
| `labels` | list of `int` | Columns of the memberships merged into the stratum. |
| `share` | `float` | Mean membership of the stratum over all persons. |
| `size` | `float` | Summed membership of the stratum. |
| `lower` | `float` | Lower bound: the fold bounds averaged with the weights of the folds in the stratum. |
| `upper` | `float` | Upper bound, averaged in the same way. |
| `se_lower` | `float` | Bootstrap standard error of `lower`. |
| `se_upper` | `float` | Bootstrap standard error of `upper`. |
| `boot_lower` | tuple of two `float` | Percentile bootstrap interval of the lower endpoint. |
| `boot_upper` | tuple of two `float` | Percentile bootstrap interval of the upper endpoint. |
| `half_width_lower` | `float` | Half the length of `boot_lower`. |
| `half_width_upper` | `float` | Half the length of `boot_upper`. |
| `fold_lower` | list of `float` | Lower bound of the stratum in every fold. |
| `fold_upper` | list of `float` | Upper bound of the stratum in every fold. |
| `terms_lower` | list of `int` | Index of the selected lower term in every fold, a row of `pns_terms`. |
| `terms_upper` | list of `int` | Index of the selected upper term in every fold, a row of `pns_terms`. |

### `selected_stratum_bounds`

```python
def selected_stratum_bounds(data: Design, memberships: np.ndarray, fold_of: np.ndarray,
                            train_memberships: Sequence[np.ndarray] | None = None,
                            x: int = 1, y: int = 1, min_arm: float = 2.0,
                            shrink: float = 20.0, boot: int = 200, seed: int = 0,
                            level: float = 0.95) -> list[StratumBounds]
```

`selected_stratum_bounds` returns the Tian-Pearl PNS bounds of every stratum with the binding terms selected out of fold. For every fold and every stratum, the lower and the upper term are selected as in `selected_term_bounds` and evaluated at the stratum margins of the persons of the fold; the bounds of a stratum average the fold bounds with the weights of the folds in the stratum. Strata with fewer than `min_arm` persons (membership weight) of a design arm in a fold are merged, in the same way for every fold. With cross-fitted memberships the stratum of a label is the union of the strata to which the fold encoders give the label.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons of a design with a binary treatment and a binary outcome. |
| `memberships` | array of shape `(n, k)` | required | Memberships of every person, cross-fitted or fixed. |
| `fold_of` | integer array of shape `(n,)` | required | Fold of every person, with the labels `0, ..., folds - 1`. |
| `train_memberships` | sequence of arrays of shape `(n, k)` or `None` | `None` | Memberships of the persons outside every fold under the encoder of the fold, as in `selected_term_bounds`. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |
| `min_arm` | `float` | `2.0` | Smallest membership weight of a stratum in every design arm of every fold. |
| `shrink` | `float` | `20.0` | Weight, in persons per design arm, of the pooled proportions in the selection. |
| `boot` | `int` | `200` | Number of bootstrap resamples. A value at or under one gives standard errors of zero and percentile intervals equal to the estimates. |
| `seed` | `int` | `0` | Seed of the bootstrap. |
| `level` | `float` | `0.95` | Level of the percentile intervals. |

**Returns.** A list of `StratumBounds`, one per stratum after merging, ordered by the smallest merged label.

**Raises.** `ValueError` unless the design has a binary treatment and a binary outcome.

**Statistical meaning.** The bounds of a stratum are valid for the persons of the stratum by the argument of `selected_term_bounds`. The stratum bounds weighted by the shares of the strata agree closely with the estimate of `selected_term_bounds` on the whole sample (within 0.002 in the test suite). The bootstrap resamples the persons of every fold within the design arms, with memberships and selections held fixed, and gives the standard error and the percentile interval of every endpoint at `level`; the source attaches no coverage statement for the bounds of a stratum to the two percentile intervals. `label_bounds` in `ibstrata.selection` gives intervals per stratum with a joint level.

### `pair_widths`

```python
def pair_widths(q: np.ndarray, pi: np.ndarray, x: int = 1, y: int = 1) -> np.ndarray
```

`pair_widths` returns the widths `u_j(q) - l_i(q)` of the sixteen pairs of a lower term `l_i` and an upper term `u_j` of the Tian-Pearl PNS bounds at distributions of the arm-augmented outcome of a binary design. The width of the bounds at a distribution is the smallest of the sixteen pair widths.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `q` | array of shape `(rows, 8)` or `(8,)` | required | Distributions of the arm-augmented outcome, one per row. |
| `pi` | array of shape `(3,)` | required | Allocation probabilities of the design arms. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |

**Returns.** An array of shape `(rows, 16)`; column `4 * i + j` holds the pair of lower term `i` and upper term `j`.

### `best_term_pairs`

```python
def best_term_pairs(widths: np.ndarray, k: int, weights: np.ndarray | None = None,
                    limit: int = 50_000) -> tuple[np.ndarray, float]
```

`best_term_pairs` returns the `k` pairs of terms with the smallest mean, over the rows of `widths`, of the smallest width among the chosen pairs, together with the mean. All sets of `k` pairs are enumerated when the number of sets is at most `limit`; otherwise pairs are added greedily and then exchanged one at a time until no exchange lowers the mean. With sixteen pairs the number of sets is at most 12,870, so the default `limit` enumerates every set.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `widths` | array of shape `(rows, pairs)` | required | Pair widths, for example from `pair_widths`. |
| `k` | `int` | required | Number of pairs to choose, capped at the number of columns of `widths`. |
| `weights` | array of shape `(rows,)` or `None` | `None` | Weights of the rows, scaled to sum to one. `None` gives equal weights. |
| `limit` | `int` | `50_000` | Largest number of sets of pairs for the full enumeration. |

**Returns.** A tuple `(pairs, value)`: the chosen columns of `widths` as an integer array in increasing order (the code `4 * i + j` of a pair for widths from `pair_widths`), and the weighted mean of the narrowest chosen pair width.

**Statistical meaning.** The mean is the narrowest width `k` strata can give for the population of the rows: every stratifier with `k` strata is at least as wide, and the stratifier which assigns every row to the narrowest chosen pair attains the mean (Proposition 3 of the method; the test suite compares the value with the enumeration of all partitions).

### `TermPairEncoder`

```python
@dataclass
class TermPairEncoder:
    k: int = 3
    x: int = 1
    y: int = 1
    penalty: float = 1.0
    _pairs: np.ndarray | None = None
    _model: LogisticRelevance | None = None
```

`TermPairEncoder` defines strata by `k` pairs of a lower and an upper term of the Tian-Pearl PNS bounds: a person belongs to the stratum of the pair with the smallest width at the fitted distribution of the person. The pairs are the `k` pairs with the smallest mean, over the fitting persons, of the width of the narrowest chosen pair at the fitted distributions of the logistic relevance model. With the exact distributions in the place of the fitted distributions, the strata are the `k` strata with the narrowest PNS bounds.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `k` | `int` | `3` | Number of pairs, the largest number of strata. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |
| `penalty` | `float` | `1.0` | Ridge penalty of the logistic relevance model. |

#### `TermPairEncoder.fit`

```python
def fit(self, data: Design) -> TermPairEncoder
```

`fit` fits `LogisticRelevance(penalty)`, computes the pair widths at the fitted distributions of the fitting persons and chooses the pairs with `best_term_pairs`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Fitting persons. |

**Returns.** The fitted encoder.

**Raises.** `ValueError` unless the design has a binary treatment and a binary outcome.

#### `TermPairEncoder.pairs`

```python
@property
def pairs(self) -> list[tuple[int, int]]
```

`pairs` is the list of the chosen pairs after `fit`, each as a tuple of the index of the lower term and the index of the upper term in `pns_terms`.

#### `TermPairEncoder.memberships`

```python
def memberships(self, data: Design) -> np.ndarray
```

`memberships` assigns every person to the chosen pair with the smallest width at the fitted distribution of the person.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons to assign. |

**Returns.** One-hot memberships with one column per chosen pair, in the order of `pairs`.

## `ibstrata.strata`

The module builds strata from fitted distributions of the arm-augmented outcome. A relevance model estimates the distribution of the arm-augmented outcome given the covariates, and a clustering rule turns the fitted distributions into strata. The module holds a relevance model for any probabilistic classifier (`ClassifierRelevance`), one encoder for all clustering rules (`DistributionEncoder`), an encoder for combinations of strata (`ProductEncoder`) and the rule which chooses the number of strata inside the fitting sample (`strata_gains`, `choose_strata`, `AutoStrataEncoder`). The clustering rules are the partitioning algorithms of three impurities of a stratum (Chou, 1991): the entropy of the arm-augmented outcome for the bottleneck, the Gini index for k-means, and the width of the bounds for the pairs of terms.

### `RULES`

```python
RULES = ("bottleneck", "kmeans", "kmeans-arm", "kmeans-root", "kmeans-terms", "term-pairs",
         "term-pairs-soft")
```

`RULES` is the tuple of the names of the clustering rules of `DistributionEncoder`. The entry of `DistributionEncoder` describes every rule.

### `ClassifierRelevance`

```python
@dataclass
class ClassifierRelevance:
    make: Callable[[], object]
    feature_columns: np.ndarray | None = None
    floor: float = 1e-6
    _models: list = field(default_factory=list)
    _shape: tuple[int, int] = (2, 2)
    _pi: np.ndarray | None = None
```

`ClassifierRelevance` is a relevance model built from any probabilistic classifier. Within every design arm one classifier predicts the observed cell from the covariates: the outcome in a forced arm and the pair of chosen treatment and outcome in the free-choice arm. The arms are assembled with the design probabilities.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `make` | callable without arguments | required | Returns a new classifier with `fit(features, labels)`, `predict_proba(features)` and the attribute `classes_`, the interface of scikit-learn classifiers. The labels are integers: the outcome index in a forced arm and `x * n_y + y` in the free-choice arm. |
| `feature_columns` | integer array or `None` | `None` | Columns of the features the classifiers read. `None` takes all columns. |
| `floor` | `float` | `1e-6` | Lower limit of every fitted probability before the normalization within the arm; keeps every fitted probability positive. |

#### `ClassifierRelevance.fit`

```python
def fit(self, data: Design) -> ClassifierRelevance
```

`fit` fits one classifier per design arm on the persons of the arm and stores the allocation probabilities `data.pi`. An arm in which one cell holds all persons gets no classifier; the arm receives the constant distribution on the cell.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Fitting persons. |

**Returns.** The fitted model.

**Raises.** `ValueError` when a design arm holds no person.

#### `ClassifierRelevance.predict`

```python
def predict(self, data: Design) -> np.ndarray
```

`predict` returns the fitted distributions of the arm-augmented outcome in the layout of `ibstrata.bounds.arms`. The probabilities of a classifier are placed in the columns named by `classes_`; a class absent from the fitting persons of an arm starts at zero. Every probability is raised to `floor` at least, the cells of an arm are scaled to sum to the allocation probability of the arm, and every row is scaled to sum to one.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons to predict; the model reads the features. |

**Returns.** An array of shape `(data.n, n_cells)` with positive entries.

**Statistical meaning.** With a multinomial logistic regression as the classifier the model reproduces `LogisticRelevance`; the test suite checks the agreement. For maps fitted out of fold, the quality of the fitted distributions decides the width of the bounds and leaves the validity untouched.

### `DistributionEncoder`

```python
@dataclass
class DistributionEncoder:
    k: int = 3
    rule: str = "bottleneck"
    make_model: Callable[[], object] | None = None
    betas: Sequence[float] = tuple(np.geomspace(0.5, 3000, 50))
    starts: int = 10
    seed: int = 0
    sharpness: float = 60.0
    max_fit: int | None = None
    _model: object | None = None
    _sol: ib.IBSolution | None = None
    _centers: np.ndarray | None = None
    _pairs: np.ndarray | None = None
    _pi: np.ndarray | None = None
```

`DistributionEncoder` forms strata from a clustering of the fitted distributions of the arm-augmented outcome. `rule` names the clustering rule:

- `"bottleneck"`: the information bottleneck by deterministic annealing, with the solution of at most `k` strata at the end of the schedule; a new person is assigned by the stationary equation at the fitted distribution of the person (soft memberships);
- `"kmeans"`: k-means with the squared Euclidean distance between fitted distributions;
- `"kmeans-arm"`: the same distance between arm-conditional distributions, every design arm normalized to one;
- `"kmeans-root"`: the same distance between the square roots of the fitted distributions (Hellinger geometry);
- `"kmeans-terms"`: the same distance between the values of the four lower and the four upper terms of the PNS bounds at the fitted distributions;
- `"term-pairs"`: the `k` pairs of a lower and an upper term of the PNS bounds with the smallest mean width of the narrowest chosen pair (`best_term_pairs`); a person joins the narrowest chosen pair at the fitted distribution of the person;
- `"term-pairs-soft"`: the same pairs with memberships proportional to `exp(-sharpness * (width of the pair - smallest width))`.

The rules `"bottleneck"`, `"kmeans"` and `"kmeans-root"` read the cells of any design; the rules `"kmeans-arm"`, `"kmeans-terms"`, `"term-pairs"` and `"term-pairs-soft"` assume a binary treatment and a binary outcome.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `k` | `int` | `3` | Largest number of strata. `k = 1` gives one stratum. |
| `rule` | `str` | `"bottleneck"` | Clustering rule, one of `RULES`. |
| `make_model` | callable without arguments, or `None` | `None` | Returns a new relevance model with `fit(data)` and `predict(data)`. `None` takes `LogisticRelevance(1.0)`. |
| `betas` | sequence of `float` | 50 values from 0.5 to 3000 in geometric steps | Annealing schedule of the rule `"bottleneck"`. |
| `starts` | `int` | `10` | Number of random starts of the k-means rules. |
| `seed` | `int` | `0` | Seed of the annealing, of the k-means starts and of the subset drawn with `max_fit`. |
| `sharpness` | `float` | `60.0` | Sharpness of the soft assignment of the rule `"term-pairs-soft"`; a larger value brings the memberships closer to the hard assignment. |
| `max_fit` | `int` or `None` | `None` | With a value, the annealing of the rule `"bottleneck"` runs on a random subset of at most `max_fit` fitted distributions, and every person is assigned by the stationary equation. The relevance model is fitted on all persons in every case. |

#### `DistributionEncoder.fit`

```python
def fit(self, data: Design, model: object | None = None) -> DistributionEncoder
```

`fit` fits the relevance model and the clustering.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Fitting persons. |
| `model` | relevance model or `None` | `None` | A relevance model already fitted on `data`. With a model, `fit` skips `make_model` and reuses the model, so one fit of a relevance model serves several encoders. |

**Returns.** The fitted encoder.

**Raises.** `ValueError` for a rule outside `RULES`; `ValueError` for a rule of pairs of terms on a design with more than two treatment or outcome values. On a design with more than two treatment or outcome values the rules `"kmeans-arm"` and `"kmeans-terms"` end in a `ValueError` of NumPy (arrays whose shapes cannot be broadcast), raised in `fit`.

#### `DistributionEncoder.memberships`

```python
def memberships(self, data: Design) -> np.ndarray
```

`memberships` returns the memberships of the persons of `data`, computed from the fitted distributions of the relevance model.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons to assign. |

**Returns.** An array with `data.n` rows summing to one. `k = 1` gives one column of ones. The rule `"bottleneck"` gives soft memberships in the strata with positive probability at the fitted solution, at most `k` columns. The k-means rules give one-hot memberships with `k` columns. The rule `"term-pairs"` gives one-hot memberships and the rule `"term-pairs-soft"` soft memberships, with one column per chosen pair.

### `ProductEncoder`

```python
@dataclass
class ProductEncoder:
    encoders: Sequence[object]
```

`ProductEncoder` forms strata from the combinations of the strata of several encoders, for example one encoder per group of covariates. The memberships of a combination are the products of the memberships of the parts.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `encoders` | sequence of encoders | required | The parts, each an object with `fit` and `memberships`. |

#### `ProductEncoder.fit`

```python
def fit(self, data: Design) -> ProductEncoder
```

`fit` fits every part on `data`. The parts are the objects passed in `encoders`, fitted in place.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Fitting persons. |

**Returns.** The fitted encoder.

#### `ProductEncoder.memberships`

```python
def memberships(self, data: Design) -> np.ndarray
```

`memberships` returns the memberships in the combinations of strata.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons to assign. |

**Returns.** An array of shape `(data.n, K)` with `K` the product of the numbers of strata of the parts. The stratum of the first part varies slowest along the columns.

### `strata_gains`

```python
def strata_gains(data: Design, make_encoder: Callable[[int], object],
                 k_values: Sequence[int] = (2, 3, 4, 5), seed: int = 0,
                 shrink: float = 20.0, weights: np.ndarray | None = None
                 ) -> dict[int, tuple[float, float]]
```

`strata_gains` measures the gain in the width of the bounds of `k` strata against one stratum, inside `data` on an inner split. The persons are split into two halves within the design arms (the split of `inner_split` in `ibstrata.choice` with the same `seed`). For every `k` an encoder from `make_encoder(k)` is fitted on the first half, the binding terms of the strata are selected on the first half, and the width of the selected terms is evaluated on the second half. One pair of terms selected on the first half serves as the reference. The gain is the mean paired difference between the width of the reference and the width of the strata, as a sum over the design arms.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Fitting persons of a design with a binary treatment and a binary outcome. |
| `make_encoder` | callable from `int` to encoder | required | Returns a new encoder with the given number of strata. |
| `k_values` | sequence of `int` | `(2, 3, 4, 5)` | Numbers of strata to measure. |
| `seed` | `int` | `0` | Seed of the inner split. |
| `shrink` | `float` | `20.0` | Weight, in persons per design arm, of the pooled proportions in the selection of the terms. |
| `weights` | array of shape `(n,)` or `None` | `None` | Inverse probabilities of the design arm of every person given the covariates, for designs whose allocation depends on covariates. `None` gives equal weights. |

**Returns.** A dictionary from every `k` to a tuple `(gain, standard_error)`. A positive gain means narrower bounds with `k` strata.

**Raises.** `ValueError` unless the design has a binary treatment and a binary outcome; `ValueError` when a design arm holds fewer than two persons of the second half.

**Statistical meaning.** The gain is an estimate of the reduction in the width of the bounds, measured on persons outside the fit of the encoder and of the terms. The gain leaves the sampling error of the selected map aside: a map with narrower bounds can come with a longer interval.

### `choose_strata`

```python
def choose_strata(gains: dict[int, tuple[float, float]], threshold: float = 0.0) -> int
```

`choose_strata` returns the number of strata from the gains of `strata_gains`. The result is one stratum when no gain is positive or when the largest gain is at most `threshold` times the standard error of the largest gain. Otherwise the result is the smallest number whose gain lies within one standard error of the largest gain, the standard error being the one of the largest gain.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `gains` | dictionary from `int` to a tuple `(gain, standard_error)` | required | Gains of the candidate numbers of strata. |
| `threshold` | `float` | `0.0` | Number of standard errors the largest gain has to exceed for more than one stratum. |

**Returns.** The chosen number of strata, an `int`; `1` stands for one pair of terms for all persons.

### `AutoStrataEncoder`

```python
@dataclass
class AutoStrataEncoder:
    make_encoder: Callable[[int], object]
    k_values: Sequence[int] = (2, 3, 4, 5)
    threshold: float = 0.0
    seed: int = 0
    shrink: float = 20.0
    k_: int = 1
    gains_: dict = field(default_factory=dict)
    _enc: object | None = None
```

`AutoStrataEncoder` is an encoder whose number of strata is chosen inside the fitting sample. The choice reads the fitting persons only, so a cross-fitted encoder of the class is a stratifier fitted out of fold like any other.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `make_encoder` | callable from `int` to encoder | required | Returns a new encoder with the given number of strata. |
| `k_values` | sequence of `int` | `(2, 3, 4, 5)` | Candidate numbers of strata. |
| `threshold` | `float` | `0.0` | Threshold of `choose_strata`. |
| `seed` | `int` | `0` | Seed of the inner split of `strata_gains`. |
| `shrink` | `float` | `20.0` | Shrinkage of `strata_gains`. |
| `k_` | `int` | `1` | Result of `fit`: the chosen number of strata. |
| `gains_` | dictionary | empty dictionary | Result of `fit`: the gains of `strata_gains`. |

#### `AutoStrataEncoder.fit`

```python
def fit(self, data: Design) -> AutoStrataEncoder
```

`fit` measures the gains of the numbers in `k_values` with `strata_gains`, chooses the number with `choose_strata` and fits the encoder of the chosen number on all fitting persons. With one stratum chosen, no encoder is fitted.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Fitting persons of a design with a binary treatment and a binary outcome. |

**Returns.** The fitted encoder, with `k_` and `gains_` set.

**Raises.** The errors of `strata_gains`.

#### `AutoStrataEncoder.memberships`

```python
def memberships(self, data: Design) -> np.ndarray
```

`memberships` returns the memberships of the encoder with the chosen number of strata.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons to assign. |

**Returns.** An array with `data.n` rows; one column of ones when one stratum was chosen.

## `ibstrata.selection`

The module estimates bounds on PNS with terms selected by a map of the covariates, and holds two estimators without strata. The Tian-Pearl lower bound on PNS is the largest of four affine terms and the upper bound the smallest of four affine terms (`pns_terms`). For every map from the covariates to a lower and an upper term which is fixed without the persons the map is evaluated on, the mean of the selected lower term lies at or under the lower bound of the full covariates, and the mean of the selected upper term at or over the upper bound. Because the design arm is independent of the covariates, each mean is a sum over the design arms of the mean of a bounded score of the covariates and the observed cell, so the estimates are sums of sample means.

The score of a person for a term is the coefficient of the term on the arm-conditional probability of the observed cell of the person. The sum over the design arms of the mean score is the mean of the selected term.

The module covers three maps: one pair of terms for all persons (no covariates), one pair per stratum selected from the stratum proportions of the other folds, and one pair per person selected at a fitted distribution of the arm-augmented outcome. The map per person carries the dual bounds of Ji, Lei and Spector (2023) to a design with a free-choice arm: for a binary outcome the binding term at the fitted distribution solves the conditional dual. `fitted_average_bounds` and `simultaneous_interval` are the two estimators for comparison: the average of the bounds evaluated at fitted distributions, and the interval without strata from the whole sample with a simultaneous critical value for the terms of each bound.

The functions which read the terms of the bounds need a binary treatment and a binary outcome. An argument `weights` holds the inverse probabilities of the design arm of every person given the covariates, for designs whose allocation depends on covariates; the functions scale the weights to mean one within every design arm, and `None` gives equal weights.

### `term_scores`

```python
def term_scores(data: Design, lower_term: np.ndarray, upper_term: np.ndarray,
                x: int = 1, y: int = 1) -> tuple[np.ndarray, np.ndarray]
```

`term_scores` returns the scores of selected terms: for every person the coefficient of the lower term of the person and of the upper term of the person on the arm-conditional probability of the observed cell.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons with the observed cells. |
| `lower_term` | integer array of shape `(n,)` | required | Index of the lower term of every person, a row of `pns_terms`. |
| `upper_term` | integer array of shape `(n,)` | required | Index of the upper term of every person. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |

**Returns.** A tuple `(lower_score, upper_score)` of two arrays of shape `(n,)`, the first two arguments of `score_bounds`.

**Raises.** `ValueError` unless the design has a binary treatment and a binary outcome.

### `fitted_terms`

```python
def fitted_terms(fitted: np.ndarray, pi: np.ndarray, x: int = 1, y: int = 1,
                 arms: str = "all") -> tuple[np.ndarray, np.ndarray]
```

`fitted_terms` returns the binding lower and upper term at every row of fitted distributions of the arm-augmented outcome: the lower term with the largest value and the upper term with the smallest value, the first index among equal values.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `fitted` | array of shape `(rows, 8)` or `(8,)` | required | Distributions of the arm-augmented outcome of a binary design, for example the output of `predict` of a relevance model. |
| `pi` | array of shape `(3,)` | required | Allocation probabilities of the design arms. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |
| `arms` | `str` | `"all"` | Terms of the bounds: `"all"` for the Tian-Pearl terms of all design arms, `"forced"` for the terms of the two forced-treatment arms only, the Frechet bounds `max{0, P(y_x) - P(y_x')}` and `min{P(y_x), P(y'_x')}`, valid without the free-choice arm and without the assumption on the mode of assignment. |

**Returns.** A tuple `(lower_term, upper_term)` of two integer arrays of shape `(rows,)` with values from 0 to 3.

**Raises.** `ValueError` when a forced-treatment arm has the allocation probability zero. The cells of an arm of allocation probability zero enter with the probability zero. A design whose free-choice arm has the allocation probability zero (a two-arm design) serves `arms = "forced"` only; `arms = "all"` raises `ValueError` for such a design.

### `term_fits`

```python
def term_fits(fitted: np.ndarray, lower_term: np.ndarray, upper_term: np.ndarray,
              pi: np.ndarray, x: int = 1, y: int = 1, arms: str = "all"
              ) -> tuple[np.ndarray, np.ndarray]
```

`term_fits` returns the fitted means of the scores of selected terms: for every person and every design arm, the mean score of the lower term and of the upper term of the person under the fitted distribution of the person in the arm. The fitted means serve as the adjustment of `score_bounds`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `fitted` | array of shape `(n, 8)` | required | Fitted distribution of the arm-augmented outcome of every person. |
| `lower_term` | integer array of shape `(n,)` | required | Index of the lower term of every person. |
| `upper_term` | integer array of shape `(n,)` | required | Index of the upper term of every person. |
| `pi` | array of shape `(3,)` | required | Allocation probabilities of the design arms. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |
| `arms` | `str` | `"all"` | Terms of the bounds: `"all"` for the Tian-Pearl terms of all design arms, `"forced"` for the terms of the two forced-treatment arms only, the Frechet bounds `max{0, P(y_x) - P(y_x')}` and `min{P(y_x), P(y'_x')}`, valid without the free-choice arm and without the assumption on the mode of assignment. |

**Returns.** A tuple `(lower_fit, upper_fit)` of two arrays of shape `(n, 3)`, one column per design arm; the arguments `lower_fit` and `upper_fit` of `score_bounds`. The column of an arm of allocation probability zero holds zeros.

**Raises.** `ValueError` when a forced-treatment arm has the allocation probability zero. A design whose free-choice arm has the allocation probability zero (a two-arm design) serves `arms = "forced"` only; `arms = "all"` raises `ValueError` for such a design.

### `stratum_scores`

```python
def stratum_scores(data: Design, memberships: np.ndarray, fold_of: np.ndarray,
                   train_memberships: Sequence[np.ndarray] | None = None,
                   shrink: float = 20.0, weights: np.ndarray | None = None,
                   x: int = 1, y: int = 1, fits: bool = False)
```

`stratum_scores` returns scores with one pair of terms per stratum, selected out of fold. For every fold, the lower and the upper term binding at the proportions of a stratum among the persons outside the fold are selected, with the proportions shrunk toward the pooled proportions of the persons outside the fold by the weight of `shrink` persons per design arm. A person of the fold receives the scores of the terms of the stratum of the person, averaged with the memberships when the memberships are soft.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons of a design with a binary treatment and a binary outcome. |
| `memberships` | array of shape `(n, k)` | required | Memberships of every person, cross-fitted or fixed. One column of ones gives one pair of terms for all persons. |
| `fold_of` | integer array of shape `(n,)` | required | Fold of every person, with the labels `0, ..., folds - 1`. |
| `train_memberships` | sequence of arrays of shape `(n, k)` or `None` | `None` | Element `f` holds, in the rows of the persons outside fold `f`, the memberships under the encoder of fold `f` (`CrossFit.training_memberships`). `None` reads `memberships`. |
| `shrink` | `float` | `20.0` | Weight, in persons per design arm, of the pooled proportions in the selection. |
| `weights` | array of shape `(n,)` or `None` | `None` | Inverse probabilities of the design arm of every person given the covariates; the selection reads weighted proportions. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |
| `fits` | `bool` | `False` | `True` also returns the fitted means of the scores. |

**Returns.** A tuple `(lower_score, upper_score)` of two arrays of shape `(n,)`. With `fits=True` the tuple is `(lower_score, upper_score, lower_fit, upper_fit)`; the last two arrays have the shape `(n, 3)` and hold, for every person and design arm, the mean score of the selected terms at the stratum proportions of the persons outside the fold, the adjustment of `score_bounds`.

**Raises.** `ValueError` unless the design has a binary treatment and a binary outcome.

### `TermBounds`

```python
@dataclass
class TermBounds:
    lower: float
    upper: float
    se_lower: float
    se_upper: float
    ci_lower: float
    ci_upper: float
    pooled_ci_lower: float
    pooled_ci_upper: float
    fold_lower: list[float]
    fold_upper: list[float]
    fold_se_lower: list[float]
    fold_se_upper: list[float]
```

`TermBounds` holds bounds on PNS with terms selected out of fold, in the form of sums of arm means; the result of `score_bounds`, `stratum_term_bounds` and `unit_term_bounds`.

| Field | Type | Meaning |
|---|---|---|
| `lower` | `float` | Estimate of the lower bound from all persons. |
| `upper` | `float` | Estimate of the upper bound from all persons. |
| `se_lower` | `float` | Standard error of `lower`, treating the folds as independent. |
| `se_upper` | `float` | Standard error of `upper`, treating the folds as independent. |
| `ci_lower` | `float` | Lower end of the intersection of the fold intervals, each at the level `1 - (1 - level) / folds`. |
| `ci_upper` | `float` | Upper end of the intersection of the fold intervals. `ci_lower > ci_upper` marks an empty intersection. |
| `pooled_ci_lower` | `float` | Lower end of the interval of Imbens and Manski on `lower`, `upper` and the two standard errors. |
| `pooled_ci_upper` | `float` | Upper end of the pooled interval. |
| `fold_lower` | list of `float` | Estimate of the lower bound in every fold. |
| `fold_upper` | list of `float` | Estimate of the upper bound in every fold. |
| `fold_se_lower` | list of `float` | Standard error of the lower bound of every fold. |
| `fold_se_upper` | list of `float` | Standard error of the upper bound of every fold. |

**Statistical meaning.** `ci_lower` and `ci_upper` are valid whatever the dependence between the folds: every fold interval holds the level `1 - (1 - level) / folds` given the persons outside the fold. `pooled_ci_lower` and `pooled_ci_upper` use all persons at once and rest on standard errors which treat the folds as independent.

### `score_bounds`

```python
def score_bounds(data: Design, lower_score: np.ndarray, upper_score: np.ndarray,
                 fold_of: np.ndarray, level: float = 0.95,
                 weights: np.ndarray | None = None, lower_fit: np.ndarray | None = None,
                 upper_fit: np.ndarray | None = None, weighting: str = "hajek") -> TermBounds
```

`score_bounds` returns estimates and intervals from scores of terms selected out of fold. An estimate is the sum over the design arms of the weighted mean score in the arm. With fitted means, the estimate is the mean over all persons of the fitted means summed over the arms, plus the arm means of the residuals of the scores from the fitted mean of the arm of the person.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons with the design arms. |
| `lower_score` | array of shape `(n,)` | required | Score of the lower term of every person. |
| `upper_score` | array of shape `(n,)` | required | Score of the upper term of every person. |
| `fold_of` | integer array of shape `(n,)` | required | Fold of every person; the terms of a person are selected without the fold of the person. |
| `level` | `float` | `0.95` | Level of the intervals. |
| `weights` | array of shape `(n,)` or `None` | `None` | Inverse probabilities of the design arm of every person given the covariates. |
| `lower_fit` | array of shape `(n, arms)` or `None` | `None` | Fitted means of the lower scores from the persons outside the fold, one column per design arm. `None` gives the estimate without adjustment. |
| `upper_fit` | array of shape `(n, arms)` or `None` | `None` | Fitted means of the upper scores. |
| `weighting` | `str` | `"hajek"` | Form of the weighted arm means: `"hajek"` normalizes the weighted mean of a design arm by the sum of the weights in the arm; `"horvitz-thompson"` takes the mean over all persons of the weighted scores, unbiased given the persons outside the fold when `weights` are the exact inverse probabilities, which it requires. |

**Returns.** A `TermBounds` object.

**Raises.** `ValueError` when a design arm holds fewer than two persons of a fold.

**Statistical meaning.** Given the persons outside a fold, the scores of the persons of the fold are independent draws, so the fold estimates are sums of sample means with standard errors from the sample variances of the scores within the design arms. The adjustment by fitted means lowers the variance when the fit is good and leaves the expectation unchanged for every fit which is fixed without the persons of the fold, because the design arm is independent of the covariates. The entry of `TermBounds` states the meaning of the two intervals.

### `stratum_term_bounds`

```python
def stratum_term_bounds(data: Design, memberships: np.ndarray, fold_of: np.ndarray,
                        train_memberships: Sequence[np.ndarray] | None = None,
                        shrink: float = 20.0, level: float = 0.95,
                        weights: np.ndarray | None = None, x: int = 1, y: int = 1,
                        adjust: bool = True, weighting: str = "hajek") -> TermBounds
```

`stratum_term_bounds` estimates the stratified bounds on PNS with the binding terms of every stratum selected out of fold, as sums of arm means with standard errors in closed form: `stratum_scores` followed by `score_bounds`. The target is the target of `selected_term_bounds` in `ibstrata.stratify`. No stratum is merged, because a stratum enters through the scores of the persons of the stratum alone.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons of a design with a binary treatment and a binary outcome. |
| `memberships` | array of shape `(n, k)` | required | Memberships of every person, cross-fitted (`CrossFit.memberships`) or fixed. One column of ones gives the bounds without covariates. |
| `fold_of` | integer array of shape `(n,)` | required | Fold of every person. |
| `train_memberships` | sequence of arrays of shape `(n, k)` or `None` | `None` | Memberships of the persons outside every fold under the encoder of the fold (`CrossFit.training_memberships`). `None` reads `memberships`. |
| `shrink` | `float` | `20.0` | Weight, in persons per design arm, of the pooled proportions in the selection. |
| `level` | `float` | `0.95` | Level of the intervals. |
| `weights` | array of shape `(n,)` or `None` | `None` | Inverse probabilities of the design arm of every person given the covariates. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |
| `adjust` | `bool` | `True` | `True` adjusts the estimates by the stratum proportions of the persons outside the fold, removing the variance from unequal shares of the strata in the design arms. |
| `weighting` | `str` | `"hajek"` | Form of the weighted arm means: `"hajek"` normalizes the weighted mean of a design arm by the sum of the weights in the arm; `"horvitz-thompson"` takes the mean over all persons of the weighted scores, unbiased given the persons outside the fold when `weights` are the exact inverse probabilities, which it requires. |

**Returns.** A `TermBounds` object.

**Raises.** `ValueError` unless the design has a binary treatment and a binary outcome; `ValueError` when a design arm holds fewer than two persons of a fold.

**Statistical meaning.** The bounds are valid for any memberships fixed without the fold of the person. The gain in width against one pair of terms for all persons comes from strata with different binding terms. With weights, the estimate stays valid when the allocation probabilities depend on the covariates; in the test suite the estimate without weights misses the population bounds in a population of the kind.

### `unit_term_bounds`

```python
def unit_term_bounds(data: Design, fitted: np.ndarray, fold_of: np.ndarray,
                     level: float = 0.95, weights: np.ndarray | None = None,
                     x: int = 1, y: int = 1, adjust: bool = True) -> TermBounds
```

`unit_term_bounds` estimates bounds on PNS with the terms of every person selected at a fitted distribution of the arm-augmented outcome: `fitted_terms`, `term_scores` and, with `adjust`, `term_fits`, followed by `score_bounds`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons of a design with a binary treatment and a binary outcome. |
| `fitted` | array of shape `(n, 8)` | required | Fitted distribution of every person from a relevance model fitted without the fold of the person, for example from `crossfit_fitted`. |
| `fold_of` | integer array of shape `(n,)` | required | Fold of every person. |
| `level` | `float` | `0.95` | Level of the intervals. |
| `weights` | array of shape `(n,)` or `None` | `None` | Inverse probabilities of the design arm of every person given the covariates. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |
| `adjust` | `bool` | `True` | `True` adjusts the estimates by the fitted means of the selected terms, the augmented form of the dual bounds. |

**Returns.** A `TermBounds` object.

**Raises.** `ValueError` unless the design has a binary treatment and a binary outcome; `ValueError` when a design arm holds fewer than two persons of a fold.

**Statistical meaning.** Every selection gives valid bounds: the test suite checks the validity for fitted distributions drawn at random. The bounds reach the bounds of the full covariates when the fitted distribution of every person has the binding terms of the distribution of the person. A poor relevance model widens the bounds and leaves the validity untouched.

### `crossfit_fitted`

```python
def crossfit_fitted(data: Design, make_model: Callable[[], object], folds: int = 2,
                    seed: int = 0) -> tuple[np.ndarray, np.ndarray]
```

`crossfit_fitted` returns the fitted distribution of the arm-augmented outcome of every person from a relevance model fitted without the fold of the person.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons to split and to fit on. |
| `make_model` | callable without arguments | required | Returns a new relevance model with `fit(data)`, returning the model, and `predict(data)`. |
| `folds` | `int` | `2` | Number of folds. |
| `seed` | `int` | `0` | Seed of the folds; the folds equal the folds of `crossfit` and `fold_labels` with the same seed. |

**Returns.** A tuple `(fitted, fold_of)`: an array of shape `(n, n_cells)` and the fold of every person.

### `AverageBounds`

```python
@dataclass
class AverageBounds:
    lower: float
    upper: float
    se_lower: float
    se_upper: float
    ci_lower: float
    ci_upper: float
```

`AverageBounds` is the result of `fitted_average_bounds`: the average over the persons of the bounds evaluated at fitted distributions.

| Field | Type | Meaning |
|---|---|---|
| `lower` | `float` | Average over the persons of the lower bound at the fitted distribution. |
| `upper` | `float` | Average over the persons of the upper bound at the fitted distribution. |
| `se_lower` | `float` | Standard error of `lower`, the standard deviation of the lower bounds of the persons divided by the square root of the number of persons. |
| `se_upper` | `float` | Standard error of `upper`, computed in the same way. |
| `ci_lower` | `float` | Lower end of the interval of Imbens and Manski built on the two averages and the two standard errors. |
| `ci_upper` | `float` | Upper end of the interval. |

**Statistical meaning.** The fitted distributions enter as exact, so the averages carry the error of the fit: noise in the fitted distributions moves the lower average upward and the upper average downward, and a fit shrunk toward the pooled distribution moves the lower average downward and the upper average upward. The standard errors describe the spread of the persons and leave the error of the fit aside.

### `fitted_average_bounds`

```python
def fitted_average_bounds(fitted: np.ndarray, pi: np.ndarray, level: float = 0.95,
                          x: int = 1, y: int = 1) -> AverageBounds
```

`fitted_average_bounds` returns the plug-in estimate of the bounds of the full covariates: the Tian-Pearl bounds at the fitted distribution of every person, averaged over the persons.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `fitted` | array of shape `(n, 8)` | required | Fitted distribution of the arm-augmented outcome of every person. |
| `pi` | array of shape `(3,)` | required | Allocation probabilities of the design arms. |
| `level` | `float` | `0.95` | Level of the interval. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |

**Returns.** An `AverageBounds` object.

**Statistical meaning.** The estimate carries no guarantee of validity. At exact distributions the averages equal the bounds of the full covariates. With noise in the distributions the lower average exceeds the lower bound and the upper average falls under the upper bound, a drift shown by the test suite under normal noise. At distributions shrunk toward the pooled distribution the averages move toward the bounds without covariates: the lower average falls and the upper average rises. `unit_term_bounds` estimates valid bounds from the same fitted distributions.

### `SimultaneousInterval`

```python
@dataclass
class SimultaneousInterval:
    lower: float
    upper: float
    ci_lower: float
    ci_upper: float
```

`SimultaneousInterval` is the result of `simultaneous_interval`: the bounds without strata from the whole sample and an interval whose critical value covers all terms of a bound at once.

| Field | Type | Meaning |
|---|---|---|
| `lower` | `float` | Tian-Pearl lower bound at the sample proportions. |
| `upper` | `float` | Tian-Pearl upper bound at the sample proportions. |
| `ci_lower` | `float` | The largest of the lower terms after the subtraction of the critical value times the standard error of each term; at least zero. |
| `ci_upper` | `float` | The smallest of the upper terms after the addition of the critical value times the standard error of each term; at most one. |

### `simultaneous_interval`

```python
def simultaneous_interval(data: Design, level: float = 0.95, draws: int = 4000,
                          seed: int = 0, x: int = 1, y: int = 1,
                          arms: str = "all") -> SimultaneousInterval
```

`simultaneous_interval` returns the interval for PNS without strata which keeps the level at the ends of the identified set when terms of a bound are close or tied. Every term of a bound is an affine function of the sample proportions of the design arms. For the lower end the critical value is the `level` quantile of the largest standardized error among the lower terms, drawn from the normal distribution with the estimated correlation of the terms; the upper end is treated in the same way with the upper terms.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons of a design with a binary treatment and a binary outcome. The function uses all persons, without folds and without covariates. |
| `level` | `float` | `0.95` | Level of each end of the interval. |
| `draws` | `int` | `4000` | Number of normal draws for the critical values. |
| `seed` | `int` | `0` | Seed of the draws. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |
| `arms` | `str` | `"all"` | Terms of the bounds: `"all"` for the Tian-Pearl terms of all design arms, `"forced"` for the terms of the two forced-treatment arms only, the Frechet bounds `max{0, P(y_x) - P(y_x')}` and `min{P(y_x), P(y'_x')}`, valid without the free-choice arm and without the assumption on the mode of assignment. |

**Returns.** A `SimultaneousInterval` object.

**Raises.** `ValueError` unless the design has a binary treatment and a binary outcome; `ValueError` when a design arm of positive allocation probability holds fewer than two persons; `ValueError` when an arm of allocation probability zero holds persons. A design whose free-choice arm has the allocation probability zero (a two-arm design) serves `arms = "forced"` only; `arms = "all"` raises `ValueError` for such a design.

**Statistical meaning.** With probability `level` in large samples no lower term exceeds the population value of the term by more than the critical value times the standard error, and likewise for the upper terms. A parameter at one end of the identified set is therefore covered with probability at least `level`. The test suite checks the coverage of both ends in a population with tied terms. The interval reads no covariates, so the identified set is the set of the bounds without covariates.

### `intersect`

```python
def intersect(first: tuple[float, float], second: tuple[float, float]) -> tuple[float, float]
```

`intersect` returns the intersection of two intervals: the larger of the two lower ends and the smaller of the two upper ends.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `first` | tuple of two `float` | required | Lower and upper end of the first interval. |
| `second` | tuple of two `float` | required | Lower and upper end of the second interval. |

**Returns.** A tuple `(lower, upper)`. A lower end over the upper end marks an empty intersection.

**Statistical meaning.** Two intervals at the level `1 - alpha / 2` give an intersection which covers the parameter with probability at least `1 - alpha` whatever the dependence of the two intervals. The combined interval of a selection map and of the whole sample is `intersect` applied to the interval of `score_bounds` and the interval of `simultaneous_interval`, each computed at the level `1 - alpha / 2`.

### `CandidateBounds`

```python
@dataclass
class CandidateBounds:
    lower: list[float]
    upper: list[float]
    ci_lower: float
    ci_upper: float
    chosen_lower: int
    chosen_upper: int
```

`CandidateBounds` is the result of `candidate_bounds`: confidence bounds from several candidate selections of terms (Ji, Lei and Spector, 2023, selection among first-stage models in the cross-fitted form).

| Field | Type | Meaning |
|---|---|---|
| `lower` | list of `float` | Estimate of the lower bound of every candidate. |
| `upper` | list of `float` | Estimate of the upper bound of every candidate. |
| `ci_lower` | `float` | The largest lower confidence bound of a candidate, with one critical value for all candidates; at least zero. |
| `ci_upper` | `float` | The smallest upper confidence bound of a candidate, with one critical value for all candidates; at most one. |
| `chosen_lower` | `int` | Index of the candidate giving `ci_lower`. |
| `chosen_upper` | `int` | Index of the candidate giving `ci_upper`. |

### `candidate_bounds`

```python
def candidate_bounds(data: Design, candidates: Sequence[tuple[np.ndarray, np.ndarray]],
                     level: float = 0.95, draws: int = 4000, seed: int = 0,
                     weights: np.ndarray | None = None) -> CandidateBounds
```

`candidate_bounds` selects among candidate scores of terms selected out of fold. The estimate of a candidate is the sum over the design arms of the mean score among all persons. The critical value of a side is the quantile, at the level `1 - (1 - level) / 2`, of the largest standardized error among the candidates, drawn from the normal distribution with the estimated correlation of the candidate estimates.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons with the design arms. |
| `candidates` | sequence of tuples `(lower_score, upper_score)` | required | Scores of every candidate, two arrays of shape `(n,)`: for example the scores of one pair of terms for all persons, of terms per stratum and of terms per person. |
| `level` | `float` | `0.95` | Level of the pair of confidence bounds. |
| `draws` | `int` | `4000` | Number of normal draws for the critical values. |
| `seed` | `int` | `0` | Seed of the draws. |
| `weights` | array of shape `(n,)` or `None` | `None` | Inverse probabilities of the design arm of every person given the covariates. |

**Returns.** A `CandidateBounds` object.

**Raises.** `ValueError` when a design arm holds fewer than two persons.

**Statistical meaning.** Every candidate is a valid bound, so the largest lower and the smallest upper confidence bound cover the identified set with probability at least `level` in large samples, under the conditions of the cross-fitted bounds of Ji, Lei and Spector (2023). With one candidate the result agrees with `normal_interval` on the estimates of `score_bounds` up to the error of the draws.

### `normal_interval`

```python
def normal_interval(lower: float, upper: float, se_lower: float, se_upper: float,
                    level: float = 0.95) -> tuple[float, float]
```

`normal_interval` returns the interval for the identified set from two one-sided normal confidence bounds, each at the level `1 - (1 - level) / 2`: `[lower - c se_lower, upper + c se_upper]` with `c` the normal quantile of the level of a side, cut to `[0, 1]`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `lower` | `float` | required | Estimate of the lower bound. |
| `upper` | `float` | required | Estimate of the upper bound. |
| `se_lower` | `float` | required | Standard error of the lower estimate. |
| `se_upper` | `float` | required | Standard error of the upper estimate. |
| `level` | `float` | `0.95` | Level of the interval. |

**Returns.** A tuple `(ci_lower, ci_upper)` inside `[0, 1]`.

**Statistical meaning.** The interval targets the whole identified set and uses the two-sided critical value (1.96 at the level 0.95) whatever the width; `imbens_manski` targets the parameter and uses a smaller critical value for a wide identified interval.

### `fold_scores`

```python
def fold_scores(data: Design, fold_of: np.ndarray, maps: Sequence[tuple[str, object] | None],
                shrink: float = 20.0, weights: np.ndarray | None = None,
                x: int = 1, y: int = 1, arms: str = "all"
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
```

`fold_scores` returns the scores and the fitted means of selection maps which differ between the folds. `maps[f]` is the map of fold `f`, fitted without the persons of the fold: `None` for one pair of terms for all persons, `("strata", encoder)` for one pair of terms per stratum of an encoder with `memberships(data)`, and `("person", model)` for the terms of every person at the fitted distribution of a relevance model with `predict(data)`. The one pair of terms and the pairs of the strata are selected from the proportions of the persons outside the fold, shrunk as in `stratum_scores`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons of a design with a binary treatment and a binary outcome. |
| `fold_of` | integer array of shape `(n,)` | required | Fold of every person. |
| `maps` | sequence of maps | required | One map per fold, in the order of the sorted fold labels; each map is `None`, `("strata", encoder)` or `("person", model)`, with the encoder or the model already fitted without the persons of the fold. |
| `shrink` | `float` | `20.0` | Weight, in persons per design arm, of the pooled proportions in the selection of the terms of strata and of the one pair of terms. |
| `weights` | array of shape `(n,)` or `None` | `None` | Inverse probabilities of the design arm of every person given the covariates; the selection of the terms of strata reads weighted proportions. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |
| `arms` | `str` | `"all"` | Terms of the bounds: `"all"` for the Tian-Pearl terms of all design arms, `"forced"` for the terms of the two forced-treatment arms only, the Frechet bounds `max{0, P(y_x) - P(y_x')}` and `min{P(y_x), P(y'_x')}`, valid without the free-choice arm and without the assumption on the mode of assignment. |

**Returns.** A tuple `(lower_score, upper_score, lower_fit, upper_fit)`: two arrays of shape `(n,)` and two arrays of shape `(n, 3)`, the arguments of `score_bounds`.

**Raises.** `ValueError` unless the design has a binary treatment and a binary outcome; `ValueError` unless `maps` holds one map per fold; `ValueError` for a map of another form. A design whose free-choice arm has the allocation probability zero (a two-arm design) serves `arms = "forced"` only; `arms = "all"` raises `ValueError` for such a design.

**Statistical meaning.** A fold can take any map fixed without the persons of the fold, so the family and the size of the map can differ between the folds, for example after a choice inside the fitting sample with the functions of `ibstrata.choice`. The estimates of `score_bounds` on the scores stay valid.

### `map_bounds`

```python
def map_bounds(train: Design, fold_map: tuple[str, object] | None, new: Design,
               distributions: np.ndarray, shrink: float = 20.0,
               weights: np.ndarray | None = None, x: int = 1, y: int = 1,
               arms: str = "all") -> tuple[float, float]
```

`map_bounds` returns the bounds of a selection map at given distributions of the arm-augmented outcome: the means over the persons of `new` of the selected lower term and of the selected upper term at the distributions.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `train` | `Design` | required | Persons the map was fitted on. The shrunk proportions of the persons of `train` select the terms of strata and of the one pair of terms, and `train.pi` gives the allocation probabilities. |
| `fold_map` | map | required | Selection map in the form of `fold_scores`: `None`, `("strata", encoder)` or `("person", model)`, fitted on the persons of `train`. |
| `new` | `Design` | required | Persons at whose covariates the map is evaluated. |
| `distributions` | array of shape `(new.n, 8)` | required | One distribution of the arm-augmented outcome for every person of `new`, for example the exact distributions of a simulated population at the covariates of an evaluation sample. |
| `shrink` | `float` | `20.0` | Weight, in persons per design arm, of the pooled proportions in the selection. |
| `weights` | array of shape `(train.n,)` or `None` | `None` | Weights of the persons of `train`. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |
| `arms` | `str` | `"all"` | Terms of the bounds: `"all"` for the Tian-Pearl terms of all design arms, `"forced"` for the terms of the two forced-treatment arms only, the Frechet bounds `max{0, P(y_x) - P(y_x')}` and `min{P(y_x), P(y'_x')}`, valid without the free-choice arm and without the assumption on the mode of assignment. |

**Returns.** A tuple `(lower, upper)` of two `float` values.

**Raises.** `ValueError` unless `train` has a binary treatment and a binary outcome; `ValueError` unless `distributions` holds one row per person of `new`; `ValueError` for a map of another form. The cells of an arm of allocation probability zero enter with the probability zero. A design whose free-choice arm has the allocation probability zero (a two-arm design) serves `arms = "forced"` only; `arms = "all"` raises `ValueError` for such a design.

**Statistical meaning.** With exact distributions the result is the population value of the bounds of the map, the target of the estimates of `score_bounds` in the fold the map serves. The population value of every map lies at or outside the bounds of the full covariates; the test suite checks the property.

### `LabelBounds`

```python
@dataclass
class LabelBounds:
    label: int
    share: float
    lower: float
    upper: float
    se_lower: float
    se_upper: float
    ci_lower: float
    ci_upper: float
```

`LabelBounds` holds the bounds on PNS for the persons of one label, with terms selected out of fold; an element of the result of `label_bounds`.

| Field | Type | Meaning |
|---|---|---|
| `label` | `int` | The label. |
| `share` | `float` | Share of the persons with the label among all persons. |
| `lower` | `float` | Lower bound: the fold bounds averaged with the shares of the folds in the label. |
| `upper` | `float` | Upper bound, averaged in the same way. |
| `se_lower` | `float` | Standard error of `lower`, treating the folds as independent. |
| `se_upper` | `float` | Standard error of `upper`, treating the folds as independent. |
| `ci_lower` | `float` | Lower limit of the interval of Imbens and Manski at the level of the family of labels. |
| `ci_upper` | `float` | Upper limit of the interval. |

### `label_bounds`

```python
def label_bounds(data: Design, labels: np.ndarray, fold_of: np.ndarray,
                 lower_score: np.ndarray, upper_score: np.ndarray, level: float = 0.95,
                 joint: bool = True) -> list[LabelBounds]
```

`label_bounds` returns bounds on PNS for the persons of every label, from scores of terms selected out of fold. For every fold and label the bounds are sums over the design arms of the mean score among the persons of the label in the fold. A label enters the result when every fold holds two or more persons of the label in every design arm.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons with the design arms. |
| `labels` | integer array of shape `(n,)` | required | One label per person, fixed without the fold of the person, for example the stratum of a cross-fitted encoder. |
| `fold_of` | integer array of shape `(n,)` | required | Fold of every person. |
| `lower_score` | array of shape `(n,)` | required | Score of the lower term of every person, for example from `stratum_scores` or `fold_scores`. |
| `upper_score` | array of shape `(n,)` | required | Score of the upper term of every person. |
| `level` | `float` | `0.95` | Level of the intervals. |
| `joint` | `bool` | `True` | `True` gives every interval the level `1 - (1 - level) / K` for the `K` labels of the result; `False` gives every interval the level `level`. |

**Returns.** A list of `LabelBounds`, one per label of the result in increasing order of the label; an empty list when no label qualifies.

**Statistical meaning.** With `joint=True` the intervals cover the bounds of all labels at once with a probability of at least `level` by the Bonferroni inequality. With `joint=False` each interval holds the level for the label of the interval alone. The means are unweighted and unadjusted.

## `ibstrata.patterns`

The module computes the binding patterns of the Tian-Pearl PNS bounds and the width lost by a stratifier. The lower bound is the largest of four affine terms and the upper bound the smallest of four affine terms of the distribution of the arm-augmented outcome. The binding pattern of a distribution is the pair of the first binding lower term and the first binding upper term. The width of the bounds, the smallest of the sixteen pair widths, is a concave and piecewise-linear function of the distribution, an impurity in the sense of the partition theory of classification trees (Chou, 1991; Burshtein et al., 1992) with the pairs of terms as actions.

All functions take rows of distributions of the arm-augmented outcome of a binary design in the layout of `ibstrata.bounds.arms` and the allocation probabilities of the three design arms. A row stands for one value of the covariates or for one person. The argument `weights` holds the probabilities of the rows; the functions scale the weights to sum to one, and `None` gives equal weights. With exact distributions the results are population quantities; with fitted distributions the results are plug-in values.

### `term_values`

```python
def term_values(q: np.ndarray, pi: np.ndarray, x: int = 1, y: int = 1,
                arms: str = "all") -> tuple[np.ndarray, np.ndarray]
```

`term_values` returns the values of the four lower and the four upper terms of the PNS bounds at every row of `q`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `q` | array of shape `(rows, 8)` or `(8,)` | required | Distributions of the arm-augmented outcome. |
| `pi` | array of shape `(3,)` | required | Allocation probabilities of the design arms. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |
| `arms` | `str` | `"all"` | Terms of the bounds: `"all"` for the Tian-Pearl terms of all design arms, `"forced"` for the terms of the two forced-treatment arms only, the Frechet bounds `max{0, P(y_x) - P(y_x')}` and `min{P(y_x), P(y'_x')}`, valid without the free-choice arm and without the assumption on the mode of assignment. |

**Returns.** A tuple `(lower, upper)` of two arrays of shape `(rows, 4)` in the order of `pns_terms`. The largest lower value of a row is the lower bound at the row and the smallest upper value the upper bound.

### `binding_pattern`

```python
def binding_pattern(q: np.ndarray, pi: np.ndarray, x: int = 1, y: int = 1
                    ) -> tuple[np.ndarray, np.ndarray]
```

`binding_pattern` returns the index of the first binding lower term and of the first binding upper term at every row of `q`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `q` | array of shape `(rows, 8)` or `(8,)` | required | Distributions of the arm-augmented outcome. |
| `pi` | array of shape `(3,)` | required | Allocation probabilities of the design arms. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |

**Returns.** A tuple `(lower, upper)` of two integer arrays of shape `(rows,)` with values from 0 to 3. The code of a pattern in `pattern_cells` is `4 * lower + upper`.

**Statistical meaning.** The partition of the rows by the binding pattern, at most sixteen strata, loses no width against the full covariates; the test suite checks the property.

### `margin`

```python
def margin(q: np.ndarray, pi: np.ndarray, x: int = 1, y: int = 1) -> np.ndarray
```

`margin` returns the gap between the narrowest and the second narrowest pair of terms at every row of `q`: the distance of the row from a change of the binding pattern, in units of width.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `q` | array of shape `(rows, 8)` or `(8,)` | required | Distributions of the arm-augmented outcome. |
| `pi` | array of shape `(3,)` | required | Allocation probabilities of the design arms. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |

**Returns.** A nonnegative array of shape `(rows,)`. A margin of zero marks a row with tied pairs.

### `stratified_width`

```python
def stratified_width(q: np.ndarray, memberships: np.ndarray, pi: np.ndarray,
                     weights: np.ndarray | None = None, x: int = 1, y: int = 1
                     ) -> tuple[float, float]
```

`stratified_width` returns the lower and the upper bound of a stratifier on rows of distributions: the bounds at the mean distribution of every stratum, averaged over the strata with the probabilities of the strata.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `q` | array of shape `(rows, 8)` | required | Distributions of the arm-augmented outcome. |
| `memberships` | array of shape `(rows, k)` | required | Memberships of every row in the strata, hard or soft. |
| `pi` | array of shape `(3,)` | required | Allocation probabilities of the design arms. |
| `weights` | array of shape `(rows,)` or `None` | `None` | Probabilities of the rows. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |

**Returns.** A tuple `(lower, upper)` of two `float` values; the width of the stratified bounds is `upper - lower`. Strata without probability are left out.

### `width_lost`

```python
def width_lost(q: np.ndarray, memberships: np.ndarray, pi: np.ndarray,
               weights: np.ndarray | None = None, x: int = 1, y: int = 1) -> float
```

`width_lost` returns the width lost by a stratifier against the rows of `q`, each row a stratum: `(L_C - L_T) + (U_T - U_C)`, with `L_C`, `U_C` the bounds of the full covariates and `L_T`, `U_T` the bounds of the stratifier.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `q` | array of shape `(rows, 8)` | required | Distributions of the arm-augmented outcome. |
| `memberships` | array of shape `(rows, k)` | required | Memberships of every row in the strata. |
| `pi` | array of shape `(3,)` | required | Allocation probabilities of the design arms. |
| `weights` | array of shape `(rows,)` or `None` | `None` | Probabilities of the rows. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |

**Returns.** The loss as a `float`, zero or positive up to rounding.

**Statistical meaning.** The loss is zero for the partition by the binding pattern and at most the certificate of `width_loss_certificate` at `covariate_information`. In the test suite the loss also stays under the same certificate evaluated at `pattern_information`, for equal allocation.

### `pattern_cells`

```python
def pattern_cells(q: np.ndarray, memberships: np.ndarray, pi: np.ndarray,
                  weights: np.ndarray | None = None, x: int = 1, y: int = 1
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
```

`pattern_cells` returns the cells of the refinement of a stratifier by the binding pattern. Soft memberships spread a row over the strata.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `q` | array of shape `(rows, 8)` | required | Distributions of the arm-augmented outcome. |
| `memberships` | array of shape `(rows, k)` | required | Memberships of every row in the strata. |
| `pi` | array of shape `(3,)` | required | Allocation probabilities of the design arms. |
| `weights` | array of shape `(rows,)` or `None` | `None` | Probabilities of the rows. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |

**Returns.** A tuple `(p_tb, t_idx, b_idx, q_tb)` with one entry per cell of positive probability: the probability of the cell, the stratum of the cell, the pattern of the cell as the code `4 * lower + upper`, and the mean distribution of the rows of the cell, an array of shape `(cells, 8)`.

### `pattern_loss`

```python
def pattern_loss(q: np.ndarray, memberships: np.ndarray, pi: np.ndarray,
                 weights: np.ndarray | None = None, x: int = 1, y: int = 1) -> float
```

`pattern_loss` returns the width lost by a stratifier, computed from the binding patterns of the strata: for every stratum the smallest, over the sixteen pairs of terms, of the expected gap between the pair and the binding pair of a pattern, with the patterns weighted by the shares of the patterns in the stratum.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `q` | array of shape `(rows, 8)` | required | Distributions of the arm-augmented outcome. |
| `memberships` | array of shape `(rows, k)` | required | Memberships of every row in the strata. |
| `pi` | array of shape `(3,)` | required | Allocation probabilities of the design arms. |
| `weights` | array of shape `(rows,)` or `None` | `None` | Probabilities of the rows. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |

**Returns.** The loss as a `float`, equal to `width_lost` (the test suite checks the equality to `1e-10`).

**Statistical meaning.** The identity shows where a stratifier loses width: in the strata which mix binding patterns.

### `pattern_information`

```python
def pattern_information(q: np.ndarray, memberships: np.ndarray, pi: np.ndarray,
                        weights: np.ndarray | None = None, x: int = 1, y: int = 1) -> float
```

`pattern_information` returns the conditional mutual information `I(B; V | T)` in nats between the binding pattern `B` of a row and the arm-augmented outcome `V` given the stratum `T`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `q` | array of shape `(rows, 8)` | required | Distributions of the arm-augmented outcome. |
| `memberships` | array of shape `(rows, k)` | required | Memberships of every row in the strata. |
| `pi` | array of shape `(3,)` | required | Allocation probabilities of the design arms. |
| `weights` | array of shape `(rows,)` or `None` | `None` | Probabilities of the rows. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |

**Returns.** The information as a nonnegative `float`.

**Statistical meaning.** The information is at most `I(C; V | T)`, the information between the rows and `V` given the stratum (`covariate_information`), and vanishes when every stratum holds one binding pattern.

### `covariate_information`

```python
def covariate_information(q: np.ndarray, memberships: np.ndarray,
                          weights: np.ndarray | None = None) -> float
```

`covariate_information` returns the conditional mutual information `I(C; V | T)` in nats between the rows and the arm-augmented outcome given the stratum: the sum over rows and strata of `P(t, c) KL(q_c || q_t)`, with `q_t` the mean distribution of stratum `t`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `q` | array of shape `(rows, 8)` | required | Distributions of the arm-augmented outcome. |
| `memberships` | array of shape `(rows, k)` | required | Memberships of every row in the strata. |
| `weights` | array of shape `(rows,)` or `None` | `None` | Probabilities of the rows. |

**Returns.** The information as a nonnegative `float`, the first argument of `width_loss_certificate`.

### `pattern_error`

```python
def pattern_error(q: np.ndarray, memberships: np.ndarray, pi: np.ndarray,
                  weights: np.ndarray | None = None, x: int = 1, y: int = 1) -> float
```

`pattern_error` returns the probability of a binding pattern of a row different from the most frequent binding pattern of the stratum of the row: the error of predicting the pattern from the stratum.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `q` | array of shape `(rows, 8)` | required | Distributions of the arm-augmented outcome. |
| `memberships` | array of shape `(rows, k)` | required | Memberships of every row in the strata. |
| `pi` | array of shape `(3,)` | required | Allocation probabilities of the design arms. |
| `weights` | array of shape `(rows,)` or `None` | `None` | Probabilities of the rows. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |

**Returns.** The error as a `float` between zero and one; zero when every stratum holds one binding pattern.

## `ibstrata.latent`

The module holds a relevance model with latent classes. The arm-augmented outcome depends on the covariates through `k` latent classes. The class of a person follows a multinomial logistic regression on the covariates, and every class has one distribution of the observed cell within every design arm. All design arms enter one likelihood, so the class regression is fitted on all persons. The fitted distribution of a person is the mixture of the class distributions with the class probabilities of the person, a point of the simplex spanned by `k` distributions. The classes serve as strata (`LatentClassRelevance.memberships`), and the fitted distributions serve every rule which reads fitted distributions, for example `unit_term_bounds` and `DistributionEncoder`.

### `LatentClassRelevance`

```python
@dataclass
class LatentClassRelevance:
    k: int = 3
    penalty: float = 1.0
    pseudo: float = 1.0
    max_iter: int = 60
    tol: float = 1e-3
    seed: int = 0
    feature_columns: np.ndarray | None = None
    coef_: np.ndarray | None = None
    intercept_: np.ndarray | None = None
    cells_: np.ndarray | None = None
    history_: list[float] = field(default_factory=list)
    _center: np.ndarray | None = None
    _scale: np.ndarray | None = None
    _shape: tuple[int, int] = (2, 2)
    _pi: np.ndarray | None = None
```

`LatentClassRelevance` is the latent-class model of the arm-augmented outcome, fitted by EM. The class probabilities `P(t | c)` follow a multinomial logistic regression on the standardized features with the penalty of `penalty / 2` times the squared norm of the coefficients. The cell distribution `P(x, y | t, s)` is one distribution for every class `t` and design arm `s`, estimated with `pseudo` observations at the pooled proportions of the arm, which keep every probability positive. The model is both a relevance model (`fit`, `predict`) and an encoder (`fit`, `memberships`).

| Field | Type | Default | Meaning |
|---|---|---|---|
| `k` | `int` | `3` | Number of latent classes, at least one. |
| `penalty` | `float` | `1.0` | Ridge penalty of the class regression. |
| `pseudo` | `float` | `1.0` | Number of pseudo-observations of every class in every design arm, placed at the pooled proportions of the arm. |
| `max_iter` | `int` | `60` | Largest number of EM iterations. |
| `tol` | `float` | `1e-3` | EM stops when no class probability of a person changes by more than `tol`. |
| `seed` | `int` | `0` | Seed of the k-means start of `default_start`. |
| `feature_columns` | integer array or `None` | `None` | Columns of the features the model reads. `None` takes all columns. |
| `coef_` | array of shape `(k, d)` or `None` | `None` | Result of `fit`: coefficients of the class regression on the standardized features. |
| `intercept_` | array of shape `(k,)` or `None` | `None` | Result of `fit`: intercepts of the class regression. |
| `cells_` | array of shape `(k, n_cells)` or `None` | `None` | Result of `fit`: the distribution of the observed cell of every class, every design arm normalized to one. |
| `history_` | list of `float` | empty list | Result of `fit`: the penalized log-likelihood of every EM iteration, followed by the value at the returned parameters. |

#### `LatentClassRelevance.default_start`

```python
def default_start(self, data: Design) -> np.ndarray
```

`default_start` returns the default starting memberships of EM: the k-means clusters (`DistributionEncoder` with the rule `"kmeans"` and the seed of the model) of the fitted distributions of the logistic relevance model with the penalty and the feature columns of the model.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Fitting persons. |

**Returns.** One-hot memberships of shape `(data.n, k)`.

#### `LatentClassRelevance.fit`

```python
def fit(self, data: Design, start: np.ndarray | None = None) -> LatentClassRelevance
```

`fit` fits the model by EM. The responsibilities start from `0.9 * start + 0.1 / k`. Every iteration updates the cell distributions of the classes in closed form, runs up to 25 steps of L-BFGS-B on the class regression, and recomputes the responsibilities. After the last iteration the class regression is refined with up to 200 steps.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Fitting persons with all design arms present. |
| `start` | array of shape `(n, j)` with `j <= k`, or `None` | `None` | Starting memberships of the persons in at most `k` classes, one row per person. `None` takes `default_start(data)`, or one class for `k = 1`. |

**Returns.** The fitted model, with `coef_`, `intercept_`, `cells_` and `history_` set.

**Raises.** `ValueError` when `k` is under one; `ValueError` when a design arm of positive allocation probability holds no person; `ValueError` unless `start` has one row per person and at most `k` columns. An arm of allocation probability zero, the free-choice arm of a two-arm design, keeps uniform class distributions, and the fitted distributions give its cells the probability zero.

**Statistical meaning.** Every iteration raises the penalized likelihood recorded in `history_`; the test suite checks the rise. EM finds a local optimum which depends on the starting memberships. On populations of regimes the test suite finds a smaller error of the fitted distributions than under the logistic relevance model.

#### `LatentClassRelevance.class_probabilities`

```python
def class_probabilities(self, data: Design) -> np.ndarray
```

`class_probabilities` returns the class probabilities `P(t | c)` of the persons from the class regression.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons to predict; the model reads the features. |

**Returns.** An array of shape `(data.n, k)` with rows summing to one.

#### `LatentClassRelevance.predict`

```python
def predict(self, data: Design) -> np.ndarray
```

`predict` returns the fitted distributions of the arm-augmented outcome in the layout of `ibstrata.bounds.arms`: the mixture of the class distributions, weighted by the allocation probabilities of the fitting design, with the class probabilities of the person. The probabilities are floored at `1e-12` and every row is scaled to sum to one.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons to predict. |

**Returns.** An array of shape `(data.n, n_cells)`. The cells of arm `s` sum to the allocation probability `pi[s]`.

#### `LatentClassRelevance.memberships`

```python
def memberships(self, data: Design) -> np.ndarray
```

`memberships` returns hard classes as strata: a one in the class with the largest probability of the person.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons to assign. |

**Returns.** One-hot memberships of shape `(data.n, k)`.

#### `LatentClassRelevance.log_probability`

```python
def log_probability(self, data: Design) -> float
```

`log_probability` returns the mean log probability of the observed cell given the design arm and the covariates, the predictive fit of the model on `data`. The value equals `ibstrata.choice.log_probability(model, data)`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons with observed cells, for example persons outside the fitting sample. |

**Returns.** The mean log probability as a `float`; a larger value means a better predictive fit.

## `ibstrata.choice`

The module holds the choices made inside the fitting sample. A selection map sends the covariates of a person to one lower and one upper term of the bounds. Every map which is fixed without the persons of a fold gives valid bounds on the fold, so the first stage and the form of the map can be chosen freely from the persons outside the fold. The module holds the two criteria of the choice. The predictive fit of a relevance model, the mean log probability of the observed cells of persons outside the fit of the model, chooses among first stages (`log_probability`, `tune_model`, `TunedRelevance`). The gain in the width of the bounds against one pair of terms chooses the number of strata or classes and the family of the map (`strata_gains` in `ibstrata.strata`, `person_gains`, `map_gains`, `choose_family`). `inner_split` gives the split shared by all criteria.

The gain is an estimate of the width of the bounds of a map and leaves the sampling error of the selected map aside; a map with narrower bounds can come with a longer interval.

### `inner_split`

```python
def inner_split(data: Design, seed: int | np.random.SeedSequence = 0) -> np.ndarray
```

`inner_split` returns the inner split of the fitting persons into two halves within the design arms. `tune_model`, `person_gains`, `map_gains` and `strata_gains` use the split of the same `seed`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Fitting persons. |
| `seed` | `int` or `numpy.random.SeedSequence` | `0` | Seed of the split. |

**Returns.** An integer array of shape `(n,)`: 0 for the half on which candidates are fitted and 1 for the half on which candidates are judged. The sizes of the two halves within a design arm differ by at most one. For an integer seed the labels equal `fold_labels(data, 2, seed)`.

### `log_probability`

```python
def log_probability(model: object, data: Design, rows: np.ndarray | None = None) -> float
```

`log_probability` returns the mean log probability which a relevance model gives the observed cell of a person, given the design arm and the covariates: the mean of `log(q[i, cell_i] / pi[arm_i])` with `q` the fitted distributions and `pi` the allocation probabilities of `data`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `model` | relevance model | required | Fitted model with `predict(data)`. |
| `data` | `Design` | required | Persons with observed cells. |
| `rows` | integer array or `None` | `None` | Persons entering the mean. `None` takes all persons. |

**Returns.** The mean log probability as a `float`. Evaluated on persons outside the fit of the model, the value is the predictive fit.

### `tune_model`

```python
def tune_model(data: Design, candidates: Mapping[Hashable, Callable[[], object]],
               seed: int = 0) -> tuple[Hashable, dict[Hashable, float]]
```

`tune_model` chooses a relevance model by the predictive fit on an inner split. Every candidate is fitted on the first half of `inner_split(data, seed)` and scored by `log_probability` on the second half.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Fitting persons. |
| `candidates` | mapping from a key to a callable without arguments | required | Every callable returns a new model with `fit(data)` and `predict(data)`. A key names a candidate, for example a penalty or a number of classes. |
| `seed` | `int` | `0` | Seed of the inner split. |

**Returns.** A tuple `(best, scores)`: the key of the candidate with the largest score, the first one among equals, and the dictionary of the scores of all candidates.

**Raises.** `ValueError` for an empty mapping of candidates.

### `TunedRelevance`

```python
@dataclass
class TunedRelevance:
    candidates: Mapping[Hashable, Callable[[], object]]
    seed: int = 0
    key_: Hashable | None = None
    scores_: dict = field(default_factory=dict)
    model_: object | None = None
```

`TunedRelevance` is a relevance model chosen among candidates by the predictive fit on an inner split. The choice reads the fitting persons only, so a cross-fitted model of the class is fitted out of fold like any other model.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `candidates` | mapping from a key to a callable without arguments | required | Every callable returns a new relevance model; a key is, for example, a penalty. |
| `seed` | `int` | `0` | Seed of the inner split of `tune_model`. |
| `key_` | key or `None` | `None` | Result of `fit`: the key of the chosen candidate. |
| `scores_` | dictionary | empty dictionary | Result of `fit`: the score of every candidate. |
| `model_` | relevance model or `None` | `None` | Result of `fit`: the chosen candidate fitted on all persons. |

#### `TunedRelevance.fit`

```python
def fit(self, data: Design) -> TunedRelevance
```

`fit` chooses the key with `tune_model` and fits the model of the key on all persons of `data`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Fitting persons. |

**Returns.** The fitted model, with `key_`, `scores_` and `model_` set.

**Raises.** `ValueError` for an empty mapping of candidates; the errors of the candidates.

#### `TunedRelevance.predict`

```python
def predict(self, data: Design) -> np.ndarray
```

`predict` returns the fitted distributions of the chosen model.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons to predict. |

**Returns.** An array of shape `(data.n, n_cells)`.

#### `TunedRelevance.memberships`

```python
def memberships(self, data: Design) -> np.ndarray
```

`memberships` returns the memberships of the chosen model, for candidates whose classes serve as strata, for example `LatentClassRelevance`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons to assign. |

**Returns.** The membership array of the chosen model.

### `person_gains`

```python
def person_gains(data: Design, models: Mapping[Hashable, Callable[[], object]],
                 seed: int = 0, shrink: float = 20.0, weights: np.ndarray | None = None,
                 x: int = 1, y: int = 1) -> dict[Hashable, tuple[float, float]]
```

`person_gains` measures the gain in the width of the bounds with the terms of every person selected at a fitted distribution, against one pair of terms, inside `data`. The inner split and the reference are the split and the reference of `strata_gains`: every model is fitted on the first half, the terms of the persons of the second half are selected at the fitted distributions, and the width of the selected terms is compared with the width of one pair of terms selected on the first half. The gain is the mean paired difference of the two widths, as a sum over the design arms.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Fitting persons of a design with a binary treatment and a binary outcome. |
| `models` | mapping from a key to a callable without arguments | required | Every callable returns a new relevance model. |
| `seed` | `int` | `0` | Seed of the inner split. |
| `shrink` | `float` | `20.0` | Weight, in persons per design arm, of the pooled proportions in the selection of the reference pair. |
| `weights` | array of shape `(n,)` or `None` | `None` | Inverse probabilities of the design arm of every person given the covariates. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |

**Returns.** A dictionary from every key to a tuple `(gain, standard_error)`.

**Raises.** `ValueError` unless the design has a binary treatment and a binary outcome; `ValueError` when a design arm holds fewer than two persons of the second half.

**Statistical meaning.** With exact distributions the gain estimates the difference between the width of the bounds without covariates and the width of the bounds of the full covariates; the test suite checks the agreement. A model with one class gives the gain zero.

### `map_gains`

```python
def map_gains(data: Design, inner: np.ndarray,
              maps: Mapping[Hashable, tuple[str, object] | None], shrink: float = 20.0,
              weights: np.ndarray | None = None, x: int = 1, y: int = 1
              ) -> dict[Hashable, tuple[float, float]]
```

`map_gains` measures the gain in the width of the bounds of fitted selection maps against one pair of terms, on the second half of an inner split. The function measures maps which are already fitted, so one fit of a relevance model serves the choice of the penalty, of the number of strata and of the family. The terms of strata and the one pair of terms of the reference are selected from the proportions of the persons with the label 0.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Fitting persons of a design with a binary treatment and a binary outcome. |
| `inner` | integer array of shape `(n,)` | required | Labels of `inner_split`: 0 for the persons the maps were fitted on, 1 for the persons the maps are judged on. |
| `maps` | mapping from a key to a map | required | Every map has the form of `fold_scores` and is fitted on the persons with the label 0: `("strata", encoder)`, `("person", model)` or `None` for one pair of terms. |
| `shrink` | `float` | `20.0` | Weight, in persons per design arm, of the pooled proportions in the selection. |
| `weights` | array of shape `(n,)` or `None` | `None` | Inverse probabilities of the design arm of every person given the covariates. |
| `x` | `int` | `1` | Index of the treatment of interest. |
| `y` | `int` | `1` | Index of the outcome of interest. |

**Returns.** A dictionary from every key to a tuple `(gain, standard_error)`: the mean paired difference between the width of the reference and the width of the map among the persons with the label 1, as a sum over the design arms, with the standard error. The map `None` has the gain zero.

**Raises.** `ValueError` unless the design has a binary treatment and a binary outcome; `ValueError` for a map of another form; `ValueError` when a design arm holds fewer than two persons with the label 1.

**Statistical meaning.** The gains repeat the gains of `strata_gains` for encoders and of `person_gains` for relevance models fitted on the same half; the test suite checks both equalities.

### `choose_family`

```python
def choose_family(gains: Mapping[Hashable, Mapping[int, tuple[float, float]]],
                  threshold: float = 0.0) -> tuple[Hashable | None, dict[Hashable, int]]
```

`choose_family` returns the family of selection maps with the largest gain. Within every family `choose_strata` gives the number of strata or classes; the value of a family is the gain at the chosen number, or zero when the chosen number is one.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `gains` | mapping from a family to a mapping from `int` to a tuple `(gain, standard_error)` | required | `gains[family][k]` is the gain of the family with `k` strata or classes and the standard error of the gain. |
| `threshold` | `float` | `0.0` | Threshold of `choose_strata`, in standard errors. |

**Returns.** A tuple `(family, numbers)`: the family with the largest value, the first one among equals, and the dictionary of the chosen number of every family. The family is `None` when no family has a positive value, the case of one pair of terms for all persons.

## `ibstrata.twostage`

The module holds the two-stage selection of binding terms. A reach-practice bottleneck (`ReachPracticeEncoder` in `ibstrata.stratify`) compresses the pre-treatment features into the memberships of the reach and practice regimes. A latent class model of the arm-augmented outcome (`LatentClassRelevance` in `ibstrata.latent`) with the memberships as its covariates gives the fitted distribution of every person, and the binding Tian-Pearl terms of the person are selected at the fitted distribution (`fold_scores` in `ibstrata.selection`). The latent class model is tuned inside the training sample as in the proposed estimator of the method study. With the selection maps of `two_stage_maps`, `fold_scores`, `score_bounds`, `simultaneous_interval` and `intersect` give the estimates, the intervals and the combined interval, and `label_bounds` with the labels of `aligned_reach_labels` gives the bounds of the reach regimes.

### `K_VALUES`

```python
K_VALUES = (2, 3, 4, 6)
```

`K_VALUES` is the tuple of the candidate numbers of classes of `tuned_classes`.

### `LOGISTIC_PENALTIES`

```python
LOGISTIC_PENALTIES = (1.0, 10.0, 100.0)
```

`LOGISTIC_PENALTIES` is the tuple of the candidate penalties of the logistic first-stage model whose fitted distributions start the latent class model.

### `CLASS_PENALTIES`

```python
CLASS_PENALTIES = (1.0, 10.0, 30.0)
```

`CLASS_PENALTIES` is the tuple of the candidate penalties of the class-membership regression of the latent class model.

### `memberships_design`

```python
def memberships_design(encoder, data: Design) -> Design
```

`memberships_design` returns the persons of `data` with the reach and the practice memberships that a fitted bottleneck assigns as their features: the columns of `encoder.regime_memberships(data)`, reach regimes first. Design arms, treatments, outcomes, `m`, `n_y` and `pi` are those of `data`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `encoder` | fitted `ReachPracticeEncoder` | required | Bottleneck with `regime_memberships(data)`. |
| `data` | `Design` | required | Persons to map. |

**Returns.** A `Design` with the same persons and the memberships as features.

### `MembershipModel`

```python
@dataclass
class MembershipModel:
    encoder: object
    model: object
```

`MembershipModel` is a fitted model whose covariates are the memberships that one fitted bottleneck assigns. A selection map `("person", MembershipModel(encoder, model))` selects the terms of every person at the fitted distribution of `model` at the person's memberships.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `encoder` | fitted `ReachPracticeEncoder` | required | Bottleneck that maps the features to memberships. |
| `model` | fitted relevance model | required | Model with `predict(data)` fitted on memberships of the same bottleneck. |

#### `MembershipModel.predict`

```python
def predict(self, data: Design) -> np.ndarray
```

`predict` maps the persons of `data` through `encoder` with `memberships_design` and returns the fitted distributions of `model`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | Persons with the original features. |

**Returns.** An array of shape `(data.n, 8)`: the fitted distribution of the arm-augmented outcome of every person.

### `TunedClasses`

```python
@dataclass
class TunedClasses:
    model: LatentClassRelevance
    k: int
    penalty: float
    logistic_penalty: float
    fit: dict = field(default_factory=dict)
```

`TunedClasses` holds the tuned latent class model of one training sample and its choices.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `model` | `LatentClassRelevance` | required | Model fitted on all persons of the training sample. |
| `k` | `int` | required | Chosen number of classes. |
| `penalty` | `float` | required | Chosen penalty of the class-membership regression. |
| `logistic_penalty` | `float` | required | Chosen penalty of the logistic first-stage model of the start. |
| `fit` | `dict` | `{}` | Log probability of the second half of the inner split for every number of classes, at its chosen penalty. |

### `tuned_classes`

```python
def tuned_classes(part: Design, split_seed=0, kseed: int = 0,
                  k_values: Sequence[int] = K_VALUES,
                  logistic_penalties: Sequence[float] = LOGISTIC_PENALTIES,
                  class_penalties: Sequence[float] = CLASS_PENALTIES) -> TunedClasses
```

`tuned_classes` fits the latent class model of the proposed estimator of the method study on the persons of `part`. On the inner split in halves of `inner_split(part, split_seed)`, the logistic first-stage model is fitted on the first half for every penalty of `logistic_penalties` and the penalty with the largest log probability of the second half is kept. For every number of classes of `k_values`, the latent class model starts from the k-means clusters of the fitted distributions of that logistic model, is fitted on the first half for every penalty of `class_penalties`, and the penalty with the largest log probability of the second half is kept. The number of classes with the largest log probability is chosen, and the model is refitted on all persons of `part` from the k-means clusters of the fitted distributions of the logistic model with the chosen penalty fitted on all persons. Ties keep the first candidate.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `part` | `Design` | required | Training sample. |
| `split_seed` | `int` or `numpy.random.SeedSequence` | `0` | Seed of the inner split. |
| `kseed` | `int` | `0` | Seed of the k-means clusters of the start. |
| `k_values` | sequence of `int` | `K_VALUES` | Candidate numbers of classes. |
| `logistic_penalties` | sequence of `float` | `LOGISTIC_PENALTIES` | Candidate penalties of the logistic first-stage model. |
| `class_penalties` | sequence of `float` | `CLASS_PENALTIES` | Candidate penalties of the latent class model. |

**Returns.** A `TunedClasses`.

### `two_stage_maps`

```python
def two_stage_maps(data: Design, fold_of: np.ndarray, encoders: Sequence, split_seeds,
                   kseed: int = 0) -> tuple[list, list[TunedClasses]]
```

`two_stage_maps` returns the selection maps of the two-stage estimator, one per fold, in the form of `fold_scores`. The latent class model of fold `f` is fitted by `tuned_classes` on the persons outside the fold, with the memberships that `encoders[f]` assigns to them as covariates; the map of the fold selects the terms of the persons of the fold at the fitted distributions of the model at the memberships of the same bottleneck.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | `Design` | required | All persons. |
| `fold_of` | integer array | required | Fold of every person. |
| `encoders` | sequence of fitted `ReachPracticeEncoder` | required | `encoders[f]` is fitted without the persons of fold `f`, in the order of the sorted fold labels, for example the encoders of a `CrossFit`. |
| `split_seeds` | sequence of seeds | required | `split_seeds[f]` seeds the inner split of fold `f`. |
| `kseed` | `int` | `0` | Seed of the k-means clusters of the starts. |

**Returns.** A tuple `(maps, tuned)`: the list of maps `("person", MembershipModel)` and the list of `TunedClasses` of the folds.

### `aligned_reach_labels`

```python
def aligned_reach_labels(encoders: Sequence, data: Design, fold_of: np.ndarray) -> np.ndarray
```

`aligned_reach_labels` returns the reach regime of every person as a label fixed without the person's fold: the reach regime with the largest membership assigned by the encoder fitted without the fold. The regimes of every further encoder are matched to those of the first encoder by the Hungarian assignment on the agreement `sum_i P_0(t | i) P_f(t' | i)` over all persons; a regime without a partner gets a label of its own, so a label can be missing from a fold.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `encoders` | sequence of fitted `ReachPracticeEncoder` | required | `encoders[f]` is fitted without the persons of fold `f`. |
| `data` | `Design` | required | All persons. |
| `fold_of` | integer array | required | Fold of every person. |

**Returns.** An integer array of shape `(data.n,)` with the label of every person, for `label_bounds` in `ibstrata.selection`.

## `ibstrata.simulate`

The module holds data-generating processes with known probabilities of causation, for a binary treatment and a binary outcome with `x = 1` the treatment of interest. Every person has a response type, the pair of potential outcomes `(Y_{x'}, Y_x)`: never `(0, 0)`, helped `(0, 1)`, hurt `(1, 0)` and always `(1, 1)`. PNS is the share of helped persons. The natural choice of treatment can depend on the response type, which confounds the free-choice arm. The design arms are randomized with known probabilities: the forced arm of `x'`, the forced arm of `x` and the free-choice arm. The population values of PNS, PN and PS and the population margins follow from the parameters without sampling.

The module offers four kinds of populations: latent regimes with binary features (`RegimeDGP`, `make_regime_dgp`, `make_two_regime_dgp`), regimes expressed in tap-order blocks (`TapRegimeDGP`, `TapTaskModel`), continuous covariates without regimes (`IndexDGP`, `make_index_dgp`) and regimes whose allocation probabilities depend on the covariates (`CovariateArmDGP`, `with_covariate_arms`). Arrays of response-type probabilities hold the columns in the order never, helped, hurt, always.

### `TYPES`

```python
TYPES = {"never": (0, 0), "helped": (0, 1), "hurt": (1, 0), "always": (1, 1)}
```

`TYPES` maps the name of every response type to the pair of potential outcomes `(Y_{x'}, Y_x)`.

### `RegimeDGP`

```python
@dataclass
class RegimeDGP:
    regime_probs: np.ndarray  # (k,)
    feature_probs: np.ndarray  # (k, d)
    type_probs: np.ndarray  # (k, 4) in the order never, helped, hurt, always
    choice_base: np.ndarray  # (k,) logit of choosing x = 1 by regime
    confounding: float  # added to the logit for helped, subtracted for hurt
    pi: np.ndarray  # (3,) forced x' arm, forced x arm, choice arm
    decoy_probs: np.ndarray | None = None  # (n_decoy_clusters, d_decoy) feature probabilities
    level_selection: float = 0.0  # added to the logit for always, subtracted for never
```

`RegimeDGP` is a population of latent regimes. A person draws a regime, binary pre-treatment features whose probabilities depend on the regime, a response type whose probabilities depend on the regime, and a natural choice of treatment whose probability depends on the regime and the response type.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `regime_probs` | array of shape `(k,)` | required | Probabilities of the regimes. |
| `feature_probs` | array of shape `(k, d)` | required | Probability of the value one of every binary feature in every regime. |
| `type_probs` | array of shape `(k, 4)` | required | Probabilities of the response types never, helped, hurt, always in every regime. |
| `choice_base` | array of shape `(k,)` | required | Logit of choosing `x = 1` in every regime. |
| `confounding` | `float` | required | Shift of the choice logit: added for helped persons and subtracted for hurt persons. |
| `pi` | array of shape `(3,)` | required | Allocation probabilities: forced arm of `x'`, forced arm of `x`, free-choice arm. |
| `decoy_probs` | array of shape `(clusters, d_decoy)` or `None` | `None` | Feature probabilities of decoy clusters, independent of the regimes and of the response types. `None` gives a population without decoy features. |
| `level_selection` | `float` | `0.0` | Shift of the choice logit: added for always persons and subtracted for never persons, a selection on the level of the outcome. Zero gives the populations of versions before 0.11.0. |

With `pi = (1/2, 1/2, 0)` (for example through `dataclasses.replace`), `sample` draws a two-arm design without the free-choice arm of the same population; the free-choice arm then holds no persons, and the selection functions serve the terms of the forced-treatment arms (`arms = "forced"`).

#### `RegimeDGP.k`

```python
@property
def k(self) -> int
```

`k` is the number of regimes.

#### `RegimeDGP.choice_prob`

```python
def choice_prob(self) -> np.ndarray
```

`choice_prob` returns the probability of choosing `x = 1` for every regime and response type: the logistic function of the regime logit, plus `confounding` for helped persons and minus `confounding` for hurt persons.

**Returns.** An array of shape `(k, 4)`.

#### `RegimeDGP.regime_margins`

```python
def regime_margins(self) -> list[Margins]
```

`regime_margins` returns the population margins of every regime.

**Returns.** A list of `k` `Margins` objects with two treatment values and two outcome values.

#### `RegimeDGP.truth`

```python
def truth(self) -> dict[str, float]
```

`truth` returns the population values of PNS, PN and PS for `x = 1`, `y = 1`. PNS is the share of helped persons. PN is the probability of a helped person choosing `x = 1`, divided by `P(X = 1, Y = 1)`. PS is the probability of a helped person choosing `x = 0`, divided by `P(X = 0, Y = 0)`.

**Returns.** A dictionary with the keys `"PNS"`, `"PN"` and `"PS"`.

#### `RegimeDGP.oracle_bounds`

```python
def oracle_bounds(self)
```

`oracle_bounds` returns the population bounds stratified by the true regime, `stratified_tian_pearl` at the regime margins with the regime probabilities as weights.

**Returns.** A `BinaryBounds` object. The latent regime is unobserved in a sample; the bounds serve as the reference of simulations with known regimes.

#### `RegimeDGP.marginal_bounds`

```python
def marginal_bounds(self)
```

`marginal_bounds` returns the population bounds without covariates, `tian_pearl` at the mixture of the regime margins.

**Returns.** A `BinaryBounds` object. The oracle bounds lie inside the marginal bounds and contain the truth.

#### `RegimeDGP.regime_distributions`

```python
def regime_distributions(self) -> np.ndarray
```

`regime_distributions` returns the distribution of the arm-augmented outcome `V` in every regime, assembled with the allocation probabilities `pi`.

**Returns.** An array of shape `(k, 8)`.

#### `RegimeDGP.posterior`

```python
def posterior(self, features: np.ndarray) -> np.ndarray
```

`posterior` returns the exact probabilities of the regimes given the features. Decoy features are independent of the regime and are left out: the function reads the first `d` columns.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `features` | array of shape `(rows, d)` or wider | required | Binary features, for example `data.features` of a sample. |

**Returns.** An array of shape `(rows, k)` with rows summing to one.

#### `RegimeDGP.exact_relevance`

```python
def exact_relevance(self, features: np.ndarray) -> np.ndarray
```

`exact_relevance` returns the exact distribution `q_c = P(V | features)` of the arm-augmented outcome for every row of features: the mixture of the regime distributions with the posterior probabilities of the regimes.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `features` | array of shape `(rows, d)` or wider | required | Binary features. |

**Returns.** An array of shape `(rows, 8)`. The bounds at the exact distributions, averaged over the persons, are the bounds of the full covariates.

#### `RegimeDGP.sample`

```python
def sample(self, n: int, rng: np.random.Generator)
```

`sample` draws `n` persons.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `n` | `int` | required | Number of persons. |
| `rng` | `numpy.random.Generator` | required | Random generator of the draw. |

**Returns.** A tuple `(data, regime)`: a `Design` with `m = 2`, `n_y = 2`, the allocation probabilities `pi` and binary features (the regime features followed by the decoy features), and the latent regime of every person as an integer array of shape `(n,)`.

### `make_regime_dgp`

```python
def make_regime_dgp(k: int = 3, d_signal: int = 12, d_noise: int = 8, separation: float = 0.6,
                    heterogeneity: float = 1.0, confounding: float = 1.0,
                    pi: tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3),
                    helped: Sequence[float] | None = None, hurt: Sequence[float] | None = None,
                    choice_base: Sequence[float] | None = None,
                    type_probs: Sequence[Sequence[float]] | None = None,
                    decoy_clusters: int = 0, d_decoy: int = 0, decoy_separation: float = 0.9,
                    seed: int = 0, level_selection: float = 0.0) -> RegimeDGP
```

`make_regime_dgp` builds a regime population with controlled separation, heterogeneity and confounding. The regimes have equal probabilities. Every regime has a binary prototype over the signal features, and a signal feature equals the prototype with probability `(1 + separation) / 2`. Noise features have probability 1/2 in every regime. Without explicit shares, the helped share of the regimes spreads `heterogeneity` times between 0.05 and 0.55 around 0.30, the hurt share is `0.05 * (1 - helped)`, and the remaining mass splits equally between never and always.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `k` | `int` | `3` | Number of regimes. |
| `d_signal` | `int` | `12` | Number of signal features. |
| `d_noise` | `int` | `8` | Number of noise features. |
| `separation` | `float` | `0.6` | Separation of the regimes in the signal features, between 0 and 1. |
| `heterogeneity` | `float` | `1.0` | Spread of the helped share across the regimes; zero gives the helped share 0.30 in every regime. |
| `confounding` | `float` | `1.0` | Shift of the choice logit, added for helped persons and subtracted for hurt persons. |
| `pi` | tuple of three `float` | `(1 / 3, 1 / 3, 1 / 3)` | Allocation probabilities of the design arms. |
| `helped` | sequence of `k` `float`, or `None` | `None` | Helped share of every regime, set directly. |
| `hurt` | sequence of `k` `float`, or `None` | `None` | Hurt share of every regime, set directly. Regimes with more hurt than helped persons give effects of mixed sign across the regimes. |
| `choice_base` | sequence of `k` `float`, or `None` | `None` | Regime logits of choosing `x = 1`. `None` spaces the logits evenly from -0.8 to 0.8. |
| `type_probs` | array of shape `(k, 4)`, or `None` | `None` | Probabilities of never, helped, hurt, always in every regime. A value overrides `heterogeneity`, `helped` and `hurt`. |
| `decoy_clusters` | `int` | `0` | Number of latent decoy clusters, independent of the regimes and of the response types. |
| `d_decoy` | `int` | `0` | Number of decoy features. Decoy features exist when `decoy_clusters` and `d_decoy` are both positive. |
| `decoy_separation` | `float` | `0.9` | Separation of the decoy clusters in the decoy features: a strong feature structure without information about the effect. |
| `seed` | `int` | `0` | Seed of the prototypes of the regimes and of the decoy clusters. |
| `level_selection` | `float` | `0.0` | Shift of the choice logit, added for always persons and subtracted for never persons. |

**Returns.** A `RegimeDGP`. A sample has `d_signal + d_noise + d_decoy` features.

**Raises.** `ValueError` when the helped and hurt shares of a regime exceed one together.

### `make_two_regime_dgp`

```python
def make_two_regime_dgp(d_signal: int = 8, d_noise: int = 2, separation: float = 0.6,
                        purity: float = 0.85, confounding: float = 1.0,
                        decoy_clusters: int = 0, d_decoy: int = 0,
                        decoy_separation: float = 0.9, seed: int = 0) -> RegimeDGP
```

`make_two_regime_dgp` builds a population of two binary regimes carried by separate feature groups, the setting of `ReachPracticeEncoder`. The regime index is `r = 2 * R_A + R_M`. The first `d_signal + d_noise` features belong to the access group and depend on `R_A` alone; the next `d_signal + d_noise` features belong to the practice group and depend on `R_M` alone. The dominant response types for `(R_A, R_M) = (0, 0), (0, 1), (1, 0), (1, 1)` are never, helped, helped, always, each with the share `purity`; the hurt share is 0.03 and the remaining mass splits between the two other types. The four regimes have equal probabilities, the choice logits run evenly from -0.8 to 0.8, and the three design arms have equal allocation.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `d_signal` | `int` | `8` | Number of signal features of each group. |
| `d_noise` | `int` | `2` | Number of noise features of each group. |
| `separation` | `float` | `0.6` | Separation of the two values of a regime in the signal features of the group. |
| `purity` | `float` | `0.85` | Share of the dominant response type in every regime. |
| `confounding` | `float` | `1.0` | Shift of the choice logit, added for helped persons and subtracted for hurt persons. |
| `decoy_clusters` | `int` | `0` | Number of latent decoy clusters. |
| `d_decoy` | `int` | `0` | Number of decoy features, appended after the two groups. |
| `decoy_separation` | `float` | `0.9` | Separation of the decoy clusters. |
| `seed` | `int` | `0` | Seed of the prototypes. |

**Returns.** A `RegimeDGP` with four regimes.

### `purity_compositions`

```python
def purity_compositions(k: int, purity: float) -> np.ndarray
```

`purity_compositions` returns response-type compositions of `k` regimes. With `purity = 0` every regime has the composition `(0.30, 0.30, 0.03, 0.37)`. Otherwise regime `r` has a dominant type with the share `purity`, the dominant types cycling through always, helped, never; the hurt share is 0.03 and the remaining mass splits equally between the two other types.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `k` | `int` | required | Number of regimes. |
| `purity` | `float` | required | Share of the dominant type, between 0 and 0.97. |

**Returns.** An array of shape `(k, 4)` in the order never, helped, hurt, always, for the argument `type_probs` of `make_regime_dgp`.

### `dominant_type_probs`

```python
def dominant_type_probs(dominant: Sequence[Sequence[str]], purity: float) -> np.ndarray
```

`dominant_type_probs` returns type compositions for a table of dominant types: the dominant type of a cell has the share `purity`, the hurt share is 0.03, and the remaining mass splits equally between the two other types.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `dominant` | sequence of sequences of `str` | required | Table of dominant types, rows over reach regimes and columns over practice regimes; every entry is `"never"`, `"helped"` or `"always"`. |
| `purity` | `float` | required | Share of the dominant type. |

**Returns.** An array of shape `(rows, columns, 4)`, for the field `type_probs` of `TapRegimeDGP`.

### `TapTaskModel`

```python
@dataclass
class TapTaskModel:
    key: str
    items: list[str]
    blocks: list[list[str]]
    means: np.ndarray  # (regimes of the group, items)
    group: str  # "access" or "practice"
    anchor: str | None = "ANCHOR"
    anchor_closes: bool = False
```

`TapTaskModel` describes one tap-order task of a `TapRegimeDGP`. A person taps the cards of a block in decreasing order of perceived utility.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `key` | `str` | required | Name of the task, the prefix of the feature names. |
| `items` | list of `str` | required | Codes of the items of the task. |
| `blocks` | list of lists of `str` | required | The blocks of the task; every block lists the items shown together. |
| `means` | array of shape `(regimes of the group, items)` | required | `means[r]` holds the mean utility of every item in regime `r` of the group of the task, measured from the anchor card (utility 0) in units of the block noise. |
| `group` | `str` | required | `"access"` for a task driven by the reach regime, `"practice"` for a task driven by the practice regime. |
| `anchor` | `str` or `None` | `"ANCHOR"` | Code of the anchor card, which joins every block. `None` gives a task without an anchor. |
| `anchor_closes` | `bool` | `False` | `True` stops the tapping at the anchor: the cards under the anchor stay untapped and tied, as in a Card Surveys block whose anchor closes the block. |

### `TapRegimeDGP`

```python
@dataclass
class TapRegimeDGP:
    tasks: list[TapTaskModel]
    reach_probs: np.ndarray  # (k_a,)
    practice_given_reach: np.ndarray  # (k_a, k_m)
    type_probs: np.ndarray  # (k_a, k_m, 4) never, helped, hurt, always
    choice_base: np.ndarray  # (k_a, k_m) logit of choosing x = 1
    confounding: float = 1.0
    pi: np.ndarray = field(default_factory=lambda: np.full(3, 1 / 3))
    separation: float = 1.0
    person_sd: float = 0.5
    exclusion: float = 0.0
```

`TapRegimeDGP` is a population of reach and practice regimes which persons express in tap-order blocks. A person has a reach regime `a` and a practice regime `m`. In every task of the access group the utility of an item for the person is `separation * means[a, item]` plus a person deviation with the standard deviation `person_sd`; the tasks of the practice group use `m`. In every block the perceived utility adds block noise with standard deviation 1 to the utilities of the person and to the utility 0 of the anchor, and the person taps the cards in decreasing order of perceived utility, down to the anchor in a task whose anchor closes the block. The features of a person are the anchor shares and the precedence shares of `TapTask.features` in `ibstrata.orders`. Response types, choice and outcome follow a `RegimeDGP` on the combined regime `r = a * k_m + m`.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `tasks` | list of `TapTaskModel` | required | The tap-order tasks. |
| `reach_probs` | array of shape `(k_a,)` | required | Probabilities of the reach regimes. |
| `practice_given_reach` | array of shape `(k_a, k_m)` | required | Row `a` holds the probabilities of the practice regimes given the reach regime `a`. |
| `type_probs` | array of shape `(k_a, k_m, 4)` | required | Probabilities of never, helped, hurt, always for every pair of regimes, for example from `dominant_type_probs`. |
| `choice_base` | array of shape `(k_a, k_m)` | required | Logit of choosing `x = 1` for every pair of regimes. |
| `confounding` | `float` | `1.0` | Shift of the choice logit, added for helped persons and subtracted for hurt persons. |
| `pi` | array of shape `(3,)` | three equal probabilities | Allocation probabilities of the design arms. |
| `separation` | `float` | `1.0` | Multiplier of the regime means of the utilities. |
| `person_sd` | `float` | `0.5` | Standard deviation of the person deviation of a utility. |
| `exclusion` | `float` | `0.0` | Share of the persons removed at random before the analysis, standing for failed attention blocks. |

#### `TapRegimeDGP.k_a`

```python
@property
def k_a(self) -> int
```

`k_a` is the number of reach regimes.

#### `TapRegimeDGP.k_m`

```python
@property
def k_m(self) -> int
```

`k_m` is the number of practice regimes.

#### `TapRegimeDGP.regimes`

```python
@property
def regimes(self) -> RegimeDGP
```

`regimes` is the population of the combined regimes as a `RegimeDGP` without binary features. `regimes.truth()`, `regimes.oracle_bounds()` and `regimes.marginal_bounds()` give the population values of the tap-order population.

#### `TapRegimeDGP.feature_names`

```python
def feature_names(self) -> list[str]
```

`feature_names` returns the names of the feature columns of a sample, in the order of the columns: for every task the names `"{key}:anchor:{item}"` of the anchor shares (for a task with an anchor), followed by the names `"{key}:prec:{a}>{b}"` of the precedence shares of every pair of items.

**Returns.** A list of `str`, one name per feature column.

#### `TapRegimeDGP.feature_groups`

```python
def feature_groups(self) -> dict[str, np.ndarray]
```

`feature_groups` returns the column indices of the access features and of the practice features.

**Returns.** A dictionary with the keys `"access"` and `"practice"` and integer arrays as values, for the fields `access_columns` and `practice_columns` of `ReachPracticeEncoder`.

#### `TapRegimeDGP.sample`

```python
def sample(self, n: int, rng: np.random.Generator, orders: bool = False)
```

`sample` draws `n` persons and removes the excluded share.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `n` | `int` | required | Number of persons drawn before the exclusion. |
| `rng` | `numpy.random.Generator` | required | Random generator of the draw. |
| `orders` | `bool` | `False` | `True` also returns the tapped orders. |

**Returns.** A tuple `(data, reach, practice)`: the `Design` of the analyzed persons and the reach regime and the practice regime of every analyzed person. With `orders=True` the tuple has a fourth element, a dictionary from the key of every task to a list over the persons of the tapped orders of the blocks, each order a list of card codes with the anchor; in a task whose anchor closes the block every order ends at the anchor.

**Statistical meaning.** The features of a sample equal the statistics which `TapTask.features` computes from the same tapped orders; the test suite checks the equality for open and for closed blocks.

### `IndexDGP`

```python
@dataclass
class IndexDGP:
    index_weights: np.ndarray  # (3, d)
    type_coef: np.ndarray  # (4, 3)
    type_base: np.ndarray  # (4,)
    choice_coef: np.ndarray  # (d,)
    confounding: float
    pi: np.ndarray
    kind: str = "graded"
    correlation: float = 0.3
```

`IndexDGP` is a population with continuous covariates and without latent regimes. The covariates are normal with an autoregressive correlation. The logits of the four response types are linear in three indices of the covariates, and the logit of choosing `x = 1` is linear in the covariates, raised by `confounding` for helped persons and lowered by `confounding` for hurt persons. With `kind = "graded"` the indices are linear combinations of all covariates, so the response-type probabilities change smoothly over the covariate space. With `kind = "interaction"` the first two indices are the signs of the products of two pairs of covariates and the third index is half of a fifth covariate, a dependence outside the reach of a model with main effects.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `index_weights` | array of shape `(3, d)` | required | Weights of the covariates in the three indices of the kind `"graded"`. |
| `type_coef` | array of shape `(4, 3)` | required | Coefficients of the three indices in the logits of the four response types. |
| `type_base` | array of shape `(4,)` | required | Base logits of never, helped, hurt, always. |
| `choice_coef` | array of shape `(d,)` | required | Coefficients of the covariates in the logit of choosing `x = 1`. |
| `confounding` | `float` | required | Shift of the choice logit, added for helped persons and subtracted for hurt persons. |
| `pi` | array of shape `(3,)` | required | Allocation probabilities of the design arms. |
| `kind` | `str` | `"graded"` | `"graded"` or `"interaction"`. |
| `correlation` | `float` | `0.3` | Correlation between neighboring covariates. |

#### `IndexDGP.d`

```python
@property
def d(self) -> int
```

`d` is the number of covariates.

#### `IndexDGP.features`

```python
def features(self, n: int, rng: np.random.Generator) -> np.ndarray
```

`features` draws the covariates of `n` persons: standard normal variables in which every covariate equals `correlation` times the preceding covariate plus independent noise, scaled to unit variance.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `n` | `int` | required | Number of persons. |
| `rng` | `numpy.random.Generator` | required | Random generator of the draw. |

**Returns.** An array of shape `(n, d)`.

#### `IndexDGP.indices`

```python
def indices(self, features: np.ndarray) -> np.ndarray
```

`indices` returns the three indices of the covariates which drive the response types: the linear combinations of `index_weights` for the kind `"graded"`; the sign of the product of covariates 0 and 1, the sign of the product of covariates 2 and 3, and half of covariate 4 for the kind `"interaction"`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `features` | array of shape `(rows, d)` | required | Covariates. |

**Returns.** An array of shape `(rows, 3)`.

**Raises.** `ValueError` for a `kind` other than `"graded"` and `"interaction"`.

#### `IndexDGP.type_probs`

```python
def type_probs(self, features: np.ndarray) -> np.ndarray
```

`type_probs` returns the probabilities of the response types given the covariates: the softmax of the base logits plus the indices times `type_coef`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `features` | array of shape `(rows, d)` | required | Covariates. |

**Returns.** An array of shape `(rows, 4)` with the columns never, helped, hurt, always.

#### `IndexDGP.choice_prob`

```python
def choice_prob(self, features: np.ndarray) -> np.ndarray
```

`choice_prob` returns the probability of choosing `x = 1` given the covariates and the response type.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `features` | array of shape `(rows, d)` | required | Covariates. |

**Returns.** An array of shape `(rows, 4)`, one column per response type.

#### `IndexDGP.exact_relevance`

```python
def exact_relevance(self, features: np.ndarray) -> np.ndarray
```

`exact_relevance` returns the exact distribution `q_c = P(V | features)` of the arm-augmented outcome for every row of covariates, assembled with the allocation probabilities `pi`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `features` | array of shape `(rows, d)` | required | Covariates. |

**Returns.** An array of shape `(rows, 8)`.

#### `IndexDGP.sample`

```python
def sample(self, n: int, rng: np.random.Generator)
```

`sample` draws `n` persons.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `n` | `int` | required | Number of persons. |
| `rng` | `numpy.random.Generator` | required | Random generator of the draw. |

**Returns.** A tuple `(data, types)`: a `Design` with continuous features, and the response type of every person as an integer array of shape `(n,)` with 0 for never, 1 for helped, 2 for hurt and 3 for always.

#### `IndexDGP.truth`

```python
def truth(self, n: int = 1_000_000, seed: int = 0) -> dict[str, float]
```

`truth` returns the population values of PNS, PN and PS for `x = 1`, `y = 1`, as means of the exact conditional probabilities over draws of the covariates.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `n` | `int` | `1_000_000` | Number of draws of the covariates, processed in blocks of 200,000. |
| `seed` | `int` | `0` | Seed of the draws. |

**Returns.** A dictionary with the keys `"PNS"`, `"PN"` and `"PS"`. The values carry the Monte Carlo error of `n` draws.

### `make_index_dgp`

```python
def make_index_dgp(kind: str = "graded", d: int = 10, strength: float = 1.2,
                   confounding: float = 1.0,
                   pi: tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3),
                   seed: int = 0) -> IndexDGP
```

`make_index_dgp` builds an `IndexDGP` with coefficients drawn from `seed`: type coefficients with the standard deviation `strength` on the three indices, around the base logits `(0.4, 0.3, -1.2, 0.3)` of never, helped, hurt and always; index weights of `d` covariates; and choice coefficients with the standard deviation 0.3.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `kind` | `str` | `"graded"` | `"graded"` or `"interaction"`. |
| `d` | `int` | `10` | Number of covariates; at least five for the kind `"interaction"`. |
| `strength` | `float` | `1.2` | Standard deviation of the type coefficients; a larger value gives response types which depend more strongly on the covariates. |
| `confounding` | `float` | `1.0` | Shift of the choice logit, added for helped persons and subtracted for hurt persons. |
| `pi` | tuple of three `float` | `(1 / 3, 1 / 3, 1 / 3)` | Allocation probabilities of the design arms. |
| `seed` | `int` | `0` | Seed of the coefficients. |

**Returns.** An `IndexDGP`.

**Raises.** `ValueError` for the kind `"interaction"` with fewer than five covariates.

### `rare_compositions`

```python
def rare_compositions(rng: np.random.Generator, k: int = 3, min_gain: float = 0.3,
                      concentration: Sequence[float] = (24.0, 2.0, 0.6, 2.0)
                      ) -> tuple[np.ndarray, np.ndarray]
```

`rare_compositions` draws response-type compositions and choice logits of `k` regimes with rare outcomes. The compositions are Dirichlet draws with most of the mass on never, and the choice logits are uniform on `[-1.5, 1.5]`. The function repeats the draw until the bounds stratified by the regimes are narrower than the bounds without covariates by at least the share `min_gain` of the width without covariates.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `rng` | `numpy.random.Generator` | required | Random generator of the draws. |
| `k` | `int` | `3` | Number of regimes. |
| `min_gain` | `float` | `0.3` | Smallest relative gain in width of the regimes against no covariates. |
| `concentration` | sequence of four `float` | `(24.0, 2.0, 0.6, 2.0)` | Dirichlet parameters of never, helped, hurt, always. |

**Returns.** A tuple `(type_probs, choice_base)`: an array of shape `(k, 4)` and an array of shape `(k,)`, the arguments `type_probs` and `choice_base` of `make_regime_dgp`.

### `CovariateArmDGP`

```python
@dataclass
class CovariateArmDGP(RegimeDGP):
    arm_coef: np.ndarray | None = None  # (3, number of features)
```

`CovariateArmDGP` is a regime population whose allocation probabilities depend on the covariates: `P(S = s | features)` is proportional to `pi_s exp(arm_coef[s] . (features - 1/2))`. Given the covariates the design arm stays independent of the choice and of the potential outcomes, so bounds within strata are valid with the persons weighted by the inverse of the probability of the design arm of the person, and can fail without weights. The class inherits the fields and the methods of `RegimeDGP`; `exact_relevance` keeps the assembly with the reference probabilities `pi`.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `arm_coef` | array of shape `(3, number of features)` or `None` | `None` | Coefficients of the features in the logits of the three design arms. `with_covariate_arms` sets the field. |

#### `CovariateArmDGP.arm_probabilities`

```python
def arm_probabilities(self, features: np.ndarray) -> np.ndarray
```

`arm_probabilities` returns the allocation probabilities `P(S = s | features)` of every row of features.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `features` | array of shape `(rows, number of features)` | required | Binary features, decoy features included. |

**Returns.** An array of shape `(rows, 3)`: the two forced arms in treatment order, then the free-choice arm. The weight of a person for the estimators of `ibstrata.selection` is one divided by the probability of the arm of the person.

#### `CovariateArmDGP.sample`

```python
def sample(self, n: int, rng: np.random.Generator)
```

`sample` draws `n` persons with the design arm drawn from `arm_probabilities` at the features of the person.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `n` | `int` | required | Number of persons. |
| `rng` | `numpy.random.Generator` | required | Random generator of the draw. |

**Returns.** A tuple `(data, regime)` as in `RegimeDGP.sample`. The `Design` carries the reference probabilities `pi`.

### `with_covariate_arms`

```python
def with_covariate_arms(dgp: RegimeDGP, columns: Sequence[int], strength: float = 1.0,
                        seed: int = 0) -> CovariateArmDGP
```

`with_covariate_arms` returns a copy of a regime population in which the allocation probabilities depend on some covariates.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `dgp` | `RegimeDGP` | required | Population to copy. |
| `columns` | sequence of `int` | required | Feature columns on which the allocation depends. |
| `strength` | `float` | `1.0` | Standard deviation of the coefficients of the listed columns. |
| `seed` | `int` | `0` | Seed of the coefficients. |

**Returns.** A `CovariateArmDGP` with the parameters of `dgp` and coefficients of zero outside `columns`.

## `ibstrata.io`

The module reads the data export of a Card Surveys survey in the format `cardsurveys-export-1`: a folder or a ZIP file with `description.json`, `survey.json` and one CSV file per table.

### `TABLES`

```python
TABLES = ("responses", "answers", "blocks", "pairs", "screens", "allocations")
```

`TABLES` is the tuple of the names of the tables of an export. The reader looks for the file `<name>.csv` of every table.

### `SurveyExport`

```python
@dataclass
class SurveyExport:
    description: dict
    survey: dict
    responses: pd.DataFrame
    answers: pd.DataFrame
    blocks: pd.DataFrame
    pairs: pd.DataFrame
    screens: pd.DataFrame
    allocations: pd.DataFrame
    extra: dict = field(default_factory=dict)
```

`SurveyExport` holds the tables and the description of one survey export. The reader keeps every value of a table as a string.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `description` | `dict` | required | Content of `description.json`: the format, the software with the version, the time of the export, the survey and the description of the files. |
| `survey` | `dict` | required | Content of `survey.json`, the bundle of the survey with the list `"modules"`; an empty dictionary for an export without the file. |
| `responses` | `pandas.DataFrame` | required | One row per response, with `response_uuid` and `status`. |
| `answers` | `pandas.DataFrame` | required | Every stored answer in long form. |
| `blocks` | `pandas.DataFrame` | required | One row per block screen, with the columns `response_uuid`, `module_key`, `position`, `attention`, `cards`, `result` and `gate_value` read by `tap_task`. |
| `pairs` | `pandas.DataFrame` | required | Pair observations of block screens. |
| `screens` | `pandas.DataFrame` | required | Paradata per screen. |
| `allocations` | `pandas.DataFrame` | required | Allocations of the randomizers. |
| `extra` | `dict` | empty dictionary | Every other file of the export, from the path of the file to the content as bytes. |

#### `SurveyExport.submitted`

```python
def submitted(self) -> SurveyExport
```

`submitted` returns the export restricted to submitted responses: the responses with the status `"submitted"`, and the rows of the other tables with the identifier of a submitted response.

**Returns.** A new `SurveyExport`. Every table with a column `response_uuid` is a filtered copy; a table without the column is kept as given.

#### `SurveyExport.module`

```python
def module(self, key: str) -> dict
```

`module` returns the bundle definition of one module of the survey.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `key` | `str` | required | Key of the module. |

**Returns.** The dictionary of the module from the list `"modules"` of `survey`.

**Raises.** `KeyError` when the survey holds no module with the key.

### `read_cardsurveys`

```python
def read_cardsurveys(path: str | Path) -> SurveyExport
```

`read_cardsurveys` reads an export folder or a ZIP file. A folder is read with all files under the folder. A ZIP file with one root folder and no file at the top level is read from inside the root folder. Every table is read with all columns as strings and with empty cells as empty strings; a missing table gives an empty data frame.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `path` | `str` or `pathlib.Path` | required | Folder of the export, or path of the ZIP file. |

**Returns.** A `SurveyExport`.

**Raises.** `KeyError` when the export holds no `description.json`; `ValueError` when the format named in `description.json` differs from `cardsurveys-export-1`.

## `ibstrata.orders`

The module computes person-level statistics of anchored tap-order block tasks. In a tap-order block the respondent taps the cards from first to last, and an anchor card in every block marks a threshold. When the anchor closes the block, the cards left untapped lie under the anchor and are tied with one another. For one respondent and one task:

- the anchor share of an item is the share of the blocks of the item in which the item was tapped before the anchor; with an odd number of anchor comparisons the majority never ties;
- the precedence share of an ordered pair `(a, b)` is the share of the blocks holding both items in which `a` was tapped before `b`, with a block in which both lie untapped under the anchor counted as one half;
- the Copeland score of an item is the number of other items the item precedes by majority minus the number of items preceding the item by majority; the order of the person is the order of the scores;
- consistency is the share of pair observations in agreement with the majority of the pair;
- cyclic triads count the intransitive triples of the majority tournament.

Attention blocks stay outside every statistic.

### `TapTask`

```python
@dataclass
class TapTask:
    key: str
    items: list[str]
    anchor: str | None
    rows: pd.DataFrame  # response_uuid, position, cards, order (list), gate, attention
```

`TapTask` holds the block responses of one tap-order task. `tap_task` builds the object from an export; a caller can also build the object from a data frame of block responses.

| Field | Type | Meaning |
|---|---|---|
| `key` | `str` | Key of the task, the prefix of the names of features and series. |
| `items` | list of `str` | Codes of the items of the task. |
| `anchor` | `str` or `None` | Code of the anchor card; `None` for a task without an anchor. |
| `rows` | `pandas.DataFrame` | One row per block response with the columns `response_uuid`, `position` (place of the block in the task), `cards` (the cards of the block as a list, a JSON list or a string of codes separated by vertical bars), `order` (the list of the tapped cards in tapped order), `gate` (answer of the gate question of the block) and `attention` (`True` for an attention block). |

#### `TapTask.respondents`

```python
@property
def respondents(self) -> list[str]
```

`respondents` is the sorted list of the identifiers of the respondents with a row in `rows`.

#### `TapTask.anchor_share`

```python
def anchor_share(self) -> pd.DataFrame
```

`anchor_share` returns the share of the blocks of an item in which the item precedes the anchor. An untapped item of a block closed by the anchor counts as following the anchor.

**Returns.** A data frame with one row per respondent and one column per item, in the order of `items`; `nan` for an item the respondent never saw.

**Raises.** `ValueError` for a task without an anchor card.

#### `TapTask.anchor_majority`

```python
def anchor_majority(self) -> pd.DataFrame
```

`anchor_majority` returns the sign of the anchor share against one half: `+1` when an item precedes the anchor in most blocks of the item, `-1` when the item follows the anchor in most blocks, `0` on a tie.

**Returns.** A data frame of the shape of `anchor_share` with floating-point values.

**Raises.** `ValueError` for a task without an anchor card.

#### `TapTask.precedence`

```python
def precedence(self) -> pd.DataFrame
```

`precedence` returns the share of joint blocks in which the first item of each pair precedes the second item. A block in which both items lie untapped under the anchor counts as one half.

**Returns.** A data frame with one row per respondent and one column `"a>b"` per pair of items, in the order of `itertools.combinations(items, 2)`; `nan` for a pair without a joint block.

#### `TapTask.copeland`

```python
def copeland(self) -> pd.DataFrame
```

`copeland` returns the Copeland scores from the pairwise majorities: for every pair, the item preceding in more than half of the joint blocks gains one point and the other item loses one point; a tie and a pair without a joint block give zero.

**Returns.** A data frame with one row per respondent and one column per item. A larger score places an item earlier in the order of the respondent.

#### `TapTask.consistency`

```python
def consistency(self) -> pd.Series
```

`consistency` returns the share of pair observations in agreement with the pair majority of the respondent. Pairs with two or more joint blocks enter. An observation equal to the majority counts one, a tied observation one half; the observations of a pair without a majority count one half each.

**Returns.** A series named `"<key>_consistency"` with one value per respondent; `nan` for a respondent without a repeated pair.

#### `TapTask.cyclic_triads`

```python
def cyclic_triads(self) -> pd.Series
```

`cyclic_triads` returns the number of intransitive triples in the majority tournament of the respondent: triples of items `x`, `y`, `z` in which `x` beats `y`, `y` beats `z` and `z` beats `x` by majority, in either direction of the cycle.

**Returns.** A series named `"<key>_cyclic_triads"` with one count per respondent. A transitive respondent has the count zero.

#### `TapTask.tau_b`

```python
def tau_b(self, reference: list[list[str]]) -> pd.Series
```

`tau_b` returns Kendall's tau-b between the Copeland order of each respondent and a reference order.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `reference` | list of lists of `str` | required | Reference order as tiers of item codes, the first tier the best. Items of one tier are tied. Every item of the task belongs to a tier. |

**Returns.** A series named `"<key>_tau_b"` with one value per respondent, between -1 and 1.

**Raises.** `KeyError` for an item of the task outside the reference.

#### `TapTask.gate_calibration`

```python
def gate_calibration(self, reference: list[list[str]], sure: str = "yes") -> pd.DataFrame
```

`gate_calibration` compares the accuracy of the blocks a respondent marked sure with the accuracy of the other blocks. The accuracy of a block is the share of the pairs of tapped cards from different tiers of the reference which the respondent tapped in the order of the reference.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `reference` | list of lists of `str` | required | Reference order as tiers of card codes, the first tier the best. Cards outside the reference are left out. |
| `sure` | `str` | `"yes"` | Gate answer marking a block as sure. |

**Returns.** A data frame with one row per respondent and the columns `accuracy_sure` (mean accuracy of the blocks marked sure), `accuracy_unsure` (mean accuracy of the other blocks), `calibration` (the difference of the two) and `share_sure` (share of the scored blocks marked sure).

#### `TapTask.features`

```python
def features(self) -> pd.DataFrame
```

`features` returns the features of the respondents for a stratifier: the anchor shares (for a task with an anchor), with the column prefix `"<key>:anchor:"`, followed by the precedence shares, with the column prefix `"<key>:prec:"`.

**Returns.** A data frame with one row per respondent. The columns match the features of `TapRegimeDGP` in `ibstrata.simulate`.

### `block_cards`

```python
def block_cards(value) -> list[str]
```

`block_cards` returns the cards of a block as a list.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `value` | list, tuple, `str`, `None` or `nan` | required | The cards as a list or tuple, as the text of a JSON list, or as a string of codes separated by vertical bars. |

**Returns.** A list of `str`; an empty list for `None`, `nan` and an empty string.

### `block_positions`

```python
def block_positions(order, cards=None) -> dict[str, int]
```

`block_positions` returns the position of every card of a block: a tapped card at the place of the tap, counted from zero, and every card of the block left untapped (under an anchor which closed the block) at the position after the last tap, tied with the other untapped cards.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `order` | list of `str` | required | The tapped cards in tapped order. |
| `cards` | value accepted by `block_cards` | `None` | All cards of the block. `None` gives the positions of the tapped cards alone. |

**Returns.** A dictionary from the code of a card to the position.

### `kendall_tau_b`

```python
def kendall_tau_b(x: np.ndarray, y: np.ndarray) -> float
```

`kendall_tau_b` returns Kendall's tau-b of two score vectors with ties: the number of concordant pairs minus the number of discordant pairs, divided by the square root of the product of the numbers of pairs untied in `x` and untied in `y`.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `x` | array of shape `(n,)` | required | Scores of the first order; a higher score is better. |
| `y` | array of shape `(n,)` | required | Scores of the second order; a higher score is better. |

**Returns.** The coefficient as a `float` between -1 and 1; `0.0` when one of the vectors is constant.

### `tap_task`

```python
def tap_task(export: SurveyExport, key: str) -> TapTask
```

`tap_task` builds the tap-order task of an export from the table `blocks` and the bundle of the module: the items and the anchor come from the module definition, the tapped order of every block from the column `result` (a JSON list), and the gate answer from the column `gate_value`. The rows are sorted by respondent and position.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `export` | `SurveyExport` | required | Export of the survey, for example `read_cardsurveys(path).submitted()`. |
| `key` | `str` | required | Key of the tap-order module. |

**Returns.** A `TapTask`.

**Raises.** `KeyError` when the survey holds no module with the key.

## Internal helpers used across modules

The functions of the section carry a leading underscore and stand outside the public interface. Other modules of the package and simulation scripts import the functions, so the section records the behavior in version 0.6.0.

### `_fold_labels`

```python
def _fold_labels(data: Design, folds: int, rng: np.random.Generator) -> np.ndarray
```

`_fold_labels` in `ibstrata.stratify` returns the fold of every person of `data`: within every design arm the persons are shuffled with `rng` and dealt to the folds `0, ..., folds - 1` in turn. `fold_labels`, `crossfit`, `crossfit_fitted`, `inner_split` and `strata_gains` call the function with `numpy.random.default_rng(seed)`, the reason for equal folds under equal seeds.

### `_arm_proportions`

```python
def _arm_proportions(g: np.ndarray, onehot: np.ndarray, arm_of_cell: np.ndarray,
                     alpha: float = 0.0, fallback: np.ndarray | None = None) -> np.ndarray
```

`_arm_proportions` in `ibstrata.stratify` returns the cell proportions within every design arm for every stratum, an array of shape `(strata, cells)`. `g` holds the memberships of the persons (persons by strata), `onehot` the observed cells of the persons as rows with a one, or with the weight of the person, in the observed cell, and `arm_of_cell` the design arm of every cell (`arm_index`). `alpha` adds a pseudo-count per cell. A stratum without weight in an arm takes the row of `fallback` for the cells of the arm; without `fallback` the cells stay zero.

### `_shrunk_proportions`

```python
def _shrunk_proportions(g: np.ndarray, onehot: np.ndarray, arm_of_cell: np.ndarray,
                        weight: float) -> np.ndarray
```

`_shrunk_proportions` in `ibstrata.stratify` returns the cell proportions within every design arm for every stratum, shrunk toward the pooled proportions of all persons passed: `(counts + weight * pooled) / (total + weight)` within every arm, the weight of `weight` persons per arm. The arguments `g`, `onehot` and `arm_of_cell` are the arguments of `_arm_proportions`. The selection of the terms in `selected_term_bounds`, `selected_stratum_bounds`, `stratum_scores`, `fold_scores` and `map_bounds` reads the shrunk proportions, with the argument `shrink` as `weight`.

### `_lloyd`

```python
def _lloyd(x: np.ndarray, k: int, starts: int, rng: np.random.Generator) -> np.ndarray
```

`_lloyd` in `ibstrata.stratify` returns the centers, an array of shape `(k, columns)`, of the best of `starts` runs of Lloyd's algorithm on the rows of `x`. Every run starts from `k` rows drawn at random with `rng` and iterates at most 100 times; the run with the smallest within-cluster sum of squares wins. `KMeansEncoder`, `FittedKMeansEncoder` and the k-means rules of `DistributionEncoder` call the function.

### `_nearest`

```python
def _nearest(x: np.ndarray, centers: np.ndarray) -> np.ndarray
```

`_nearest` in `ibstrata.stratify` returns one-hot memberships of shape `(rows, k)`: every row of `x` belongs to the row of `centers` at the smallest squared Euclidean distance.

### `_unit_weights`

```python
def _unit_weights(data: Design, weights: np.ndarray | None) -> np.ndarray
```

`_unit_weights` in `ibstrata.selection` returns the weights of the persons of `data` scaled to mean one within every design arm, an array of shape `(n,)`; `None` gives the weight one for every person. Every function of `ibstrata.selection`, `ibstrata.strata` and `ibstrata.choice` with an argument `weights` scales the weights with the function.

### `_arm_mean`

```python
def _arm_mean(data: Design, score: np.ndarray, w: np.ndarray, rows: np.ndarray | None = None,
              fit: np.ndarray | None = None) -> tuple[float, np.ndarray]
```

`_arm_mean` in `ibstrata.selection` takes the persons of `data`, the scores `score` and the person weights `w` from `_unit_weights`, and returns the sum over the design arms of the weighted mean score among `rows` (all persons for `None`) and the influence of every person on the sum, an array of shape `(n,)` with zeros outside `rows`. The square root of the sum of the squared influences, divided by the number of rows, is the standard error of the sum. With `fit` (persons by arms) the sum is adjusted: the mean over all rows of the fitted means summed over the arms, plus the arm means of the residuals of the scores from the fitted mean of the arm of the person. The adjusted sum has the same expectation for every `fit` fixed without the rows, because the design arm is independent of the covariates. The function raises `ValueError` when a design arm holds fewer than two persons among the rows.

### `_observed_probability`

```python
def _observed_probability(margins: Margins, event: Event) -> float
```

`_observed_probability` in `ibstrata.bounds.lp` returns the probability, under the observational table of `margins`, of the observed part of an event: `P(x, y)`, `P(x)`, `P(y)` or one, according to the fields `x` and `y` of the event. Conditions on potential outcomes are left out. `lp_bounds` and `stratified_lp` use the value as the denominator of a conditional probability.
