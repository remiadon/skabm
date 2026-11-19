# Calibration: the user's facts and targets, in skabm.calibration

Two problems share the word (`skabm/calibration/README.md`):

- **Population**: the agent rows, fitted to facts the user states about them ("mean income
  is 3.2 for men and 2.8 for women, 60% of women work in care"). `make_dataset` draws the
  rows, `GeneticConstraintCalibration` reconciles them.
- **Parameters**: the free behavioural parameters, fitted to aggregates the model should
  reach. `simulator_model` adapts the simulator, black-it searches.

The population is fitted once, frozen, and mapped by the `world()` every parameter
candidate runs on. Do it in that order.

## Ask first

The user knows the facts, rarely their exact form. Before any code, write each fact back
as a formula over named columns and get a yes:

- **Conditioning**: "60% of women in care" is P(care | F) = 0.6 or P(F | care) = 0.6.
- **Statistic and unit**: mean or median, per person or per household, monthly or yearly,
  which currency and year, from which source.
- **Margins**: the share of each group (women, each sector), and the population size.
- **Targets**: for each aggregate, its polars expression over one tick's frame, its value
  or series, and whether it is a level to reach after a burn-in or a path to follow.
- **Scale**: a population smaller than the real one carries rates, shares and means per
  agent; a total (GDP in euros, the number unemployed) does not, so restate it per agent.
- **Free parameters**: the required ones the paper does not publish (compiling raises a
  `KeyError` naming each) and any the user doubts, each with bounds. Every other value
  stays the cited one. Each free parameter needs a target that moves it.

A fact or target the user cannot source is labelled theirs in the app, not the paper's.

## Populations

Sort each fact by the columns it touches:

| Fact | Goes in | Example |
|---|---|---|
| one column: a share, a distribution | a sampler | `"sex": weighted_enum(sex, [0.5, 0.5], seed=1)` |
| a category given a category | a conditional sampler | `"sector": pl.when(pl.col("sex") == "F").then(weighted_enum(sector, [0.6, 0.15, 0.25], seed=2)).otherwise(weighted_enum(sector, [0.1, 0.5, 0.4], seed=3))` |
| a number by group | a constraint | `(pl.col("income").mean().over("sex"), pl.col("sex").replace_strict({"F": 2.8, "M": 3.2}, return_dtype=pl.Float64))` |
| a number with a number | a constraint | `(pl.corr("age", "income"), 0.3)` |

```python
import polars as pl
import polars_random as pr

from skabm.calibration import GeneticConstraintCalibration, energy, make_dataset, weighted_enum

raw = make_dataset(samplers, n_agents=2_000, seed=0)
cal = GeneticConstraintCalibration(constraints=constraints, n_generations=600, seed=0).fit(raw)
people = pl.DataFrame(cal.samplers_).with_row_index("id")  # the fitted rows themselves
```

- **Enum, Categorical and Boolean columns are anchors**: the calibrators never move them.
  A fact between two categories is therefore a conditional sampler, never a constraint.
- **Every other column is permuted on its own.** A column that is a function of another
  (a wage by sector, a coefficient by industry) is attached after the fit, never handed to
  the calibrator, which would shuffle it away from its key.
- **Permutation keeps each column's multiset, so its mean is fixed.** Group targets must
  average to it: Σ n_g t_g = N · mean. At 50/50 with 2.8 and 3.2, the income sampler's
  mean is 3.0. Set the sampler from the targets; shift the targets instead (as chapter 0
  of `notebooks/poledna.ipynb` does) only when the user wants relative gaps, and say so.
- **Seed every `pr.*` draw and `weighted_enum`**: the only way `make_dataset` reproduces.
- **Check the fit.** The GA prints a warning above zero energy, which is usual for
  continuous targets: raise `n_generations`, then report `cal.best_energy_` and a table
  of each stated fact against the fitted rows in the app.
- `cal.transform(rows)` resamples free columns within anchor groups for a population of
  another size, without keeping the multisets.
- Ids become IRIs: `pl.format("person_{}", "id")` before `world.map(template.<class>, ...)`.

## Parameters

```python
import numpy as np
from black_it.calibrator import Calibrator
from black_it.loss_functions.minkowski import MinkowskiLoss
from black_it.samplers.best_batch import BestBatchSampler
from black_it.samplers.halton import HaltonSampler
from black_it.samplers.random_forest import RandomForestSampler

from skabm.calibration import noise_floor, simulator_model

FREE = ("name_a", "name_b")
TARGETS = np.array([0.05, 2_500.0])  # the user's, with their sources
BURN = 10

model = simulator_model(world, free=FREE, summarise=summarise, params=PARAMS, rules=RULES)


def observed(theta, N, seed):  # each aggregate over its target, after the burn-in
    return model(theta, N + BURN, seed)[BURN:] / TARGETS


cal = Calibrator(
    samplers=[HaltonSampler(batch_size=8), RandomForestSampler(batch_size=8), BestBatchSampler(batch_size=8)],
    real_data=np.ones((20, len(TARGETS))),
    model=observed,
    parameters_bounds=[lower, upper],
    parameters_precision=[0.01] * len(FREE),
    ensemble_size=4,
    loss_function=MinkowskiLoss(),
    random_state=0,
)
best, losses = cal.calibrate(n_batches=6)
```

- `pip install "skabm[model-calibration]"` brings black-it (Python < 3.13).
- `summarise(state)` returns one float per target from one tick's frame, in polars.
- **Levels to reach**: each aggregate over its target, so every target weighs the same,
  against a series of ones with `MinkowskiLoss`. `MethodOfMomentsLoss` returns NaN on a
  constant series.
- **A path to follow**: `real_data` is the series in model units, with
  `MethodOfMomentsLoss(standardise_moments=True)`; log-difference a trending level, asking
  for `N + 1` ticks and dropping one (chapter 4 of `notebooks/poledna.ipynb`).
- **Identify before searching.** Set each free parameter alone to a clearly different
  value and see which aggregates move. One that moves none cannot be fitted from these
  targets: tell the user, and ask for another target or a value. Then compare
  `noise_floor` at a central θ and a wrong one; if the ranges overlap, raise
  `ensemble_size` until they separate.
- Identify on a small population, then spend simulations on the full one; `stop=` ends a
  diverging candidate early.
- `simulator_model` wraps `RDFSimulator`. On the JAX engine, write `observed(theta, N,
  seed)` around `dsl.jax_tick`, which takes the parameters by name; black-it only sees
  the `(N, D)` array.
- **Report** the best θ, its loss next to the noise floor, and each target against the
  aggregate at the best θ. The app runs with those values, labelled as fitted to the
  user's targets.
