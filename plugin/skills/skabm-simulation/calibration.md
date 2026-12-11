# The user's facts and targets: skabm.datasets and skabm.calibration

Two problems, each its module:

- **Population** (`skabm.datasets`): the agent rows, drawn from facts about them ("mean income is 3.2 for men
  and 2.8 for women, 60% of women work in care"). The facts go in a Turtle file (the
  **skabm-facts** skill), `make_graph` draws the world from it.
- **Parameters** (`skabm.calibration`): the free behavioural parameters, fitted to aggregates the model should
  reach. `simulator_model` adapts the simulator, black-it searches.

The population is drawn once, frozen, and mapped by the `world()` every parameter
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

Each fact gets a source: the user's document, or a published figure you search for (INSEE,
Eurostat, the paper's tables) and show them before using. A fact or target the user cannot
source is labelled theirs in the app, not the paper's.

## Populations

Write the agreed facts as the app's `facts.ttl` with the **skabm-facts** skill: one node
per figure, a collection per table, its source and how it was read.

```python
from pathlib import Path

from skabm.datasets import make_graph

facts = Path("facts.ttl").read_text()
world = make_graph(facts, {"Firm": 120, "Household": 2_000})  # from the facts alone, links as edges
world.validate(shape_graph="urn:shapes").results()  # the facts it misses, and what it has (None: it meets all)
```

- **Generating** (`make_graph`): no code but the call. Each column takes the values its
  facts name, or its declared range, and in each group the distribution of most entropy
  that meets its facts: a mean gives a geometric shape, a mean of logs a power law. A link
  column (`employer`) names agents of a class drawn before it (`fact:Link`, in proportion
  to their `fact:weight`). A value, a range or a link missing from the file is a fact to
  add, not code to write, and so is a field the class's template requires (a constant is a
  share of 1). Accounting on the drawn agents (output from capacity, deposits by profit
  share) needs the frames first: `generate` returns one per class, `report(agents,
  read_facts(facts))` sets each fact against them, and after a few polars lines
  `world.map(TEMPLATES[klass], frame)` maps each (`skabm.template`).
- **Repairing** a population the user already has (`skabm.shacl_repair`): map it, read
  `facts.ttl` into the world and `SHAPES` into `urn:shapes`, then
  `apply(world, repair(world, "urn:shapes"))` makes the fewest moves of values between
  agents. A column keeps its values, only who holds them changes, so its overall mean is
  fixed and group targets must average to it (Σ n_g t_g = N · mean). Shift the targets
  only when the user wants relative gaps, and say so.
- **What moves** is the column a fact measures; the columns its conditions read stay.
  Columns are drawn in order, so "band by city" then "owner by band" is one call; two
  columns conditioned on each other raise `CycleError`: restate one fact.
- **Facts that disagree** cannot all hold: the facts file keeps the direct measure and
  leaves the proxy out (skabm-facts). Repairing or generating from facts that still
  disagree leaves the gap on a few of them: validate and tell the user which.
- **Only means and shares** are facts: a correlation, a variance or a Gini cannot be
  imposed, so say so when the user states one.
- A column that is a function of another (a wage by sector) is a share of 1 per group.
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
