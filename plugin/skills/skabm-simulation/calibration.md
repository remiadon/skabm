# The user's facts and targets: skabm.datasets and calibration in JAX

Two problems, each its module:

- **Population** (`skabm.datasets`): the agent rows, drawn from facts about them ("mean income is 3.2 for men
  and 2.8 for women, 60% of women work in care"). The facts go in a Turtle file (the
  **skabm-facts** skill), `make_graph` draws the world from it.
- **Parameters** (JAX): the free behavioural parameters, fitted to aggregates the model should
  reach. `dsl.jax_tick` steps the rules, `jax.jacfwd` gives the gradient, optax takes the steps.

The population is drawn once, frozen, and mapped by the `world()` every parameter
candidate runs on. Do it in that order.

## Ask first

The user knows the facts, rarely their exact form. Before any code, write each fact back
as a formula over named columns and get a yes:

- **Conditioning**: "60% of women in care" is P(care | F) = 0.6 or P(F | care) = 0.6.
- **Statistic and unit**: mean or median, per person or per household, monthly or yearly,
  which currency and year, from which source.
- **Margins**: the share of each group (women, each sector), and the population size.
- **Targets**: for each aggregate, its `jnp` expression over one tick's state, its value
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
import jax
import jax.numpy as jnp
import optax
from flax.training.early_stopping import EarlyStopping

from skabm.behaviour import defaults
from skabm.dsl import arrays, jax_tick

jax.config.update("jax_enable_x64", True)

FREE = ("name_a", "name_b")
LOW, HIGH = jnp.array([0.1, 0.5]), jnp.array([0.9, 2.0])  # the user's bounds
TARGETS = jnp.array([0.05, 2_500.0])  # the user's, with their sources
BURN, N = 10, 20
tick, STATE = jax_tick(RULES), arrays(FRAMES, RULES)  # the frames the world was mapped from
BASE = {**defaults(), **PARAMS}


def aggregates(state):  # one jnp expression per target
    return jnp.stack([jnp.mean(state["Household"]["employed"]), jnp.sum(state["Firm"]["output"])])


def observed(theta, key):  # each aggregate over its target, after the burn-in
    params = {**BASE, **dict(zip(FREE, theta))}

    def step(state, key):
        state = tick(state, params, key)
        return state, aggregates(state)

    return jax.lax.scan(step, STATE, jax.random.split(key, BURN + N))[1][BURN:] / TARGETS


KEYS = jax.random.split(jax.random.key(0), 4)  # the same draws for every candidate
loss = lambda theta: jnp.mean((jax.vmap(observed, (None, 0))(theta, KEYS) - 1) ** 2)
value_and_grad = jax.jit(lambda theta: (loss(theta), jax.jacfwd(loss)(theta)))

theta = (LOW + HIGH) / 2
adam, stop = optax.adam(0.02), EarlyStopping(min_delta=1e-8, patience=25)
state = adam.init(theta)
for _ in range(500):
    value, grad = value_and_grad(theta)
    steps, state = adam.update(grad, state)
    theta = jnp.clip(optax.apply_updates(theta, steps), LOW, HIGH)
    stop = stop.update(float(value))
    if stop.should_stop:
        break
```

- JAX, optax and flax come with the dev group. The rules must compile: `total_by`,
  `running_sum`, `pick`, `sum_where` and scatters over many-valued links have no JAX form
  yet, and `jax_tick` names the one it refuses. Such a model has no fitting path: tell the
  user, and ask for the values instead.
- A rule that reads a learned expectation needs its learners,
  `[sac(*s) for s in sorted(consumed(RULES))]` (`skabm.behaviour.learning`), run once on
  the opening state and after every tick; opening rules run once before (chapter 4 of
  `notebooks/poledna.ipynb`).
- **Levels to reach**: each aggregate over its target, so every target weighs the same,
  against ones, as above. **A path to follow**: the method of moments over the series in
  model units, the mean and spread relative to the data's, autocorrelations as they are;
  log-difference a trending level (chapter 4 of `notebooks/poledna.ipynb`).
- **Gradients** in forward mode, `jax.jacfwd`: few parameters, many agents. `jax.grad`
  gives the same, the direction for many parameters (a network's weights).
- **Identify before searching.** Rows that each set one free parameter to a clearly
  different value, stacked into one params dict and run with one `jax.vmap` on one key: an
  aggregate that moves in no row cannot fit that parameter, so tell the user and ask for
  another target or a value. Start the search from several points at once; fits that end
  on a line identify one combination of the parameters, so report the line, not a point.
- **Noise**: on common keys a loss gap between two candidates is theirs, not the draws'.
  Check that the best θ stays best on two other sets of `KEYS`.
- Identify on a small population, then spend the compute on the full one.
- **Report** the best θ, its loss, and each target against the aggregate at the best θ.
  The app runs with those values, labelled as fitted to the user's targets.
