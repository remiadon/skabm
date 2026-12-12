"""
RDFSimulator: advance a fastrdf knowledge-graph ABM, one step of its rules per tick.

``fit`` takes one argument, the world: a fastrdf ``Model``, simulated as given and
advanced in place.  How the agents got into it — ``skabm.template`` and
``Model.map``, a deserialized file, another system — is not the simulator's business.

    world = Model()
    world.map(template.firm, firms)
    RDFSimulator(rules, params=params, n_periods=12).fit(world)

The world is the opening state, starting values included: what happens before the first
step is data (``household.ownership``), or rules run once on the world before it is
given (``behaviour.opening(world, household.opening_balance)``).

``fit_iter`` yields every agent's state after each tick, one frame with ``t`` and
``class`` columns: a run is ``pl.concat(sim.fit_iter(world))``, and a macro quantity is
polars over it, written by whoever knows what to look for.  ``model_`` is current
at each yield.

**Agents act, the rest is derived.**  A rule over an agent class (``template.KIND``)
is an upsert, run in the rules' order: the paper's event sequence.  A derivation
(``dsl.derived``: over a feature or a derived class, drawing and remembering nothing) is
a CONSTRUCT inserted into fastrdf's transient graph, which is dropped and derived again
from the agents' state after their rules, each tick and before the first, inputs first
(``_in_order``): queries see it, ``write`` leaves it out.  The nodes of a keyed class the
rules name (``template.KEY``: an option per commuter and mode) are minted first, with the
same names each time, so what an agent holds of them (a route taken, a base period) holds.
``derive`` does it on demand, after editing the world by hand.

A rule naming an ``ex:sig__<agg>__<Class>__<predicate>`` signal reads a learned
expectation of that aggregate.  The simulator builds one ``learner`` rule per signal
(``behaviour.learning.sac`` by default) and runs it after every tick, so the forecast is
state on the signal's node, re-estimated from running sums rather than from a stored
series.

**Two models.**  ``model_`` is the world, agents plus the signal nodes their expectations
live on; ``meta_`` is behaviour provenance, so a ``?s ?p ?o`` over the world is not
cluttered with it.

Rules written as ``skabm.dsl`` dicts also compile to JAX (``dsl.jax_tick``), where the
SPARQL run is the reference the differentiable one is checked against.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterator, Sequence
from graphlib import TopologicalSorter

import polars as pl
import sympy as sp
from fastrdf import TRANSIENT_GRAPH, Model
from sklearn.base import BaseEstimator

from skabm.behaviour import citations, defaults
from skabm.behaviour.learning import consumed, sac
from skabm.dsl import construct, derived, reads, sparql, writes
from skabm.sparql import _PREFIXES, DEF_NS, EX_NS
from skabm.template import KEY, KIND, SCHEMA, mint


def rule_name(rule, index: int) -> str:
    """A rule's module-level name in ``skabm.behaviour``, or its slot."""
    return citations().get(id(rule), (f"rule_{index}", ""))[0]


def _inject_metadata(model: Model, rules: Sequence) -> None:
    """Each rule as an ``ex:Behaviour`` of the class it updates, with its module's
    source."""
    links, sources = [], []
    for i, rule in enumerate(rules):
        klass = str(sp.sympify(next(iter(rule)))).split(".")[0]
        iri = EX_NS + rule_name(rule, i)
        links += [
            (EX_NS + klass, EX_NS + "behaviour", iri),
            (iri, _RDF_TYPE, _BEHAVIOUR),
        ]
        source = citations().get(id(rule), ("", ""))[1]
        if source:
            sources.append((iri, "http://purl.org/dc/terms/source", source))
    columns = ["subject", "predicate", "object"]
    if links:
        model.map_triples(pl.DataFrame(links, schema=columns, orient="row"))
    if sources:  # plain strings: literals
        model.map_triples(pl.DataFrame(sources, schema=columns, orient="row"))


_RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
_BEHAVIOUR = EX_NS + "Behaviour"


def _extract(model: Model) -> pl.DataFrame:
    """Every agent's class and every field, one row per agent, null where it has none:
    one UNION branch per class, then grouped by agent, since a many-valued link (a
    cell's neighbours) repeats the agent once per value.  That link is the list of
    them; every other field is its one value."""
    fields: dict = {}
    pairs = model.query("SELECT DISTINCT ?c ?p WHERE { ?a a ?c ; ?p ?o }")
    for c, p in pairs.iter_rows():
        c, p = c.strip("<>"), p.strip("<>")
        if c.startswith(EX_NS) and p.startswith(DEF_NS):
            fields.setdefault(c[len(EX_NS) :], set()).add(p[len(DEF_NS) :])
    columns = sorted(set().union(*fields.values()))
    branches = "\n  UNION ".join(
        f'{{ ?agent a ex:{klass} BIND("{klass}" AS ?class) '
        + " ".join(f"OPTIONAL {{ ?agent def:{p} ?{p} }}" for p in sorted(ps))
        + " }"
        for klass, ps in sorted(fields.items())
    )
    rows = model.query(
        f"{_PREFIXES}SELECT ?agent ?class {' '.join('?' + c for c in columns)}\n"
        f"WHERE {{\n  {branches}\n}}"
    )
    grouped = rows.group_by("agent", maintain_order=True).agg(
        pl.exclude("agent").drop_nulls().unique(maintain_order=True)
    )
    many = [c for c in grouped.columns[1:] if (grouped[c].list.len() > 1).any()]
    return grouped.with_columns(pl.exclude("agent", *many).list.first())


def _in_order(rules: Sequence) -> list:
    """Derivations, each after those whose fields it reads: one pass then sees every
    input.  ponytail: each a CONSTRUCT inserted once, not ``Model.infer``: fastrdf 0.34's
    fixpoint orders rules by predicate, not class, so it fires a sum before the rules it
    reads have run, and a route's time (``def:time``) again on its own output, read as its
    links' (float noise then makes two values).  One ``infer`` once it stratifies by class."""
    made: dict = {}  # a field several rules write (a car's path, a bus's) needs them all
    for i, rule in enumerate(rules):
        for field in writes(rule):
            made.setdefault(field, set()).add(i)
    needs = {
        i: set().union(*(made.get(f, set()) for f in reads(rule))) - {i}
        for i, rule in enumerate(rules)
    }
    return [rules[i] for i in TopologicalSorter(needs).static_order()]


def _minted(rules: Sequence) -> list[str]:
    """The mints of the keyed classes *rules* name and of those they are keyed by, each
    after the classes it is keyed by."""
    by = {
        k: {str(SCHEMA[k][f][0]) for f, v in key.items() if v is None} & set(KEY)
        for k, key in KEY.items()
    }
    named = {klass for rule in rules for klass, _ in reads(rule) | writes(rule)}
    need, todo = set(), [k for k in named if k in KEY]
    while todo:  # a route needs its options
        need.add(k := todo.pop())
        todo += by[k] - need
    return [mint(k) for k in TopologicalSorter(by).static_order() if k in need]


def _rules(learned) -> tuple:
    """A learner may return one rule or several."""
    return (learned,) if isinstance(learned, dict) else tuple(learned)


class RDFSimulator(BaseEstimator):
    """Advance a fastrdf knowledge-graph ABM with SPARQL update rules.

    Parameters
    ----------
    rules : Sequence[dict]
        Rule dicts from ``skabm.behaviour``, applied in order at every tick: the model's
        event sequence (e.g. Poledna et al. 2023 §3.5).  Rules over
        unmapped agent classes no-op harmlessly.
    params : dict | None
        Parameter values by name, laid over ``skabm.behaviour.defaults()``, every
        behaviour's cited ``PARAMETERS``.  A parameter with no published value has no
        default and must be passed; a missing one raises at fit time, naming it.
    n_periods : int
        Number of ticks ``fit`` runs (and ``fit_iter`` yields).
    warm_start : bool
        When True, ``fit``/``fit_iter`` continue ticking a model that already
        exists — ``model_``, or the one passed as ``X`` — instead of rebuilding
        and re-initialising it.
    learner : Callable[[str, str, str], dict] | None
        ``(agg, class, predicate) -> rule``, called once per signal the rules read
        (``ex:sig__<agg>__<Class>__<pred>``, ``learning.consumed``).
        The rules it returns run after every tick, the opening state included,
        and write ``def:forecast`` on the signal's node, which is what
        ``behaviour.learning.expect`` reads.  Defaults to
        ``behaviour.learning.sac``, Poledna's Sample-Autocorrelation-learned
        expectations (eq. 6/9); another estimator is another function.  ``None``
        learns nothing, and every expectation stays at its structural zero.

    Attributes
    ----------
    model_ : fastrdf.Model
        The world state: empty after ``__init__``, populated and evolved by
        ``fit`` / ``fit_iter``.
    meta_ : fastrdf.Model
        Behaviour provenance.  Never holds agents — see "Two models" above.
    """

    def __init__(
        self,
        rules: Sequence[dict],
        params: dict | None = None,
        n_periods: int = 12,
        warm_start: bool = False,
        learner: Callable[[str, str, str], dict] | None = sac,
    ):
        self.rules = rules
        self.params = params
        self.n_periods = n_periods
        self.warm_start = warm_start
        self.learner = learner
        self.model_ = Model()
        self.meta_ = Model()
        self._learners, self._consumed, self._tick = [], set(), 0
        self._derivations = []

    def _cold_start(
        self,
        world: Model | None,
        rules: list[str],
    ) -> None:
        """Adopt the world and inject provenance.

        Runs only on a cold ``fit``/``fit_iter`` (warm_start=False); the tick
        loop in ``fit_iter`` is shared by both paths.  *world* is a fastrdf
        ``Model``, used as given and advanced in place; ``None`` is an empty one.

        The learners then run on the opening state, so the first tick already has a
        base period to measure growth against.
        """
        self.model_ = Model() if world is None else world
        self.meta_ = Model()
        rules_text = "\n".join(rules)
        for klass in sorted(self._classes()):
            if KIND.get(klass, "agent") == "agent" and f"ex:{klass}" not in rules_text:
                warnings.warn(
                    f"population {klass!r} is not referenced by any rule "
                    "(no 'ex:' + kind pattern): it is in the model but "
                    "stays inert during simulation.",
                    UserWarning,
                    stacklevel=4,
                )
        _inject_metadata(self.meta_, self.rules)
        self._bind_graph()
        self._tick = 0
        self._learn()

    def fit_iter(self, X=None) -> Iterator[pl.DataFrame]:
        """Take the world, then yield every agent's state after each of
        the ``n_periods`` ticks, with a ``t`` column: a run is ``pl.concat(...)``.

        *X* is a fastrdf ``Model`` — advanced in place, so whatever it already
        holds is the opening state.  ``None`` continues ``model_`` under
        ``warm_start``, and is an empty world otherwise.
        """
        if X is not None and not isinstance(X, Model):
            raise TypeError(
                f"X is a fastrdf Model, not {type(X).__name__}: map populations into "
                "one with skabm.template and Model.map, then pass the model."
            )
        merged = {**defaults(), **(self.params or {})}
        rules = [sparql(rule, merged) for rule in self.rules if not derived(rule)]
        self._derivations = _minted(self.rules) + [
            construct(rule, merged)
            for rule in _in_order([r for r in self.rules if derived(r)])
        ]
        self._consumed = consumed(self.rules)
        if self.warm_start:
            if X is not None:
                self.model_ = X
                self._bind_graph()
        else:
            self._cold_start(X, rules + self._derivations)
        self.derive()
        for _ in range(self.n_periods):
            for rule in rules:
                self.model_.update(rule)
            self.derive()
            self._tick += 1
            self._learn()
            yield _extract(self.model_).with_columns(t=pl.lit(self._tick))

    def derive(self) -> None:
        """Mint and derive again from the world as it stands."""
        self.model_.drop_graphs([TRANSIENT_GRAPH])
        for rule in self._derivations:
            self.model_.insert(rule, target_graph=TRANSIENT_GRAPH)

    def _learn(self) -> None:
        """Run the learners on this period, so the next tick's rules read forecasts
        that include it."""
        for rule in self._learners:
            self.model_.update(rule)

    def _bind_graph(self) -> None:
        """Settle what gets learned, from the classes the graph holds.

        A signal over a class the graph lacks gets no learner: there is no level to
        learn from, and its expectation stays at the structural zero ``expect``
        defaults to.
        """
        present = self._classes()
        params = {**defaults(), **(self.params or {})}
        self._learners = [
            sparql(rule, params)
            for signal in sorted(self._consumed if self.learner else ())
            if signal[1] in present
            for rule in _rules(self.learner(*signal))
        ]

    def _classes(self) -> set:
        """The ``ex:`` agent classes the graph holds, whoever put them there."""
        return {
            iri.strip("<>")[len(EX_NS) :]
            for iri in self.model_.query("SELECT DISTINCT ?c WHERE { ?s a ?c }")["c"]
            if iri.strip("<>").startswith(EX_NS)
        }

    def fit(self, X=None) -> RDFSimulator:
        """Take the world, run all ticks; return self."""
        for _ in self.fit_iter(X):
            pass
        return self
