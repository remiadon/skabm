"""
Populations drawn from a Turtle string of facts (the ``skabm-facts`` skill writes it, in
``skabm.shacl_repair``'s vocabulary).  ``make_graph`` returns them as a world, ready to
validate, repair or simulate; ``generate`` as a frame per class, for a model that adds
columns before mapping; ``report`` sets each fact against the frames.
"""

from __future__ import annotations

import re
from dataclasses import replace
from graphlib import TopologicalSorter
from urllib.parse import unquote

import numpy as np
import polars as pl
from fastrdf import Model
from scipy import sparse
from scipy.optimize import minimize

from skabm import shacl_repair
from skabm.sparql import _PREFIXES
from skabm.template import SCHEMA, TEMPLATES

# the nodes of a class that lie in each area: inside its outline, or nearest to its point
_WITHIN = """SELECT ?p ?n WHERE {{
  {{ ?p a ex:{area} ; def:geometry ?g . ?n a ex:{node} ; def:geometry ?h . FILTER(geof:sfIntersects(?h, ?g)) }}
  UNION
  {{ SELECT ?p ?n WHERE {{ {{ SELECT ?p ?n (ROW_NUMBER() OVER (PARTITION BY ?p ORDER BY ?d ?n) AS ?r) WHERE {{
    ?p a ex:{area} ; def:geometry ?g . FILTER(STRSTARTS(STR(?g), "POINT"))
    ?n a ex:{node} ; def:geometry ?h . BIND(geof:distance(?h, ?g, uom:metre) AS ?d) }} }} FILTER(?r = 1) }} }}
}}"""
_RANGES = """PREFIX fact: <http://example.net/skabm/fact#>
SELECT ?col ?lo ?hi WHERE { ?c fact:min ?min ; fact:max ?max . BIND(STR(?c) AS ?col) BIND(STR(?min) AS ?lo) BIND(STR(?max) AS ?hi) }"""


def _local(f: shacl_repair.Fact) -> shacl_repair.Fact:
    """*f* by local names, a frame's: ``Household``, ``income``."""

    def name(iri: str | None) -> str | None:
        return iri and unquote(re.search(r"[^#/:]+$", iri)[0])

    return replace(
        f,
        name=name(f.name),
        among=name(f.among),
        of=name(f.of),
        weight=name(f.weight),
        within=name(f.within),
        where=tuple((name(c), v) for c, v in f.where),
    )


def _facts(ttl: str) -> tuple[Model, list[shacl_repair.Fact]]:
    m = Model()
    m.reads(ttl, format="turtle")
    m.reads(shacl_repair.SHAPES, format="turtle", graph="urn:shapes")
    return m, [_local(f) for f in shacl_repair.facts(m, "urn:shapes")]


def read_facts(ttl: str) -> list[shacl_repair.Fact]:
    """The means and shares of a Turtle file."""
    return [f for f in _facts(ttl)[1] if f.kind != "Link"]


def report(df: pl.DataFrame, facts: list[shacl_repair.Fact]) -> pl.DataFrame:
    """Each fact against *df*, or a dict of frames by class: its agents, value, deviation,
    and whether it is met."""
    if isinstance(df, dict):
        return pl.concat(
            [
                report(df[c], [f for f in facts if f.among == c])
                for c in dict.fromkeys(f.among for f in facts)
                if c in df
            ]
        )
    value = df.select(
        *[f.measure().filter(f.members()).mean().alias(f.name) for f in facts]
    ).row(0)
    n = df.select(*[f.members().sum().alias(f.name) for f in facts]).row(0)
    return (
        pl.DataFrame(
            {
                "fact": [f.name for f in facts],
                "n": n,
                "value": value,
                "target": [f.target for f in facts],
                "tolerance": [f.tolerance for f in facts],
            },
            schema_overrides={"value": pl.Float64},
        )
        .with_columns(
            deviation=pl.col("value") - pl.col("target"),
        )
        .with_columns(ok=pl.col("deviation").abs() <= pl.col("tolerance") + 1e-9)
    )


def _deal(
    groups: pl.DataFrame, values: pl.Series, counts: np.ndarray, rng
) -> pl.Series:
    """Each group's ``counts[group, value]`` of *values*, dealt to its ``_row``s in a random order."""
    rows = np.concatenate([rng.permutation(r) for r in groups["_row"].to_list()])
    picked = values.gather(
        np.repeat(np.tile(np.arange(len(values)), groups.height), counts.ravel())
    )
    return pl.DataFrame({"_row": rows, values.name: picked}).sort("_row")[values.name]


_BOUND = 50.0  # ponytail: a fact's dual weight, in its standardized units; facts that disagree hit it


def _support(col: str, facts: list[shacl_repair.Fact], ranges: dict) -> pl.Series:
    """The values *col* may take: its declared range, else the values its facts name."""
    named = {f.value for f in facts if f.of == col and f.kind == "Share"} | {
        v for f in facts for c, v in f.where if c == col
    }
    numbers = sorted(v for v in named if isinstance(v, float))
    if col in ranges:
        lo, hi = ranges[col]
        if (
            lo.lstrip("-").isdigit() and hi.lstrip("-").isdigit()
        ):  # ponytail: every integer, 1e5 of them at most
            grid = np.arange(
                int(lo), int(hi) + 1, dtype=float
            )  # a quantity is a double, as the templates ask
        else:
            grid = np.linspace(
                float(lo), float(hi), 1001
            )  # ponytail: a 1,001-point grid for a real range
        return pl.Series(col, np.union1d(grid, numbers))
    if any(f.of == col and f.kind == "Mean" for f in facts) or not named:
        raise ValueError(
            f"{col}: no values to draw from; declare its range, def:{col} fact:min ... ; fact:max ..."
        )
    if named <= {"true", "false"}:
        return pl.Series(col, [False, True])
    if len(numbers) == len(named):
        return pl.Series(col, numbers)
    return pl.Series(col, sorted(map(str, named)))  # labels, "64102" among them


def _maxent(
    n: np.ndarray, member: np.ndarray, F: np.ndarray, t: np.ndarray, mean: np.ndarray
) -> np.ndarray:
    """``P[group, value]``: in each group the distribution of most entropy whose facts hold.

    *n* is each group's size, *member* which groups each fact is about (G x K), *F* each
    fact's statistic of each value (K x V), *t* the targets, *mean* which facts are means.
    The dual is convex in one weight per fact, ``P[g] ~ exp(sum_k w_k F[k])``; bounding
    the weights is an L1 cost on each fact's deviation, so facts that disagree leave the gap
    where it costs least.
    """
    lo, hi = F.min(1), F.max(1)
    # a mean measured from its support's end, in units of the target's distance to the
    # nearer end: an exponential tilt then needs a weight near 1 whatever the range
    scale = np.where(
        mean,
        np.maximum(np.minimum(abs(t - lo), abs(hi - t)), 1e-12 * (hi - lo + 1)),
        1.0,
    )
    shift = np.where(mean, lo, 0.0)
    F, t = (F - shift[:, None]) / scale[:, None], (t - shift) / scale
    gi, ki = np.nonzero(member)
    M = sparse.csr_array((np.ones(gi.size), (gi, ki)), shape=member.shape)
    nk, N = n @ member, n.sum()

    def probabilities(w):
        S = M @ (w[:, None] * F)
        top = S.max(1, keepdims=True)
        E = np.exp(S - top)
        Z = E.sum(1, keepdims=True)
        return E / Z, np.log(Z[:, 0]) + top[:, 0]

    def dual(w):
        P, logZ = probabilities(w)
        expected = (P[gi] * F[ki]).sum(1)  # each (group, fact) pair's statistic under P
        grad = np.bincount(ki, weights=n[gi] * expected, minlength=len(w)) - nk * t
        return (n @ logZ - w @ (nk * t)) / N, grad / N

    # start shares at log(target), exact when a group's shares partition its values
    start = np.clip(np.where(mean, 0.0, np.log(np.maximum(t, 1e-300))), -_BOUND, _BOUND)
    w = minimize(
        dual,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=[(-_BOUND, _BOUND)] * len(t),
        options={"maxiter": 20_000, "maxfun": 40_000, "ftol": 1e-15, "gtol": 1e-12},
    ).x
    return probabilities(w)[0]


def _local_id(column: str) -> pl.Expr:
    return pl.col(column).str.extract(r"[#/:]([^#/:]+)>$")


def _nodes(world: Model | None, f: shacl_repair.Fact, node: str, group: pl.DataFrame):
    """*node*'s ids in *world*, and for each row of *group* which of them it may name:
    all, or with ``fact:within`` those in the area its ``within`` column names."""
    if world is None:
        return None, None
    ids = world.query(_PREFIXES + f"SELECT ?n WHERE {{ ?n a ex:{node} }} ORDER BY ?n")
    ids = ids.select(_local_id("n"))["n"]
    if not f.within:
        return ids, np.ones((group.height, len(ids)), bool)
    area = str(SCHEMA[f.among][f.within][0])
    pairs = world.query(_PREFIXES + _WITHIN.format(area=area, node=node))
    index = {n: i for i, n in enumerate(ids)}
    inside: dict = {}
    for p, n in pairs.select(_local_id("p"), _local_id("n")).iter_rows():
        inside.setdefault(p, []).append(index[n])
    allowed = np.zeros((group.height, len(ids)), bool)
    for g, p in enumerate(group[f.within]):
        allowed[g, inside.get(p, [])] = True
    return ids, allowed


def generate(
    facts: str, n_agents: dict[str, int], seed: int = 0, world: Model | None = None
) -> dict[str, pl.DataFrame]:
    """*n_agents* agents of each class, ``{"Firm": 120, "Household": 2222}``, drawn from the
    facts of a Turtle file alone: a frame per class, its rows ``id``'d ``Firm_0``, ...

    A column takes the values its facts name (true and false for a boolean), or every
    number in its declared range (``def:size fact:min 1 ; fact:max 10000``).  Columns are
    drawn in order, each within the groups its facts condition on, and in each group as
    the distribution of most entropy that meets them (Jaynes 1957): only what the facts
    say, nothing more.  A share fixes a value's weight; a mean tilts the uniform
    exponentially, and a mean of logs makes it a power law.  A link column (``fact:Link``)
    takes the ids of the class its template points at, in proportion to their
    ``fact:weight`` column, so a class is drawn after those it links to; a class not drawn
    links to the nodes *world* has, those lying in an area with ``fact:within`` (none
    without a world).  Counts are
    rounded cumulatively from a random offset: a group keeps its size, each count is within
    one agent of its share, and many small groups add up to the shares.
    """
    m, fs = _facts(facts)
    ranges = {
        c.rsplit(":", 1)[-1].rsplit("#", 1)[-1]: (lo, hi)
        for c, lo, hi in m.query(_RANGES).iter_rows()
    }
    target = {
        (f.among, f.of): SCHEMA[f.among][f.of][0] for f in fs if f.kind == "Link"
    }  # the class it names
    rng, agents = np.random.default_rng(seed), {}
    for cls in TopologicalSorter(
        {
            c: [t for (a, _), t in target.items() if a == c and t in n_agents]
            for c in n_agents
        }
    ).static_order():
        about = [f for f in fs if f.among == cls]
        cols = sorted(
            {f.of for f in about} | {c for f in about for c, _ in f.where}
        )  # a set's order changes with the process
        needs = {
            c: sorted(
                {w for f in about if f.of == c for w, _ in f.where}
                | {f.within for f in about if f.of == c and f.within}
            )
            for c in cols
        }
        out = pl.DataFrame({"_row": np.arange(n_agents[cls])})
        for col in TopologicalSorter(
            needs
        ).static_order():  # CycleError if two columns condition each other
            on = [f for f in about if f.of == col]
            keys = sorted(
                {c for f in on for c, _ in f.where} | {f.within for f in on if f.within}
            ) or [pl.lit(0).alias("_all")]
            groups = out.group_by(keys, maintain_order=True).agg("_row")
            n = groups["_row"].list.len().to_numpy().astype(float)
            if on and on[0].kind == "Link" and target[cls, col] not in agents:
                ids, allowed = _nodes(world, on[0], target[cls, col], groups)
                if ids is None or ids.is_empty():
                    continue  # nothing to name: the link stays unset
                values = pl.concat([pl.Series(col, [None], pl.String), ids.alias(col)])
                w = np.c_[np.zeros(groups.height), allowed.astype(float)]
                some = groups.select(on[0].members()).to_numpy() & (
                    w.sum(1, keepdims=True) > 0
                )
                P = np.where(
                    some,
                    w / np.maximum(w.sum(1, keepdims=True), 1),
                    np.eye(1, len(values)),
                )
            elif (
                on and on[0].kind == "Link"
            ):  # the members pick a linked agent, the rest none
                linked = agents[target[cls, col]]
                values = pl.concat(
                    [pl.Series(col, [None], pl.String), linked["id"].alias(col)]
                )
                w = np.r_[
                    0.0,
                    linked[on[0].weight] if on[0].weight else np.ones(linked.height),
                ]
                P = np.where(
                    groups.select(on[0].members()).to_numpy(),
                    w / w.sum(),
                    np.eye(1, len(values)),
                )
            elif on:
                values = _support(col, about, ranges)
                member = np.column_stack(
                    [groups.select(f.members()).to_series().to_numpy() for f in on]
                )
                F = np.stack(
                    [
                        pl.DataFrame(values).select(f.measure()).to_series().to_numpy()
                        for f in on
                    ]
                )
                if not np.isfinite(F).all():
                    raise ValueError(f"{col}: a mean of logs needs values above 0")
                P = _maxent(
                    n,
                    member,
                    F,
                    np.array([f.target for f in on]),
                    np.array([f.kind == "Mean" for f in on]),
                )
            else:
                values = _support(col, about, ranges)
                P = np.full((groups.height, len(values)), 1.0 / len(values))
            # from a random offset per group: a group of one agent takes each value with its
            # probability, where rounding to the nearest would always give it the likeliest
            cum = np.floor(n[:, None] * np.cumsum(P, 1) + rng.random((len(n), 1)))
            cum[:, -1] = n
            out = out.with_columns(
                _deal(
                    groups, values, np.diff(cum, prepend=0.0, axis=1).astype(int), rng
                )
            )
        agents[cls] = out.select(
            pl.format(f"{cls}_{{}}", "_row").alias("id"), pl.exclude("_row")
        )
    return agents


def make_graph(
    facts: str, n_agents: dict[str, int], seed: int = 0, world: Model | None = None
) -> Model:
    """``generate``'s population mapped through ``TEMPLATES``, its links as edges, beside the
    facts and the shapes that check them (graph ``urn:shapes``), in *world* if given: the
    nodes a link names that are not drawn, such as a road network's junctions, are there
    already.  The facts must give every field a template requires."""
    if world is None:
        world, _ = _facts(facts)
    else:
        world.reads(facts, format="turtle")
        world.reads(shacl_repair.SHAPES, format="turtle", graph="urn:shapes")
    for cls, frame in generate(facts, n_agents, seed, world).items():
        world.map(TEMPLATES[cls], frame)
    return world


if (
    __name__ == "__main__"
):  # a DVC stage: python -m skabm.datasets Firm=120,Household=2222 ... < facts.ttl
    import json
    import sys
    import time

    TTL = sys.stdin.read()
    FACTS = read_facts(TTL)
    KIND = {f.name: f.kind for f in FACTS}

    def run(n_agents: dict) -> dict:
        """Time and error of a population: shares in agents (the rounding floor is what whole
        agents cannot beat), means by their worst relative error."""
        t0 = time.perf_counter()
        agents = generate(TTL, n_agents)
        seconds = time.perf_counter() - t0
        r = report(agents, FACTS).with_columns(
            kind=pl.col("fact").replace_strict(KIND),
            expected=pl.col("target") * pl.col("n"),
        )
        shares, means = (
            r.filter(pl.col("kind") == "Share"),
            r.filter(pl.col("kind") == "Mean"),
        )
        out = {
            "seconds": round(seconds, 2),
            "facts": r.height,
            "facts_missed": int((~r["ok"]).sum()),
        }
        if shares.height:
            out |= {
                "shares_agents_off": round(
                    (shares["deviation"] * shares["n"]).abs().sum(), 1
                ),
                "shares_rounding_floor": round(
                    (shares["expected"] - shares["expected"].round()).abs().sum(), 1
                ),
            }
        if means.height:
            out |= {
                "means_worst_relative_error": round(
                    (means["deviation"] / means["target"]).abs().max(), 4
                )
            }
        return out

    print(
        json.dumps(
            {
                a: run({c: int(n) for c, n in (kv.split("=") for kv in a.split(","))})
                for a in sys.argv[1:]
            },
            indent=2,
        )
    )
