"""
SHACL repair: the fewest moves of values between nodes that make a graph's facts hold.

A fact (``SHAPES``, ``shacl_repair.ttl``, whose header is the language) is a mean or a
share of one property over the nodes of a class meeting some conditions, with a target
and a tolerance; ``Model.validate`` says which fail.  ``repair`` keeps each value's count
and the conditions' properties: nodes sharing those conditions are interchangeable, so
the unknown is ``x[group, value]``, and means and shares are linear in it.  HiGHS solves
that MILP to its optimum, least excess deviation first, then fewest moves, so a graph
that conforms is left alone.  ``apply(world, repair(world, "urn:shapes"))`` writes it.
"""

from __future__ import annotations

from dataclasses import dataclass
from graphlib import TopologicalSorter
from pathlib import Path

import numpy as np
import polars as pl
from fastrdf import Model, RDFType, SolutionMappings
from scipy import sparse
from scipy.optimize import LinearConstraint, milp

SHAPES = Path(__file__).with_suffix(".ttl").read_text()
_FACT = "http://example.net/skabm/fact#"
_READ = f"""PREFIX fact: <{_FACT}>
SELECT ?fact ?kind ?among ?of ?value ?vnum ?log ?target ?tolerance ?on ?equals ?enum ?weight ?within WHERE {{
  ?f a ?k ; fact:among ?c ; fact:of ?o .
  VALUES ?k {{ fact:Mean fact:Share fact:Link }}
  OPTIONAL {{ ?f fact:target ?tg }}  OPTIONAL {{ ?f fact:weight ?wt }}  BIND(STR(?wt) AS ?weight)
  OPTIONAL {{ ?f fact:within ?wi }}  BIND(STR(?wi) AS ?within)
  FILTER(BOUND(?tg) || ?k = fact:Link)  # a collection's head has no target of its own
  OPTIONAL {{ ?f fact:value ?v }}  OPTIONAL {{ ?f fact:log ?log }}  OPTIONAL {{ ?f fact:tolerance ?tol }}
  BIND(STR(?tg) AS ?target) BIND(STR(?tol) AS ?tolerance)  # a file may mix 0.5 and 1e-5
  OPTIONAL {{ ?f fact:where ?w . ?w fact:on ?n ; fact:equals ?e }}
  BIND(STR(?f) AS ?fact) BIND(STRAFTER(STR(?k), "#") AS ?kind) BIND(STR(?c) AS ?among) BIND(STR(?o) AS ?of)
  BIND(STR(?v) AS ?value) BIND(STR(?n) AS ?on) BIND(STR(?e) AS ?equals)
  BIND(isNumeric(?v) AS ?vnum) BIND(isNumeric(?e) AS ?enum)  # "64102" is a label, 64102 a number
}}"""


@dataclass(frozen=True)
class Fact:
    """A ``Mean`` or ``Share`` of property *of* over the nodes of class *among* meeting
    every ``(property, value)`` of *where*, IRIs as strings.  A ``Link`` is read for
    generators and never repaired."""

    name: str
    kind: str
    among: str
    of: str
    target: float
    value: str | float | None = (
        None  # a Share's value: a float if the file writes a number, else its text
    )
    log: bool = False
    tolerance: float = 0.0
    where: tuple[tuple[str, str | float], ...] = ()
    weight: str | None = (
        None  # a Link's: the property of the linked nodes it draws in proportion to
    )
    within: str | None = None  # a Link's: the property naming the area its node lies in

    def members(self) -> pl.Expr:
        return pl.all_horizontal(
            pl.repeat(True, pl.len()), *[_eq(c, v) for c, v in self.where]
        )

    def measure(self) -> pl.Expr:
        if self.kind == "Share":
            return _eq(self.of, self.value).cast(pl.Float64)
        x = pl.col(self.of).cast(pl.Float64)
        return x.log() if self.log else x


def _eq(col: str, v: str | float) -> pl.Expr:
    """*col* equals *v*: as numbers when the file writes one (0.5 or 5e-1 alike), else as text."""
    if isinstance(v, str):
        return pl.col(col).cast(pl.String) == v
    return pl.col(col).cast(pl.Float64, strict=False) == v


def _typed(v: str | None, number: bool | None) -> str | float | None:
    return float(v) if number else v


def facts(model: Model, shape_graph: str) -> list[Fact]:
    """The facts *model* states, each collection expanded by the shapes' rule."""
    model.validate(shape_graph=shape_graph, only_shapes=[_FACT + "CollectionShape"])
    rows = model.query(_READ)
    return [
        Fact(
            name,
            r["kind"][0],
            r["among"][0],
            r["of"][0],
            float(r["target"][0] or "nan"),
            _typed(r["value"][0], r["vnum"][0]),
            bool(r["log"][0]),
            float(r["tolerance"][0] or 0.0),
            tuple(
                (c, _typed(v, num))
                for c, v, num in zip(r["on"], r["equals"], r["enum"])
                if c is not None
            ),
            r["weight"][0],
            r["within"][0],
        )
        for (name,), r in rows.sort("fact", "on").group_by(
            "fact", maintain_order=True
        )  # validate infers in parallel
    ]


def repair(model: Model, shape_graph: str, time_limit: float = 60.0) -> pl.DataFrame:
    """The least change that makes *model*'s facts hold, or brings them closest: a row per
    node whose ``property`` moves, to the value its ``source`` node holds now.  HiGHS gets
    *time_limit* seconds per property.  Nothing is written: that is ``apply``."""
    fs = [f for f in facts(model, shape_graph) if f.kind != "Link"]
    moves = [
        pl.DataFrame(schema=dict.fromkeys(["node", "property", "source"], pl.String))
    ]
    for cls in dict.fromkeys(f.among for f in fs):
        about = [f for f in fs if f.among == cls]
        moving = {f.of for f in about}
        cols = sorted(moving | {c for f in about for c, _ in f.where})
        # ponytail: one value per node and property; a node missing one of them is left out
        nodes = "".join(f" ; <{c}> ?v{i}" for i, c in enumerate(cols))
        df = model.query(
            f"SELECT * WHERE {{ ?node a <{cls}>{nodes} }}", solution_mappings=True
        ).mappings
        df = df.rename({f"v{i}": c for i, c in enumerate(cols)})
        needs = {
            c: {w for f in about if f.of == c for w, _ in f.where} & moving
            for c in moving
        }
        for col in TopologicalSorter(
            needs
        ).static_order():  # CycleError if two properties condition each other
            p = _fit(df, col, [f for f in about if f.of == col], time_limit)
            moved = np.flatnonzero(p != np.arange(len(p)))
            moves.append(
                pl.DataFrame(
                    {
                        "node": df["node"].gather(moved),
                        "property": col,
                        "source": df["node"].gather(p[moved]),
                    }
                )
            )
            df = df.with_columns(df[col].gather(p))
    return pl.concat(moves)


def apply(model: Model, moves: pl.DataFrame) -> None:
    """Make *moves*: each node takes the value its source holds now, all at once."""
    for (prop,), m in moves.group_by("property"):
        pairs = SolutionMappings(
            m.select("node", "source"), {"node": RDFType.IRI, "source": RDFType.IRI}
        )
        model.update(
            f"DELETE {{ ?node <{prop}> ?old }} INSERT {{ ?node <{prop}> ?new }} "
            f"WHERE {{ PVALUES (?node ?source) moves ?node <{prop}> ?old . ?source <{prop}> ?new }}",
            parameters={"moves": pairs},
        )


def _fit(
    df: pl.DataFrame, col: str, facts: list[Fact], time_limit: float
) -> np.ndarray:
    """``p``: node ``i`` takes the value of *col* node ``p[i]`` holds, the least change
    that meets *facts*."""
    keys = sorted({c for f in facts for c, _ in f.where})
    df = df.with_columns(
        _g=pl.struct(pl.lit(0), *keys).rank("dense") - 1,
        _v=pl.col(col).rank("dense") - 1,
    )
    groups, values = df.unique("_g").sort("_g"), df.unique("_v").sort("_v")
    g, v = df["_g"].to_numpy(), df["_v"].to_numpy()
    G, V, K, GV = (
        groups.height,
        values.height,
        len(facts),
        groups.height * values.height,
    )
    have = np.zeros((G, V))
    np.add.at(have, (g, v), 1)
    member = np.column_stack(
        [groups.select(f.members()).to_series().to_numpy() for f in facts]
    )  # G x K
    coef = np.column_stack(
        [values.select(f.measure()).to_series().to_numpy() for f in facts]
    )  # V x K
    F = sparse.vstack(
        [
            sparse.kron(sparse.coo_array(member[None, :, k]), coef[None, :, k])
            for k in range(K)
        ]
    )
    n = have.sum(1) @ member
    target, tol = (
        np.array([f.target for f in facts]) * n,
        np.array([f.tolerance for f in facts]) * n,
    )

    eye, zero = sparse.eye_array, (lambda r, c: sparse.csr_array((r, c)))
    A = sparse.vstack(
        [  # the unknowns: x[group, value], the excess deviations s, the moves m
            sparse.hstack(
                [sparse.kron(eye(G), np.ones((1, V))), zero(G, K + GV)]
            ),  # a group keeps its size
            sparse.hstack(
                [sparse.kron(np.ones((1, G)), eye(V)), zero(V, K + GV)]
            ),  # a value keeps its count
            sparse.hstack([F, -eye(K), zero(K, GV)]),
            sparse.hstack([-F, -eye(K), zero(K, GV)]),  # s >= |sum - target| - tol
            sparse.hstack(
                [eye(GV), zero(GV, K), eye(GV)]
            ),  # m >= have - x, the values leaving each group
        ]
    )
    lo = np.r_[have.sum(1), have.sum(0), np.full(2 * K, -np.inf), have.ravel()]
    hi = np.r_[
        have.sum(1), have.sum(0), tol + target, tol - target, np.full(GV, np.inf)
    ]
    # ponytail: a move costs 1e-6 of a unit of deviation; solve twice if it ever buys deviation
    res = milp(
        np.r_[np.zeros(GV), np.ones(K), np.full(GV, 1e-6)],
        constraints=LinearConstraint(A, lo, hi),
        integrality=np.r_[np.ones(GV), np.zeros(K + GV)],
        options={"time_limit": time_limit},
    )
    if res.x is None:
        raise RuntimeError(f"{col}: {res.message}")
    x = np.rint(res.x[:GV]).reshape(G, V)

    # a node keeps its value while its group keeps that many; the others take, in order of
    # their old value, what their group lacks, each from a node giving that value up
    keep = np.minimum(have, x)
    m = np.flatnonzero(
        df.select(pl.int_range(pl.len()).over("_g", "_v")).to_series().to_numpy()
        >= keep[g, v]
    )
    m = m[np.lexsort((v[m], g[m]))]
    takes = np.repeat(np.tile(np.arange(V), G), (x - keep).ravel().astype(int))
    p = np.arange(len(df))
    p[m[np.argsort(takes, kind="stable")]] = m[np.argsort(v[m], kind="stable")]
    return p
