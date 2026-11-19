"""Where agents sit and who their neighbours are: an ``(id, neighbor)`` frame for
``template.links("neighbor")`` on a lattice, and, among points, the SPARQL UPDATE that
writes the same links from each cell's ``geometry``.

``geo_neighbors`` is GeoSPARQL, which needs maplib EE; a world built as
``Model(indexing_options=IndexingOptions(geo=True))`` runs it 6-30x faster.  Which
areas a link touches is not stored at all: a rule reads it, ``dsl.intersects``.
"""

from __future__ import annotations

import polars as pl

from skabm.sparql import _PREFIXES


def moore_neighbors(agents: pl.DataFrame, torus: bool = False) -> pl.DataFrame:
    """``(id, neighbor)``: the up to eight *agents* one step away in ``x``, ``y`` or both,
    a Moore neighbourhood, bounded by the lattice's edges or, if *torus*, wrapped around
    them."""
    size = agents["x"].max() + 1
    steps = (
        pl.DataFrame({"dx": [-1.0, 0.0, 1.0]})
        .join(pl.DataFrame({"dy": [-1.0, 0.0, 1.0]}), how="cross")
        .filter((pl.col("dx") != 0) | (pl.col("dy") != 0))
    )

    def step(axis: str) -> pl.Expr:
        moved = pl.col(axis) + pl.col(f"d{axis}")
        return moved % size if torus else moved

    return (
        agents.select("id", "x", "y")
        .join(steps, how="cross")
        .select("id", x=step("x"), y=step("y"))
        .join(agents.select(neighbor="id", x="x", y="y"), on=["x", "y"])
        .select("id", "neighbor")
    )


def geo_neighbors(
    radius: float = 1.7,  # scenario knob: neighbour cutoff, in the points' units
) -> str:
    """The SPARQL UPDATE linking every ``Cell`` to the others whose ``geometry`` point
    lies within *radius*, measured in the points' own coordinates (``uom:degree``:
    planar, unprojected), for ``model.update`` once the cells are mapped.

    ponytail: GeoSPARQL's distance compares every pair, 10k cells in ~17 s on a
    geo-indexed world; a k-d tree's ``(id, neighbor)`` frame is the upgrade.
    """
    return (
        _PREFIXES
        + f"""INSERT {{ ?a def:neighbor ?b }} WHERE {{
    ?a a ex:Cell ; def:geometry ?ga . ?b a ex:Cell ; def:geometry ?gb .
    FILTER(?a != ?b && geof:distance(?ga, ?gb, uom:degree) <= {float(radius)!r})
}}"""
    )
