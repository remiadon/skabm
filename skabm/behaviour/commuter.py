"""Commuters, the routes and modes they choose among, and the road links they load.

Day-to-day route choice (Horowitz 1984; Cascetta 1989), pivot-point nested-logit mode
shares (Koppelman 1983), daily replanning (Horni, Nagel & Axhausen 2016), BPR link
delays (Bureau of Public Roads 1964), and the traffic an area's links carry.  A
commuter drawn by ``make_graph`` (its ``home``, ``work`` and census ``mode``) is its own
OD: ``trips`` gives it its ends, options and bike and walk legs, ``reroute`` its car and
bus routes, and ``option_census`` its home-work pair's census shares as the pivot's base.
"""

from __future__ import annotations

import json
import zlib
from collections.abc import Sequence

import polars as pl
import sympy as sp
from fastrdf import Model
from scipy.spatial import cKDTree
from sympy.stats import Uniform

from skabm.dsl import (
    Agents,
    coalesce,
    distance,
    gather,
    intersects,
    pick,
    running_sum,
    sum_over,
    sum_where,
    total_by,
)
from skabm.sparql import _PREFIXES, EX_NS

# def:mode codes; bike and walk routes have no links, their time is their extra
MODES = {"car": 0.0, "bus": 1.0, "bike": 2.0, "walk": 3.0}
# routes' search: links as graph nodes between the junctions they start and end at
_EDGES = "fastrdf:inversePredicate def:src ; fastrdf:predicate def:dst"

Route, Option, Commuter = Agents("Route"), Agents("Option"), Agents("Commuter")
Link, Area = Agents("Link"), Agents("Area")
bus_factor, theta, anchor, mu, replan = sp.symbols("bus_factor theta anchor mu replan")
walk_reach, bike_reach = sp.symbols("walk_reach bike_reach")
peak_factor, demand, bpr_alpha, bpr_beta = sp.symbols(
    "peak_factor demand bpr_alpha bpr_beta"
)
PARAMETERS = {
    bus_factor: 1.6,  # unsourced: bus over car in-vehicle time, stops and dwell
    theta: 1 / 300,  # unsourced: route-choice scale per second, 5 minutes is a factor e
    anchor: 1.0,  # scenario knob: 1 while warming up the base, 0 to pivot against it
    mu: 0.3,  # unsourced: mode over route scale, <= 1 for a nested logit
    replan: 0.1,  # share reconsidering each day, Horni, Nagel & Axhausen (2016)
    peak_factor: 0.8,  # unsourced: peak-hour vehicles per daily car commuter, calibrate
    demand: 1.0,  # scenario knob: period of the year, 1 = school-term weekday
    bpr_alpha: 0.15,  # Bureau of Public Roads (1964)
    bpr_beta: 4.0,  # Bureau of Public Roads (1964)
    walk_reach: 4_000.0,  # unsourced: crow-fly metres beyond which a census walk is an artefact
    bike_reach: 15_000.0,  # unsourced: the same for a bike
}


def _leg(route):
    """Seconds on each link of *route* (``Route`` or ``Commuter.route``): cars in
    yesterday's congestion (free flow before any load), buses slower by bus_factor,
    at free flow on a bus lane."""
    loaded = coalesce(route.via.time, route.via.t0)
    bus = sp.Piecewise((route.via.t0, route.via.busway > 0), (loaded, True))
    return sp.Piecewise((loaded, sp.Eq(route.mode, 0)), (bus_factor * bus, True))


# Horowitz (1984) TR-B 18(1); Cascetta (1989) TR-B 23(1)
route_time = {
    Route.time: Route.extra + sum_over(Route.via, _leg(Route)),
    Route.open: sp.Piecewise(
        (0, sp.Eq(Route.mode, 0) & (sum_over(Route.via, 1 - Route.via.car) > 0)),
        (1, True),
    ),
}
# skabm: the commuters of the trip's home-work pair the census puts on the option's mode
# (as make_graph drew them), none where the mode cannot make the trip: a census walk of
# 25 km is a home-worker's or a second home's, not an option
trip = Option.commuter
crow = distance(trip.origin.geometry, trip.destination.geometry)
pair = sp.Eq(Commuter.home, gather(trip, Commuter.home)) & sp.Eq(
    Commuter.work, gather(trip, Commuter.work)
)
reachable = (sp.Ne(Option.mode, MODES["walk"]) | (crow <= walk_reach)) & (
    sp.Ne(Option.mode, MODES["bike"]) | (crow <= bike_reach)
)
option_census = {
    Option.census: sp.Piecewise(
        (
            sum_where(
                Commuter, pair & sp.Eq(Commuter.mode, Option.mode), Commuter.weight
            ),
            reachable,
        ),
        (0, True),
    )
}
# Koppelman (1983) J. Transp. Eng. 109(4): the observed share the pivot starts from
option_share0 = {
    Option.share0: sp.Piecewise(
        (
            Option.census / total_by(Option.od, Option.census),
            total_by(Option.od, Option.census) > 0,
        ),
        (0, True),
    )
}
# Ben-Akiva & Lerman (1985), Discrete Choice Analysis, ch. 10
option_sum = {
    Option.s: sum_over(Route.option, Route.open * sp.exp(-theta * Route.time))
}
# Koppelman (1983) J. Transp. Eng. 109(4)
option_base = {
    Option.s0: sp.Piecewise(
        (Option.s, anchor > 0), (coalesce(Option.s0, Option.s), True)
    )
}
weight = sp.Piecewise(
    (Option.share0 * (Option.s / Option.s0) ** mu, (Option.s > 0) & (Option.s0 > 0)),
    (0, True),
)
# Koppelman (1983) J. Transp. Eng. 109(4); Daly, Fox & Tsang (2005)
option_share = {
    Option.share: sp.Piecewise(
        (weight / total_by(Option.od, weight), total_by(Option.od, weight) > 0),
        (Option.share0, True),
    )
}
prob = sp.Piecewise(
    (
        Route.option.share * Route.open * sp.exp(-theta * Route.time) / Route.option.s,
        Route.option.s > 0,
    ),
    (0, True),
)
# Daganzo & Sheffi (1977) Transp. Sci. 11(3)
route_prob = {Route.prob: prob}
route_cum = {Route.cum: running_sum(Route.rank, Route.prob, Route.od)}
draw = sp.Piecewise(
    (Commuter.u / replan, Commuter.u < replan),
    ((Commuter.u - replan) / (1 - replan), True),
)
# Horni, Nagel & Axhausen (2016), The Multi-Agent Transport Simulation MATSim
route_choice = {
    Commuter.route: coalesce(
        pick(
            Route,
            sp.Eq(Route.od, Commuter.od)
            & (Route.prob > 1e-9)
            & (draw < Route.cum)
            # replanning, on a route closed to its mode, or on none yet
            & ((Commuter.u < replan) | sp.Eq(coalesce(Commuter.route.open, 0), 0)),
            Route.cum,
        ),
        Commuter.route,
    )
}
# skabm: the commuters on each route, by weight
route_load = {Route.load: sum_over(Commuter.route, Commuter.weight)}
# Bureau of Public Roads (1964), Traffic Assignment Manual
link_load = {
    Link.flow: sum_over(
        Route.via, sp.Piecewise((Route.load, sp.Eq(Route.mode, 0)), (0, True))
    )
    * peak_factor
    * demand
}
bpr_delay = {
    Link.time: Link.t0 * (1 + bpr_alpha * (Link.flow / Link.capacity) ** bpr_beta)
}
# skabm: a commuter's time and mode read off its route, and its draw for the next day
mode = Commuter.route.mode
commuter_state = {
    Commuter.time: Commuter.route.extra
    + sum_over(Commuter.route.via, _leg(Commuter.route)),
    **{
        getattr(Commuter, name): sp.Piecewise((1, sp.Eq(mode, code)), (0, True))
        for name, code in MODES.items()
    },
    Commuter.u: Uniform("u", 0, 1),
}
# skabm: the exposure an old town's foundations feel, on the links the area intersects
area_traffic = {
    Area.vkt: sum_where(
        Link, intersects(Link.geometry, Area.geometry), Link.flow * Link.length
    )
    / 1000
}


def pedestrianize(areas: Sequence[str] = (), streets: Sequence[str] = ()) -> str:
    """The SPARQL UPDATE that closes streets to cars, as a string for ``model_.update``.

    A closure is named either by ``Area`` — every link the polygon intersects
    (GeoSPARQL) — or by street name, which is how a corridor is closed
    without a polygon around it.  Buses, bikes and walkers are untouched: their
    routes never read ``def:car``.
    """
    quoted = [
        " ".join(f'"{name}"' for name in names) or '""' for names in (areas, streets)
    ]
    return (
        _PREFIXES
        + f"""
DELETE {{ ?l def:car ?c0 }}
INSERT {{ ?l def:car 0e0 }}
WHERE {{
    ?l a ex:Link ; def:car ?c0 .
    FILTER(?c0 > 0e0)
    {{ ?l def:geometry ?lg . ?a a ex:Area ; def:name ?area ; def:geometry ?ag .
       VALUES ?area {{ {quoted[0]} }} FILTER(geof:sfIntersects(?lg, ?ag)) }}
    UNION
    {{ ?l def:name ?street . VALUES ?street {{ {quoted[1]} }} }}
}}
"""
    )


def routes(
    world: Model,
    nodes: pl.DataFrame,
    zones: pl.DataFrame,
    ods: pl.DataFrame,
    mode: float,
    cost: str = "t0",
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """One shortest path per OD on *world*'s links as they are now, driven (or ridden)
    between the zones' nearest junctions.

    *nodes* are the junctions links start and end at, ``id``, ``x``, ``y`` in metres;
    *zones* are ``id``, ``x``, ``y`` and ``speed``, the metres per second at which a
    zone reaches the network; *ods* are ``od``, ``origin``, ``destination`` (zone ids).
    A car avoids the links closed to it (``def:car`` 0), a bus takes any; *cost* is
    the link field paid on entering it, ``t0`` or today's congested ``time``.

    A zone joins the network at the nearest junction of its largest strongly
    connected component, and the connector at both ends is ``extra`` seconds.
    That one rule is what makes a pedestrianised centre reachable by car: a zone
    left inside it walks out to the nearest street cars still use.

    Returns ``(routes, via)``.  ``routes`` has ``id``, ``od``, ``mode``, ``rank``,
    ``extra`` and ``time``, the last filled only for a path of no links (both
    ends on one junction).  ``rank`` is a CRC of mode and path, so a path found again
    gets the same id and rank, and re-mapping it adds nothing.  ``via`` is the
    long ``(id, via)`` frame ``template.via`` maps.

    Components and paths are fastrdf's (``fastrdf:component``, ``fastrdf:shortestPath``)
    over the links themselves, ``junction <-src- link -dst-> junction``, so *cost* is
    paid on entering a link and parallel links compete.
    """
    avoid = ""
    if mode == MODES["car"]:
        closed = world.query(
            _PREFIXES + "SELECT ?l WHERE { ?l a ex:Link ; def:car 0e0 }"
        )
        avoid = f" ; fastrdf:avoid {', '.join(closed['l'])}" if closed.height else ""
    strong = world.query(
        _PREFIXES
        + f"""SELECT DISTINCT ?n ?c WHERE {{
    ?n fastrdf:component [ {_EDGES} ; fastrdf:strong true ; fastrdf:componentId ?c{avoid} ]
}}"""
    ).select(id=_id("n"), c="c")
    # links are graph nodes too: dropped here; the nodes' order breaks a tie in the snap
    # ponytail: three polars joins (snap, then each trip's two ends); a rule's pick of the
    # nearest reachable junction replaces them once fastrdf orders by distance in rules
    junctions = nodes.join(strong, on="id", maintain_order="left")
    largest = junctions.group_by("c").len().sort("len", "c", descending=[True, False])
    reachable = junctions.filter(pl.col("c") == largest["c"][0])
    tree = cKDTree(reachable.select("x", "y").to_numpy())
    gap, nearest = tree.query(zones.select("x", "y").to_numpy())
    access = zones.select(
        "id", node=reachable["id"].gather(nearest), walk=pl.Series(gap) / zones["speed"]
    )
    trips = ods.join(
        access.rename({"id": "origin", "node": "o", "walk": "wo"}), on="origin"
    ).join(
        access.rename({"id": "destination", "node": "d", "walk": "wd"}),
        on="destination",
    )

    pairs = " ".join(
        f"(<{EX_NS}{o}> <{EX_NS}{d}>)"
        for o, d in trips.select("o", "d").unique().sort("o", "d").iter_rows()
    )
    shortest = world.query(
        _PREFIXES
        + f"""SELECT ?o ?d ?nodes WHERE {{
    VALUES (?o ?d) {{ {pairs} }}
    ?o fastrdf:shortestPath ?p .
    ?p {_EDGES} ; fastrdf:object ?d ; fastrdf:weight def:{cost} ;
       fastrdf:minLength 0 ; fastrdf:pathNodes ?nodes{avoid} .
}}"""
    ).select(_id("o"), _id("d"), "nodes")
    path_of = {
        (o, d): [step.removeprefix(EX_NS) for step in json.loads(steps)[1::2]]
        for o, d, steps in shortest.iter_rows()
    }

    found, via = [], []
    for od, o, d, extra in trips.select(
        "od", "o", "d", pl.col("wo") + pl.col("wd")
    ).iter_rows():
        path = path_of.get((o, d), [])  # both ends in one component: none is missing
        # the end junctions too: an empty path is still a different route from a new one
        key = f"{mode}:{o}:{d}:{','.join(path)}"
        rank = zlib.crc32(key.encode())
        rid = f"{od}_m{int(mode)}_{rank:08x}"
        found.append((rid, od, float(rank), extra, None if path else extra))
        via.extend((rid, link) for link in path)
    return (
        pl.DataFrame(
            found,
            schema={
                "id": pl.String,
                "od": pl.String,
                "rank": pl.Float64,
                "extra": pl.Float64,
                "time": pl.Float64,
            },
            orient="row",
        ).with_columns(mode=pl.lit(mode)),
        pl.DataFrame(via, schema={"id": pl.String, "via": pl.String}, orient="row"),
    )


def _id(column: str) -> pl.Expr:
    """The id an ``ex:`` IRI column names: ``<...skabm#W>`` is ``W``."""
    return pl.col(column).str.strip_prefix(f"<{EX_NS}").str.strip_suffix(">")


# a place's junctions, numbered: those inside its outline, or the nearest to its point
_ENDS = """{ SELECT ?p ?j (ROW_NUMBER() OVER (PARTITION BY ?p ORDER BY ?j) AS ?k) WHERE {
    ?p a ex:Place ; def:geometry ?g . ?j a ex:Junction ; def:geometry ?h .
    FILTER(geof:sfIntersects(?h, ?g)) } }
  UNION
  { SELECT ?p ?j (1 AS ?k) WHERE { { SELECT ?p ?j (ROW_NUMBER() OVER (PARTITION BY ?p ORDER BY ?d ?j) AS ?r) WHERE {
    ?p a ex:Place ; def:geometry ?g . FILTER(STRSTARTS(STR(?g), "POINT"))
    ?j a ex:Junction ; def:geometry ?h . BIND(geof:distance(?h, ?g, uom:metre) AS ?d) } } FILTER(?r = 1) } }"""


def trips(world: Model, walk: float = 1.3, bike: float = 4.2) -> None:
    """Each ``Commuter``'s trip in *world*, from its ``home`` and ``work`` places: a
    junction drawn uniformly inside each (the nearest to a place given as a point), its
    own ``od`` and ``u``, a ``weight`` of the places' ``commuters`` over the commuters
    drawn, an ``Option`` per mode, and the bike and walk legs, crow-fly x 1.3 at *bike*
    and *walk* m/s (500 m at least).  Car and bus routes are ``reroute``'s.

    ponytail: SPARQL updates run once, the opening state; derivations by ``Model.infer``
    when fastrdf's rules can draw.
    """
    for place, end in (("home", "origin"), ("work", "destination")):
        world.update(
            _PREFIXES
            + f"""INSERT {{ ?c def:{end} ?j }} WHERE {{
  {{ SELECT ?p (COUNT(?j) AS ?n) WHERE {{ {_ENDS} }} GROUP BY ?p }}
  ?c a ex:Commuter ; def:{place} ?p .
  BIND(xsd:integer(FLOOR(RAND() * ?n)) + 1 AS ?k)
  {{ {_ENDS} }}
}}"""
        )
    world.update(
        _PREFIXES
        + """INSERT { ?c def:od ?od ; def:u ?u ; def:weight ?w } WHERE {
  { SELECT (SUM(?m) AS ?total) WHERE { ?p a ex:Place ; def:commuters ?m } }
  { SELECT (COUNT(?x) AS ?n) WHERE { ?x a ex:Commuter } }
  ?c a ex:Commuter .
  BIND(STRAFTER(STR(?c), "#") AS ?od) BIND(RAND() AS ?u) BIND(xsd:double(?total) / ?n AS ?w)
}"""
    )
    world.update(
        _PREFIXES
        + """INSERT { ?o a ex:Option ; def:od ?od ; def:mode ?m ; def:commuter ?c } WHERE {
  ?c a ex:Commuter ; def:od ?od .
  VALUES (?m ?code) { (0e0 "0") (1e0 "1") (2e0 "2") (3e0 "3") }
  BIND(IRI(CONCAT(STR(?c), "_", ?code)) AS ?o)
}"""
    )
    world.update(
        _PREFIXES
        + f"""INSERT {{ ?r a ex:Route ; def:od ?od ; def:option ?o ; def:mode ?m ; def:rank ?m ; def:extra ?t }}
WHERE {{
  ?o a ex:Option ; def:od ?od ; def:mode ?m ; def:commuter ?c .
  VALUES (?m ?speed) {{ (2e0 {float(bike)}e0) (3e0 {float(walk)}e0) }}
  ?c def:origin/def:geometry ?a ; def:destination/def:geometry ?b .
  BIND(geof:distance(?a, ?b, uom:metre) AS ?d)
  BIND(IRI(CONCAT(STR(?o), "_crow")) AS ?r) BIND(1.3e0 * IF(?d < 500e0, 500e0, ?d) / ?speed AS ?t)
}}"""
    )


def reroute(
    world: Model,
    junctions: pl.DataFrame,
    modes: Sequence[str] = ("car", "bus"),
    cost: str = "t0",
    bus_wait: float = 480.0,
    walk: float = 1.3,
) -> int:
    """Each commuter's shortest path by each of *modes* on *world*'s links as they are
    now, mapped into it: the column generation step after an intervention (or
    congestion); a path already known maps to the same route and adds nothing.  A bus
    waits *bus_wait* seconds (half a typical headway); a trip end off the reachable
    network walks to it at *walk* m/s.  Returns how many routes *world* has.
    """
    from skabm import template  # a behaviour module needs templates only here

    ods = world.query(
        _PREFIXES
        + "SELECT ?od ?o ?d WHERE { ?c a ex:Commuter ; def:od ?od ; def:origin ?o ; def:destination ?d }"
    ).select("od", origin=_id("o"), destination=_id("d"))
    ends = junctions.select("id", "x", "y", speed=pl.lit(walk))
    for mode in modes:
        found, via = routes(world, junctions, ends, ods, MODES[mode], cost)
        world.map(
            template.route,
            found.with_columns(
                extra=pl.col("extra") + (bus_wait if mode == "bus" else 0.0),
                option=pl.format("{}_{}", "od", pl.lit(int(MODES[mode]))),
            ).sort("id"),
        )
        world.map(template.via, via.sort("id", "via"))
    return world.query(_PREFIXES + "SELECT (COUNT(?r) AS ?n) WHERE { ?r a ex:Route }")[
        "n"
    ][0]
