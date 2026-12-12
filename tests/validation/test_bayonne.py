"""Commuter route and mode choice on the RDFSimulator machinery — the Bayonne page's model, from skabm.behaviour.commuter.

A toy town with the shape of the Bayonne question: West and East joined by a centre
street through an ``Area``, with a slower, narrower bypass around it.

Covered: the GeoSPARQL predicates, a closed street walked by a drive that ends beyond it,
the pivot holding census shares while anchored, closing by area and by street name (a
fact the links' ``drive`` is derived from), and the closure itself — every path derived
again from the edited graph on day one, the centre emptied of cars, and a mode shift that
is partial because the bypass exists.
"""

import polars as pl
import pytest
from fastrdf import IndexingOptions, Model

from skabm import template
from skabm.behaviour import commuter
from skabm.behaviour.commuter import MODES
from skabm.datasets import make_graph
from skabm.simulation import RDFSimulator
from skabm.sparql import _PREFIXES, EX_NS

# one morning: what drivers believe, the base kept, the draw, the choice; the rest derived
RULES = [
    commuter.link_perceived,
    commuter.option_base,
    commuter.commuter_draw,
    commuter.route_choice,
    commuter.link_drive,
    commuter.link_cost,
    commuter.car_path,
    commuter.bus_path,
    commuter.route_extra,
    commuter.route_time,
    commuter.option_census,
    commuter.option_share0,
    commuter.option_sum,
    commuter.option_share,
    commuter.route_prob,
    commuter.route_cum,
    commuter.route_load,
    commuter.link_load,
    commuter.bpr_delay,
    commuter.area_traffic,
]

#        W ---- A ====== C ====== B ---- E        centre street, 50 km/h
#                \     [Area]    /
#                 D ----------- F                 bypass; D-F is 30 km/h, one lane
NODES = pl.DataFrame(
    {
        "id": ["W", "A", "C", "B", "E", "D", "F"],
        "x": [0.0, 1000.0, 2000.0, 3000.0, 4000.0, 1300.0, 2700.0],
        "y": [0.0, 0.0, 0.0, 0.0, 0.0, -1000.0, -1000.0],
    }
)
ROADS = [  # src, dst, metres, km/h, veh/h, car, busway, name
    ("W", "A", 1000, 50, 2000, 1, 0, "Avenue Ouest"),
    ("A", "C", 1000, 50, 900, 1, 0, "Rue du Centre"),
    ("C", "B", 1000, 50, 900, 1, 0, "Rue du Centre"),
    ("B", "E", 1000, 50, 2000, 1, 0, "Avenue Est"),
    ("A", "D", 1044, 70, 1500, 1, 0, "Boulevard Sud"),
    ("D", "F", 1400, 30, 600, 1, 0, "Boulevard Sud"),
    ("F", "B", 1044, 70, 1500, 1, 0, "Boulevard Sud"),
]
XY = dict(zip(NODES["id"], NODES.select("x", "y").rows()))
LINKS = pl.DataFrame(
    [
        (
            f"{a}{b}",
            a,
            b,
            float(m),
            m / (kmh / 3.6),
            float(cap),
            float(car),
            float(bw),
            name,
            f"LINESTRING({XY[a][0]} {XY[a][1]}, {XY[b][0]} {XY[b][1]})",
        )
        for a0, b0, m, kmh, cap, car, bw, name in ROADS
        for a, b in ((a0, b0), (b0, a0))
    ],
    schema=[
        "id",
        "src",
        "dst",
        "length",
        "t0",
        "capacity",
        "car",
        "busway",
        "name",
        "geometry",
    ],
    orient="row",
)
CENTRE = "POLYGON((1500 -300, 2500 -300, 2500 300, 1500 300, 1500 -300))"
DEG = 1 / 111_320  # metres to degrees at the equator, where the toy sits: for distances
JUNCTIONS = NODES.with_columns(
    geometry=pl.format("POINT({} {})", pl.col("x") * DEG, pl.col("y") * DEG)
)
SHARES = {"car": 0.8, "bus": 0.2}  # the census's, on both trips
PARAMS = {"peak_factor": 1.5}  # few agents, a real jam


def roads() -> Model:
    """The links, their junctions and the centre, on a spatially indexed world (GeoSPARQL)."""
    world = Model(indexing_options=IndexingOptions(geo=True))
    world.map(template.link, LINKS)
    world.map(template.junction, JUNCTIONS)
    areas = pl.DataFrame({"id": ["centre"], "name": ["Centre"], "geometry": [CENTRE]})
    world.map(template.area, areas)
    return world


def town(n: int = 60) -> Model:
    """*n* commuters from West to East and *n* from West to the centre, on the census's
    modes; their options and routes are the simulator's."""
    cars = int(SHARES["car"] * n)
    commuters = pl.DataFrame(
        [
            (
                f"c_{work}_{k}",
                "west",
                work,
                "W",
                end,
                MODES["car" if k < cars else "bus"],
            )
            for work, end in (("east", "E"), ("centre", "C"))
            for k in range(n)
        ],
        schema=["id", "home", "work", "origin", "destination", "mode"],
        orient="row",
    ).with_columns(weight=pl.lit(10.0))
    world = roads()
    world.map(template.commuter, commuters)
    return world


def simulator(n_periods: int, anchor: float = 1.0) -> RDFSimulator:
    return RDFSimulator(
        rules=RULES,
        params={**PARAMS, "anchor": anchor},
        n_periods=n_periods,
    )


def query(model: Model, body: str) -> pl.DataFrame:
    return model.query(_PREFIXES + body)


def close(world: Model, areas=(), streets=()) -> Model:
    """A closure as facts: ``closed`` on the areas and the streets, then the links'
    ``drive`` derived from them."""
    if areas:
        world.update(
            _PREFIXES
            + "INSERT { ?a def:closed 1e0 } WHERE { ?a a ex:Area ; def:name ?n . VALUES ?n { "
            + " ".join(f'"{a}"' for a in areas)
            + " } }"
        )
    if streets:
        world.map(
            template.link,
            LINKS.filter(pl.col("name").is_in(streets)).with_columns(closed=1.0),
        )
    RDFSimulator(rules=[commuter.link_drive], n_periods=0).fit(world)
    return world


def closed(world: Model) -> set:
    return set(
        query(world, "SELECT ?l WHERE { ?l a ex:Link ; def:drive 0e0 }")[
            "l"
        ].str.extract(r"#(\w+)>")
    )


def test_closing_an_area_closes_the_links_it_intersects():
    square = "POLYGON((0 0, 10 0, 10 10, 0 10, 0 0))"
    cases = {
        "POINT(5 5)": True,
        "POINT(15 5)": False,
        "LINESTRING(1 1, 2 2, 3 1)": True,
        "LINESTRING(5 5, 15 5)": True,  # leaves the square
        "LINESTRING(-5 5, 15 5)": True,  # both ends out, crosses through
        "LINESTRING(11 11, 20 20)": False,
    }
    ids = {f"l{i}": g for i, g in enumerate(cases)}
    links = pl.DataFrame({"id": list(ids), "geometry": list(cases)}).with_columns(
        src=pl.lit("a"),
        dst=pl.lit("b"),
        length=1.0,
        t0=1.0,
        capacity=1.0,
        car=1.0,
        busway=0.0,
    )
    world = Model(indexing_options=IndexingOptions(geo=True))
    world.map(template.link, links)
    world.map(
        template.area,
        pl.DataFrame({"id": ["sq"], "name": ["Square"], "geometry": [square]}),
    )
    close(world, areas=["Square"])
    assert {ids[link] for link in closed(world)} == {
        g for g, hit in cases.items() if hit
    }


def test_a_closed_street_is_walked_and_a_through_drive_goes_around():
    # without the centre street, the drive to C parks at A and walks the last kilometre;
    # the drive to E takes the bypass
    sim = simulator(n_periods=1).fit(close(town(), streets=["Rue du Centre"]))
    paths = query(
        sim.model_,
        "SELECT ?d ?l WHERE { ?r a ex:Route ; def:mode 0e0 ; def:commuter/def:destination ?d ; def:via ?l }",
    ).with_columns(pl.col("d", "l").str.extract(r"#(\w+)>$"))
    via = {d: set(paths.filter(pl.col("d") == d)["l"]) for d in ("C", "E")}
    assert via == {"C": {"WA", "AC"}, "E": {"WA", "AD", "DF", "FB", "BE"}}
    times = query(
        sim.model_,
        "SELECT ?l ?t WHERE { VALUES ?l { ex:WA } ?l def:time ?t } ",
    )["t"][0]
    to_centre = query(
        sim.model_,
        "SELECT DISTINCT ?t WHERE { ?r a ex:Route ; def:mode 0e0 ; def:time ?t ; def:commuter/def:destination ex:C }",
    )["t"].to_list()
    walk = 1000 / commuter.PARAMETERS[commuter.walk_speed]
    assert to_centre == pytest.approx([times + walk])
    # no car is counted on a street walked
    flow = query(sim.model_, "SELECT ?f WHERE { ex:AC def:flow ?f }")["f"][0]
    assert flow == 0


def test_census_shares_hold_while_anchored():
    sim = simulator(n_periods=12).fit(town())
    shares = query(
        sim.model_,
        "SELECT ?q ?p WHERE { ?o a ex:Option ; def:share0 ?q ; def:share ?p }",
    )
    assert shares["p"].to_list() == pytest.approx(shares["q"].to_list())
    assert set(shares["q"].round(6)) == {0.0, 0.2, 0.8}  # car, bus; bike and walk none
    # and the agents take them: none had a route
    row = query(
        sim.model_,
        "SELECT (AVG(IF(?m = 1e0, 1e0, 0e0)) AS ?bus) WHERE { ?c a ex:Commuter ; def:route/def:mode ?m }",
    )
    assert 0.05 < row["bus"][0] < 0.3


def series(frames) -> pl.DataFrame:
    """Kilometres driven in the areas, and the commuters' car share and trip time, per
    tick: the share their routes' choice probabilities give, the time their loads give.
    The share drawn is ±0.04 a day among 120 commuters, as large as a closure's effect."""
    route = pl.col("class") == "Route"
    load, prob = (
        pl.when(route).then(pl.col("load")),
        pl.when(route).then(pl.col("prob")),
    )
    return (
        pl.concat(frames)
        .group_by("t", maintain_order=True)
        .agg(
            vkt=pl.col("vkt").sum(),
            car=(prob * (pl.col("mode") == 0)).sum() / prob.sum(),
            time=(load * pl.col("time")).sum() / load.sum(),
        )
    )


def test_closing_the_centre():
    sim = simulator(n_periods=15)
    base = series(sim.fit_iter(town()))
    assert base["vkt"][-1] > 0  # cars cross the centre today

    # the policy, by area — and the same four links by street name
    close(sim.model_, areas=["Centre"])
    assert closed(sim.model_) == {"AC", "CA", "CB", "BC"}
    assert closed(close(town(), streets=["Rue du Centre"])) == closed(sim.model_)

    sim.set_params(warm_start=True, n_periods=10, params={**PARAMS, "anchor": 0.0})
    after = series(sim.fit_iter())

    # day one: no car in the centre, nobody lost or doubled
    assert after["vkt"][0] == 0
    routes_per_commuter = query(
        sim.model_,
        "SELECT ?c (COUNT(?r) AS ?n) WHERE { ?c a ex:Commuter ; def:route ?r } GROUP BY ?c",
    )
    assert routes_per_commuter.height == 120 and set(routes_per_commuter["n"]) == {1}

    # some drivers moved to the bus, most found the bypass; everyone's trip got longer
    car_before, car_after = (
        base["car"][-1],
        after["car"][-1],
    )
    assert 0.4 < car_after < car_before
    assert after["time"][-1] > base["time"][-1]


def test_a_trip_runs_between_its_places_on_its_pair_census_shares():
    """``make_graph`` draws each end inside its place (``fact:within``: the nearest
    junction to a place given as a point); ``commuter_weight`` gives each commuter the
    places' commuters over those drawn, ``option_census`` and ``option_share0`` each of its
    options (minted, one per mode) its home-work pair's mode share as drawn, none to a walk
    out of reach."""
    deg = DEG
    west = f"POLYGON(({-200 * deg} -0.001, {1200 * deg} -0.001, {1200 * deg} 0.001, {-200 * deg} 0.001, {-200 * deg} -0.001))"
    facts = f"""@prefix fact: <http://example.net/skabm/fact#> . @prefix def: <urn:fastrdf_default:> .
@prefix ex: <http://example.net/skabm#> . @prefix geo: <http://www.opengis.net/ont/geosparql#> .
ex:west a ex:Place ; def:commuters 80.0 ; def:geometry "{west}"^^geo:wktLiteral .
ex:east a ex:Place ; def:commuters 0.0 ; def:geometry "POINT({4100 * deg} 0)"^^geo:wktLiteral .
fact:home a fact:Share ; fact:among ex:Commuter ; fact:of def:home ; fact:value "west" ; fact:target 1.0 .
fact:work a fact:Share ; fact:among ex:Commuter ; fact:of def:work ;
    fact:at [ fact:value "west" ; fact:target 0.5 ] , [ fact:value "east" ; fact:target 0.5 ] .
fact:mode a fact:Share ; fact:among ex:Commuter ; fact:of def:mode ; fact:by def:work ;
    fact:at [ fact:equals "west" ; fact:value 0.0 ; fact:target 0.5 ] , [ fact:equals "west" ; fact:value 3.0 ; fact:target 0.5 ] ,
            [ fact:equals "east" ; fact:value 0.0 ; fact:target 0.5 ] , [ fact:equals "east" ; fact:value 3.0 ; fact:target 0.5 ] .
fact:origin a fact:Link ; fact:among ex:Commuter ; fact:of def:origin ; fact:within def:home .
fact:destination a fact:Link ; fact:among ex:Commuter ; fact:of def:destination ; fact:within def:work .
"""
    world = Model()
    world.map(template.junction, JUNCTIONS)
    make_graph(facts, {"Commuter": 40}, world=world)
    sim = RDFSimulator(
        rules=[
            commuter.commuter_weight,
            commuter.option_census,
            commuter.option_share0,
        ],
        params={"walk_reach": 2000.0},
        n_periods=1,
    ).fit(world)
    ends = query(
        world,
        "SELECT ?w ?o ?d ?weight WHERE { ?c a ex:Commuter ; def:work ?w ; def:origin ?o ; def:destination ?d ; def:weight ?weight }",
    )
    assert (
        ends.height == 40 and ends["weight"].to_list() == [2.0] * 40
    )  # 80 commuters, 40 drawn
    assert set(ends["o"].str.extract(r"#(\w+)>$")) <= {"W", "A"}  # inside west
    east = ends.filter(pl.col("w") == f"<{EX_NS}east>")["d"].str.extract(r"#(\w+)>$")
    assert set(east) == {"E"}  # the junction nearest east's point
    # west to east is 3 km at least: out of a 2 km walk's reach
    shares = query(
        sim.model_,
        "SELECT ?w ?m (AVG(?s) AS ?s) WHERE { ?o a ex:Option ; def:mode ?m ; def:share0 ?s ; def:commuter/def:work ?w } GROUP BY ?w ?m",
    )
    share = {(w.rsplit("#", 1)[1][:-1], m): s for w, m, s in shares.iter_rows()}
    assert share == pytest.approx(
        {
            ("west", 0.0): 0.5,
            ("west", 3.0): 0.5,
            ("west", 1.0): 0.0,
            ("west", 2.0): 0.0,
            ("east", 0.0): 1.0,
            ("east", 3.0): 0.0,
            ("east", 1.0): 0.0,
            ("east", 2.0): 0.0,
        }
    )
