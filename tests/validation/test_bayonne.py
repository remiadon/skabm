"""Commuter route and mode choice on the RDFSimulator machinery — the Bayonne page's model, from skabm.behaviour.commuter.

A toy town with the shape of the Bayonne question: West and East joined by a centre
street through an ``Area``, with a slower, narrower bypass around it.

Covered: the GeoSPARQL predicates, park-and-walk access to a closed area, the pivot
holding census shares while anchored, closing by area and by street name, and the
closure itself — forced replanning on day one, re-routing against the edited graph,
the centre emptied of cars, and a mode shift that is partial because the bypass exists.
"""

import polars as pl
import pytest
from fastrdf import IndexingOptions, Model

from skabm import template
from skabm.behaviour import commuter
from skabm.behaviour.commuter import MODES, pedestrianize, routes
from skabm.datasets import make_graph
from skabm.simulation import RDFSimulator
from skabm.sparql import _PREFIXES, EX_NS

# one morning; routes come from routes(), not from a rule
RULES = [
    commuter.route_time,
    commuter.option_sum,
    commuter.option_base,
    commuter.option_share,
    commuter.route_prob,
    commuter.route_cum,
    commuter.route_choice,
    commuter.route_load,
    commuter.link_load,
    commuter.bpr_delay,
    commuter.commuter_state,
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
ZONES = pl.DataFrame(
    {
        "id": ["west", "east", "centre"],
        "x": [-100.0, 4100.0, 2000.0],
        "y": [0.0, 0.0, 50.0],
        "speed": 1.3,
    }
)
ODS = pl.DataFrame(
    {
        "od": ["west_east", "west_centre"],
        "origin": "west",
        "destination": ["east", "centre"],
    }
)
SHARES = {"car": 0.8, "bus": 0.2}
PARAMS = {"peak_factor": 1.5}  # few agents, a real jam


def choice_set(world: Model, cost: str = "t0") -> tuple[pl.DataFrame, pl.DataFrame]:
    """Car and bus routes on the network as the graph says it is now."""
    car, car_via = routes(world, NODES, ZONES, ODS, MODES["car"], cost)
    bus, bus_via = routes(world, NODES, ZONES, ODS, MODES["bus"])
    found = pl.concat([car, bus]).with_columns(
        option=pl.format("{}_{}", "od", pl.col("mode").cast(pl.Int8)),
        time=pl.col("time"),
    )
    return found, pl.concat([car_via, bus_via])


def roads() -> Model:
    """The links and the centre, on a spatially indexed world (GeoSPARQL)."""
    world = Model(indexing_options=IndexingOptions(geo=True))
    world.map(template.link, LINKS)
    areas = pl.DataFrame({"id": ["centre"], "name": ["Centre"], "geometry": [CENTRE]})
    world.map(template.area, areas)
    return world


def town(n: int = 60) -> tuple[Model, pl.DataFrame]:
    world = roads()
    found, via = choice_set(world)
    options = pl.DataFrame(
        [
            (f"{od}_{int(MODES[m])}", od, MODES[m], s)
            for od in ODS["od"]
            for m, s in SHARES.items()
        ],
        schema=["id", "od", "mode", "share0"],
        orient="row",
    )
    # everyone starts on the car route; the first days sort out who takes the bus
    commuters = (
        ODS.select("od")
        .join(found.filter(pl.col("mode") == 0), on="od")
        .select("od", route="id")
        .join(pl.DataFrame({"k": range(n)}), how="cross")
        .select(
            id=pl.format("c_{}_{}", "od", "k"),
            od="od",
            route="route",
            weight=pl.lit(10.0),
        )
    )
    world.map(template.option, options)
    world.map(template.route, found)
    world.map(template.via, via)
    world.map(template.commuter, commuters)
    return world, found


def simulator(n_periods: int, anchor: float = 1.0) -> RDFSimulator:
    return RDFSimulator(
        rules=RULES,
        params={**PARAMS, "anchor": anchor},
        n_periods=n_periods,
    )


def query(model: Model, body: str) -> pl.DataFrame:
    return model.query(_PREFIXES + body)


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
    world.update(pedestrianize(areas=["Square"]))
    inside = query(world, "SELECT ?l WHERE { ?l def:car 0e0 }")["l"]
    assert {ids[iri.rsplit("#", 1)[1].rstrip(">")] for iri in inside} == {
        g for g, hit in cases.items() if hit
    }


def test_a_closed_area_is_reached_on_foot():
    # without the centre street, the centre zone's nearest car node is A or B,
    # 1 km away: the route drives there and walks the rest
    world = roads()
    world.update(pedestrianize(streets=["Rue du Centre"]))
    found, via = routes(world, NODES, ZONES, ODS, MODES["car"])
    to_centre = found.filter(pl.col("od") == "west_centre").row(0, named=True)
    assert to_centre["extra"] == pytest.approx(
        (100 + 1000 + 50 / 1000 * 0) / 1.3, rel=0.01
    )
    assert set(via.filter(pl.col("id") == to_centre["id"])["via"]) == {"WA"}
    # a path found again is the same route: same id, same rank
    assert routes(world, NODES, ZONES, ODS, MODES["car"])[0].equals(found)


def test_census_shares_hold_while_anchored():
    world, _ = town()
    sim = simulator(n_periods=12).fit(world)
    shares = query(
        sim.model_,
        "SELECT ?q ?p WHERE { ?o a ex:Option ; def:share0 ?q ; def:share ?p }",
    )
    assert shares["p"].to_list() == pytest.approx(shares["q"].to_list())
    # and the agents drift to them: all started by car
    row = query(
        sim.model_, "SELECT (AVG(?b) AS ?bus) WHERE { ?c a ex:Commuter ; def:bus ?b }"
    )
    assert 0.05 < row["bus"][0] < 0.3


def series(frames) -> pl.DataFrame:
    """Kilometres driven in the areas, and the commuters' car share and trip time, per
    tick: links and routes carry a car flag and a time too."""
    commuter = pl.col("class") == "Commuter"
    return (
        pl.concat(frames)
        .group_by("t", maintain_order=True)
        .agg(
            vkt=pl.col("vkt").sum(),
            car=pl.col("car").filter(commuter).mean(),
            time=pl.col("time").filter(commuter).mean(),
        )
    )


def test_closing_the_centre():
    world, _ = town()
    sim = simulator(n_periods=15)
    base = series(sim.fit_iter(world))
    assert base["vkt"][-1] > 0  # cars cross the centre today

    # the policy, by area — and the same four links by street name
    sim.model_.update(pedestrianize(areas=["Centre"]))
    closed = query(sim.model_, "SELECT ?l WHERE { ?l a ex:Link ; def:car 0e0 }")[
        "l"
    ].str.extract(r"#(\w+)>")
    assert set(closed) == {"AC", "CA", "CB", "BC"}
    by_street, _ = town()
    RDFSimulator(
        rules=RULES,
        params=PARAMS,
        n_periods=0,
    ).fit(by_street)
    by_street.update(pedestrianize(streets=["Rue du Centre"]))
    assert set(
        query(by_street, "SELECT ?l WHERE { ?l a ex:Link ; def:car 0e0 }")[
            "l"
        ].str.extract(r"#(\w+)>")
    ) == set(closed)

    # new routes against the graph as edited, on today's congested times
    found, via = choice_set(sim.model_, cost="time")
    sim.model_.map(template.route, found)
    sim.model_.map(template.via, via)

    sim.set_params(warm_start=True, n_periods=10, params={**PARAMS, "anchor": 0.0})
    after = series(sim.fit_iter())

    # day one: nobody drives a closed street, nobody lost or doubled
    first = query(
        sim.model_,
        "SELECT (COUNT(?c) AS ?n) WHERE { ?c a ex:Commuter ; def:route ?r . ?r def:open 0e0 }",
    )
    assert first["n"][0] == 0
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
    """``trips`` draws each end inside its place (the nearest junction to a place given as
    a point); ``option_census`` and ``option_share0`` give each option its home-work pair's
    mode share as drawn, none to a walk out of reach."""
    deg = (
        1 / 111_320
    )  # metres to degrees of longitude at the equator, where the toy sits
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
"""
    world = make_graph(facts, {"Commuter": 40})
    world.map(
        template.junction,
        NODES.with_columns(
            geometry=pl.format("POINT({} {})", pl.col("x") * deg, pl.col("y") * deg)
        ),
    )
    commuter.trips(world)
    ends = query(
        world,
        "SELECT ?w ?o ?d ?u ?weight WHERE { ?c a ex:Commuter ; def:work ?w ; def:origin ?o ; def:destination ?d ; def:u ?u ; def:weight ?weight }",
    )
    assert (
        ends.height == 40 and ends["weight"].to_list() == [2.0] * 40
    )  # 80 commuters, 40 drawn
    assert set(ends["o"].str.extract(r"#(\w+)>$")) <= {"W", "A"}  # inside west
    east = ends.filter(pl.col("w") == f"<{EX_NS}east>")["d"].str.extract(r"#(\w+)>$")
    assert set(east) == {"E"}  # the junction nearest east's point
    # west to east is 3 km at least: out of a 2 km walk's reach
    sim = RDFSimulator(
        rules=[commuter.option_census, commuter.option_share0],
        params={"walk_reach": 2000.0},
        n_periods=1,
    )
    shares = query(
        sim.fit(world).model_,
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
