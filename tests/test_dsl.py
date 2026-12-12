"""``skabm.dsl`` — one rule, two backends.

Engine tests: they pin that the SPARQL and JAX compilations of the same rule compute
the same thing, that the JAX one differentiates, and that a rule is checked against
the templates when it is compiled.  The labour market is the workload because it is
all per-agent arithmetic plus sums over a network; what the model itself must
reproduce is ``tests/validation/test_del_riochanona.py``'s.
"""

import jax
import numpy as np
import polars as pl
import pytest
import sympy as sp
from fastrdf import Model
from sympy.stats import Exponential, Normal, Uniform
from validation.test_del_riochanona import (
    NEVER,
    RULES,
    clock,
    market,
    occupations,
    ring,
)

from skabm import template
from skabm.behaviour import commuter, labour_market, person, trader
from skabm.dsl import (
    Agents,
    DSLError,
    arrays,
    coalesce,
    intersects,
    jax_tick,
    lag,
    mean,
    node,
    pick,
    sparql,
    sum_over,
    sum_where,
    total,
)
from skabm.space import moore_neighbors
from skabm.sparql import _PREFIXES

jax.config.update("jax_enable_x64", True)

Occupation, Edge, Firm = Agents("Occupation"), Agents("Edge"), Agents("Firm")
N, TICKS = 8, 25
CALM = {
    **{str(k): v for k, v in labour_market.PARAMETERS.items()},
    "shock_start": NEVER,
}


def labour_state():
    occ = occupations(
        pl.DataFrame({"id": [f"occ_{i}" for i in range(N)], "employment": [1e3] * N})
    )
    frames = {"Occupation": occ, "Edge": ring(N), "Clock": clock()}
    return occ, arrays(frames, RULES)


def test_sparql_and_jax_agree_on_the_labour_market():
    sim, graph = market(n=N, n_periods=TICKS)
    *_, last = sim.fit_iter(graph)
    sparql = (
        last.filter(pl.col("employment").is_not_null())
        .with_columns(id=pl.col("agent").str.extract(r"#(.*)>$"))
        .sort("id")
    )

    occ, state = labour_state()
    tick = jax.jit(jax_tick(RULES))
    for _ in range(TICKS):
        state = tick(state, CALM)

    order = np.argsort(occ["id"].to_numpy())
    for field in ("employment", "unemployment", "vacancies", "ltu", "applications"):
        got = np.asarray(state["Occupation"][field])[order]
        assert got == pytest.approx(sparql[field].to_numpy(), rel=1e-12), field


def test_a_gradient_flows_through_the_whole_run():
    """d(unemployment after 25 ticks)/d(gamma), through ``lax.scan``, as a finite
    difference of the same run would have it."""
    _, start = labour_state()
    tick = jax_tick(RULES)

    def unemployed(gamma):
        params = {**CALM, "gamma": gamma}
        state, _ = jax.lax.scan(
            lambda s, _: (tick(s, params), None), start, None, length=TICKS
        )
        return state["Occupation"]["unemployment"].sum()

    h = 1e-6
    numeric = (unemployed(0.16 + h) - unemployed(0.16 - h)) / (2 * h)
    assert jax.grad(unemployed)(0.16) == pytest.approx(numeric, rel=1e-6)


def test_rules_are_checked_when_compiled():
    with pytest.raises(AttributeError, match="did you mean 'employment'"):
        _ = Occupation.employmnet
    with pytest.raises(AttributeError, match="did you mean 'vacancies'"):
        _ = Edge.dst.vacancie
    with pytest.raises(DSLError, match="reach it by a link"):
        sparql({Edge.flow: Occupation.vacancies})  # whose vacancies? the edge has none
    with pytest.raises(DSLError, match="belongs to Edge"):
        sparql(
            {Occupation.vacancies: Edge.src.unemployment}
        )  # an edge's link, not ours
    with pytest.raises(DSLError, match="points to Occupation"):
        sparql({Firm.output: sum_over(Edge.dst, Edge.flow)})
    with pytest.raises(DSLError, match="one class"):
        sparql({Occupation.vacancies: 0, Edge.flow: 0})
    with pytest.raises(DSLError, match="exactly one class"):
        sparql({Occupation.vacancies: total(Occupation.vacancies * Edge.weight)})
    with pytest.raises(DSLError, match="own agents"):
        sparql({Occupation.vacancies: sum_over(Edge.dst, lag(Edge.flow))})
    with pytest.raises(DSLError, match="named node"):
        sparql({node("one", "vacancies"): sum_over(Edge.dst, Edge.flow)})
    with pytest.raises(DSLError, match="True"):
        sparql({Firm.output: sp.Piecewise((1, Firm.price > 1))})
    with pytest.raises(DSLError, match="no SPARQL form"):
        sparql({Firm.output: sp.sin(Firm.price)})
    with pytest.raises(DSLError, match="only Normal and Uniform"):
        sparql({Firm.output: Exponential("x", 1)})
    # a path reads two links on; a sum runs over one
    Commuter = Agents("Commuter")
    walked = sparql({Commuter.u: Commuter.route.option.share})
    assert "def:route" in walked and "def:option" in walked
    with pytest.raises(DSLError, match="one link"):
        sparql({Agents("Option").s: sum_over(Commuter.route.option, 1)})
    Route, Cell = Agents("Route"), Agents("Cell")
    # another class's field, read through the one link that reaches it
    Option, Person, Cell = Agents("Option"), Agents("Person"), Agents("Cell")
    assert sparql({Route.prob: Option.share}) == sparql(
        {Route.prob: Route.option.share}
    )
    near = Person.location.neighbor
    assert sparql({Person.rank: sum_over(Cell.neighbor, Cell.draw)}) == sparql(
        {Person.rank: sum_over(near, near.draw)}
    )
    # a far agent's field may be named bare inside a sum over the agent's own link
    far = sparql({Route.time: sum_over(Route.via, Agents("Link").t0)})
    assert far == sparql({Route.time: sum_over(Route.via, Route.via.t0)})
    with pytest.raises(DSLError, match="use sum_over"):
        sparql({Route.time: Route.via.t0})  # which of its links?
    with pytest.raises(DSLError, match="not for its own class"):
        sparql({Cell.rank: pick(Cell, Cell.draw > 0, Cell.draw)})


def test_a_sum_in_a_condition_stays_a_sum():
    """SymPy folds a Piecewise out of a function in a condition, as if it read one
    value: each neighbour's strategy would be tested at the trader itself."""
    Trader = Agents("Trader")
    fund = sp.Piecewise((1, sp.Eq(Trader.neighbor.strategy, 0)), (0, True))
    crowd = sp.Piecewise((1, sum_over(Trader.neighbor, fund) > 3), (0, True))
    traders = trader.lattice(4, seed=0)
    around = moore_neighbors(traders, torus=True)
    world = Model()
    world.map(template.trader, traders)
    world.map(template.links("neighbor"), around)
    world.update(sparql({Trader.demand: crowd}))
    got = world.query(_PREFIXES + "SELECT ?t ?d WHERE { ?t def:demand ?d }")
    want = (
        around.with_columns(
            s=pl.col("neighbor").replace_strict(traders["id"], traders["strategy"])
        )
        .group_by("id")
        .agg(d=((pl.col("s") == 0).sum() > 3).cast(pl.Float64))
    )
    assert set(want["d"]) == {0.0, 1.0}
    assert dict(zip(got["t"].str.extract(r"#(.*)>$"), got["d"])) == dict(
        zip(want["id"], want["d"])
    )
    # every graph function keeps its own Piecewise
    inner = sp.Piecewise((Firm.price, Firm.price > 1), (0, True))
    for f in (mean(inner), total(inner), lag(inner), coalesce(inner, 0)):
        assert sp.Piecewise((1, f > 1), (0, True)).args[0].cond == (f > 1)


def test_jax_refuses_what_it_cannot_shape():
    with pytest.raises(DSLError, match="no JAX form"):
        jax_tick([person.relocate])  # pick has no fixed-shape form yet
    with pytest.raises(DSLError, match="no JAX form"):
        jax_tick(
            [commuter.area_traffic]
        )  # a sum over the links meeting a GeoSPARQL test


def test_sum_where_filters_the_other_class_on_a_test_reading_both():
    Link, Area = Agents("Link"), Agents("Area")
    near = intersects(Link.geometry, Area.geometry)
    text = sparql({Area.vkt: sum_where(Link, near, Link.flow)})
    assert "FILTER(geof:sfIntersects(?w1__geometry, ?this__geometry))" in text
    assert "GROUP BY ?this" in text
    with pytest.raises(DSLError, match="not its own class"):
        sparql({Area.vkt: sum_where(Area, near, Area.vkt)})


def test_a_draw_is_bound_once_however_often_it_is_read():
    """Two fields written from one draw get the same number, in both backends."""
    eps = Normal("eps", 0, sp.Symbol("sigma"))
    rule = {Firm.output: eps, Firm.price: eps}
    assert sparql(rule, {"sigma": 1.0}).count("RAND()") == 2  # Box–Muller's two
    share = {Firm.margin: Uniform("u", 0.2, 0.4)}
    assert sparql(share).count("RAND()") == 1

    n = 4000
    world = Model()
    world.map(
        template.firm,
        pl.DataFrame(
            {
                "id": [f"f{i}" for i in range(n)],
                "alpha": [1.0] * n,
                "margin": [0.1] * n,
                "size": [1.0] * n,
            }
        ),
    )
    world.update(sparql(rule, {"sigma": 1.0}))
    rows = world.query(
        _PREFIXES + "SELECT ?y ?p WHERE { ?f def:output ?y ; def:price ?p }"
    )
    assert (rows["y"] == rows["p"]).all()
    # a standard normal: mean 0 and sd 1, to well within 5 standard errors
    assert abs(rows["y"].mean()) < 5 / n**0.5
    assert abs(rows["y"].std() - 1) < 5 / (2 * n) ** 0.5

    state = {"Firm": {"alpha": jax.numpy.ones(3)}}
    with pytest.raises(ValueError, match="key"):
        jax_tick([rule])(state)
    with pytest.raises(KeyError, match="needs parameter 'sigma'"):
        jax_tick([{Firm.output: Firm.alpha * sp.Symbol("sigma")}])(state)
    drawn = jax_tick([rule])(state, {"sigma": 1.0}, key=jax.random.key(0))["Firm"]
    assert (drawn["output"] == drawn["price"]).all()
    assert len(set(np.asarray(drawn["output"]).tolist())) == 3  # one draw per agent
    margin = jax_tick([share])(state, key=jax.random.key(1))["Firm"]["margin"]
    assert ((margin >= 0.2) & (margin <= 0.4)).all()


def test_every_node_prints_the_same_value_in_both_backends():
    """The printers, node by node, checked against each other on three firms."""
    x, y = Firm.output, Firm.price
    rule = {
        Firm.liquidity: sp.sqrt(x) + y**3 - 1 / x + sp.pi,
        Firm.profit: sp.Abs(y - x) + sp.log(x) * sp.exp(-y),
        Firm.dividend: sp.Piecewise(
            # a Not of one comparison folds away; of a conjunction it stays a Not
            (x, sp.Or(x > 2, sp.Not((y < 1) & (x < 3)))),
            (y, sp.Eq(x, y)),
            (0, True),
        ),
        Firm.delta: sp.Max(x, y, 1.5) - sp.Min(x, 2 * y),
        Firm.tech_share: x / mean(Firm.output) + lag(x),
        Firm.w_bar: sp.Piecewise((1, sp.ITE(x > 2, y > 1, y < 1)), (0, True)),
    }
    firms = pl.DataFrame(
        {
            "id": ["a", "b", "c"],
            "output": [0.5, 2.0, 3.0],
            "price": [0.8, 2.0, 1.2],
            "alpha": [1.0] * 3,
            "margin": [0.1] * 3,
            "size": [1.0] * 3,
        }
    )
    world = Model()
    world.map(template.firm, firms)
    world.update(sparql(rule, {}))
    written = [str(field).split(".")[1] for field in rule]
    graph = world.query(
        _PREFIXES
        + f"SELECT ?f {' '.join(f'?{f}' for f in written)} WHERE {{ "
        + " ".join(f"?f def:{f} ?{f} ." for f in written)
        + " } ORDER BY ?f"
    )
    lowered = jax_tick([rule])(arrays({"Firm": firms}, [rule]))["Firm"]
    for field in written:
        assert np.asarray(lowered[field]) == pytest.approx(
            graph[field].to_numpy(), rel=1e-12
        ), field


def test_the_poledna_quarter_runs_in_jax_too(poledna_params):
    """Poledna's quarter and SAC learners, stepped in JAX from the same frames,
    lands where the SPARQL simulator does."""
    from test_simulation import CENTRAL_BANK, FIRMS, HOUSEHOLDS, OVERRIDES, economy
    from worlds import POLEDNA

    from skabm.behaviour.household import opening_balance
    from skabm.behaviour.learning import sac
    from skabm.simulation import RDFSimulator

    params, ticks = {**poledna_params, **OVERRIDES}, 6
    sim = RDFSimulator(POLEDNA, params=params, n_periods=ticks)
    *_, last = sim.fit_iter(
        economy(Firm=FIRMS, Household=HOUSEHOLDS, CentralBank=CENTRAL_BANK)
    )
    sparql = last.with_columns(id=pl.col("agent").str.extract(r"#(.*)>$"))

    frames = {"Firm": FIRMS, "Household": HOUSEHOLDS, "CentralBank": CENTRAL_BANK}
    learners = [sac(*signal) for signal in sorted(sim._consumed)]
    state = arrays(frames, [*opening_balance, *POLEDNA, *learners])
    state = jax_tick(opening_balance)(state, params)  # the same opening as SPARQL's
    key = jax.random.key(0)  # the draws are there, scaled by a zero sigma
    learn, quarter = jax_tick(learners), jax_tick(POLEDNA)
    state = learn(state, params)  # the opening state is observed, as in SPARQL
    for _ in range(ticks):
        state = learn(quarter(state, params, key), params)

    for klass, fields in {
        "Firm": ("output", "price", "profit", "liquidity"),
        "Household": ("income", "wealth"),
        "CentralBank": ("policy_rate", "prev_output"),
    }.items():
        ids = frames[klass]["id"].to_list()
        agents = sparql.filter(pl.col("id").is_in(ids)).sort("id")
        order = np.argsort(frames[klass]["id"].to_numpy())
        for field in fields:
            got = np.asarray(state[klass][field])[order]
            assert got == pytest.approx(agents[field].to_numpy(), rel=1e-9), field


def test_reverse_mode_differentiates_through_missing_links(poledna_params):
    """``jax.grad`` of Poledna's quarter agrees with ``jax.jacfwd``, finite, though
    links are missing (no employer, no firm owned) and the SAC learners divide by zero
    in a branch they do not take: 0 times NaN would be NaN."""
    from test_simulation import CENTRAL_BANK, FIRMS, HOUSEHOLDS, OVERRIDES
    from worlds import POLEDNA

    from skabm.behaviour.household import opening_balance
    from skabm.behaviour.learning import consumed, sac

    frames = {"Firm": FIRMS, "Household": HOUSEHOLDS, "CentralBank": CENTRAL_BANK}
    learners = [sac(*signal) for signal in sorted(consumed(POLEDNA))]
    opening = arrays(frames, [*opening_balance, *POLEDNA, *learners])
    open_books, learn = jax_tick(opening_balance), jax_tick(learners)
    quarter = jax_tick(POLEDNA)
    free = ("dividend_ratio", "benefit_replacement")

    def wealth(theta):
        params = {**poledna_params, **OVERRIDES, **dict(zip(free, theta))}
        state = learn(open_books(opening, params), params)
        for tick in range(4):
            state = learn(quarter(state, params, jax.random.key(tick)), params)
        return state["Household"]["wealth"].sum()

    theta = jax.numpy.array([OVERRIDES[f] for f in free])
    reverse, forward = jax.grad(wealth)(theta), jax.jacfwd(wealth)(theta)
    assert np.isfinite(reverse).all() and (reverse != 0).all()
    assert np.asarray(reverse) == pytest.approx(np.asarray(forward), rel=1e-9)

    # a field the data gives some agents only: the others' NaN enters no arithmetic
    firms = pl.DataFrame({"id": ["a", "b"], "price": [2.0, None], "alpha": [1.0] * 2})
    rule = {Firm.output: coalesce(Firm.price * sp.Symbol("theta"), Firm.alpha)}
    state, tick = arrays({"Firm": firms}, [rule]), jax_tick([rule])
    output = jax.grad(
        lambda theta: tick(state, {"theta": theta})["Firm"]["output"].sum()
    )
    assert output(3.0) == 2.0


def test_osm_links_cuts_ways_at_intersections_keeps_oneways_one_way_and_drops_dead_ends():
    from skabm.space import osm_links

    node = lambda i, lon: {"type": "node", "id": i, "lon": lon, "lat": 0.0}
    elements = [node(i, i / 1000) for i in range(1, 6)] + [
        {
            "type": "way",
            "id": 10,
            "nodes": [1, 2, 3],
            "tags": {"highway": "residential"},
        },
        {
            "type": "way",
            "id": 11,
            "nodes": [2, 4],
            "tags": {"highway": "primary", "oneway": "yes", "lanes": "2"},
        },
        {
            "type": "way",
            "id": 12,
            "nodes": [3, 4],
            "tags": {"highway": "service"},
        },  # a driveway: no link
        {"type": "way", "id": 13, "nodes": [4, 1], "tags": {"highway": "residential"}},
        {
            "type": "way",
            "id": 14,
            "nodes": [3, 5],
            "tags": {"highway": "primary", "oneway": "yes"},
        },  # into a dead end, no way back: off the network
    ]
    links, junctions = osm_links(elements)
    pairs = set(links.select("src", "dst").iter_rows())
    assert pairs == {
        ("1", "2"),
        ("2", "1"),
        ("2", "3"),
        ("3", "2"),
        ("2", "4"),
        ("4", "1"),
        ("1", "4"),
    }
    primary = links.filter(pl.col("src") == "2", pl.col("dst") == "4").row(
        0, named=True
    )
    assert primary["capacity"] == 2 * 1500 and primary["t0"] == pytest.approx(
        primary["length"] / (50 / 3.6)
    )
    assert sorted(junctions["id"]) == ["1", "2", "3", "4"]
    # metres around the nodes' centre, node 3's longitude
    assert junctions.filter(pl.col("id") == "3")["x"][0] == pytest.approx(0, abs=1e-6)
