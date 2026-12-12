"""RDFSimulator: SPARQL update rules advance a small in-memory model.

No Eurostat access — populations are tiny hand-written DataFrames mapped
into a fresh fastrdf Model per fit (``worlds.world``: shipped templates,
predicates = column names).  Rules are the default
rule dicts; test-specific numbers come in through the params
dict, laid over the ``poledna_params`` fixture.  Covered: iteration yielding
per-agent state, cold-fit rebuild semantics, warm_start continuation,
upsert semantics, the paper's capacity cap, income by activity status,
unreferenced-population warning, and sklearn get_params/clone compatibility.
"""

import polars as pl
import pytest
import sympy as sp
from fastrdf import Model
from sklearn.base import clone
from worlds import POLEDNA, world

from skabm import template
from skabm.behaviour import firm, household, opening
from skabm.behaviour.firm import Firm
from skabm.behaviour.household import opening_balance, ownership
from skabm.simulation import RDFSimulator, _extract
from skabm.sparql import _PREFIXES, DEF_NS, EX_NS

_PREFIX = f"PREFIX def:<{DEF_NS}> PREFIX ex:<http://example.net/skabm#>"


def local(iri: str) -> str:
    """Local name of a returned IRI ('<...#hh_0>' -> 'hh_0'), so tests never
    spell out the model namespace."""
    return iri.rsplit("#", 1)[-1].rstrip(">")


FIRMS = pl.DataFrame(
    {
        "id": ["firm_0", "firm_1"],  # bare local names throughout
        "size": [10.0, 20.0],
        "alpha": [100.0, 200.0],
        "w_bar": [30.0, 40.0],
        "tech_share": [0.4, 0.5],
        "output": [900.0, 3600.0],  # below labor capacity alpha * size
        "price": [1.0, 1.0],
        "profit": [50.0, -10.0],
        "margin": [0.1, 0.05],
        "liquidity": [10.0, 10.0],
    }
)
HOUSEHOLDS = pl.DataFrame(
    {
        "id": [f"hh_{i}" for i in range(3)],  # all bare local names
        "employer": ["firm_0", None, None],  # worker; resolves to the firm
        "owns": [None, "firm_1", None],  # investor; hh_2 unemployed
        "psi": [0.9, 0.9, 0.9],
    }
)
CENTRAL_BANK = pl.DataFrame(
    {
        "id": ["cb"],
        "policy_rate": [0.01],
        "inflation_target": [0.005],
        "prev_output": [4500.0],
        "prev_price": [1.0],
    }
)

# laid over the poledna_params fixture by the ``params`` fixture below
OVERRIDES = {
    "dividend_ratio": 0.8,
    "benefit_replacement": 0.4,
    "total_deposits": 3000.0,
    "vat_rate": 0.15,
    "rho": 0.9,
    "r_star": 0.0,
    "xi_pi": 0.5,
    "xi_gamma": 0.5,
}


def economy(**populations) -> Model:
    """A fresh world of *populations*, the households opened by
    ``household.opening_balance``: eq. 49's income and their share of the deposits."""
    return opening(world(**populations), opening_balance, **OVERRIDES)


# Expectations are learned, not parameterised, so nothing makes output move on
# its own: with a cold (empty) history the first forecast is zero, the realized
# growth it then learns from is zero, and the model sits at a steady state.
# Shocks are what give the AR(1) something to estimate, so tests that need a
# non-flat trajectory use these params.


@pytest.fixture
def params(poledna_params):
    return {**poledna_params, **OVERRIDES}


@pytest.fixture
def shocked(params):
    return {**params, "growth_sigma": 0.02}


def gdp(state: pl.DataFrame) -> float:
    return state.select(
        (pl.col("price") * pl.col("output") * (1 - pl.col("tech_share"))).sum()
    ).item()


def test_fit_iter_yields_every_agent_per_tick(shocked):
    sim = RDFSimulator(POLEDNA, params=shocked, n_periods=4)

    run = pl.concat(
        sim.fit_iter(
            economy(Firm=FIRMS, Household=HOUSEHOLDS, CentralBank=CENTRAL_BANK)
        )
    )
    # every agent after every tick, with its class
    agents = FIRMS.height + HOUSEHOLDS.height + CENTRAL_BANK.height
    assert run.group_by("t").len().sort("t").rows() == [
        (t, agents) for t in (1, 2, 3, 4)
    ]
    assert set(run["class"]) == {"Firm", "Household", "CentralBank"}
    output = run.group_by("t", maintain_order=True).agg(pl.col("output").sum())
    # shocks move output, so the path is not flat
    assert output["output"].null_count() == 0 and output["output"].n_unique() == 4


def test_warm_start_continues_the_world(shocked):
    sim = RDFSimulator(POLEDNA, params=shocked, n_periods=2).fit(
        economy(Firm=FIRMS, Household=HOUSEHOLDS, CentralBank=CENTRAL_BANK)
    )
    gdp_after_cold = gdp(
        sim.model_.query(
            f"{_PREFIX} SELECT ?price ?output ?tech_share WHERE "
            "{ ?f def:price ?price ; def:output ?output ; def:tech_share ?tech_share }"
        )
    )

    warm = RDFSimulator(POLEDNA, params=shocked, n_periods=2, warm_start=True)
    warm.model_ = sim.model_
    rows = list(warm.fit_iter())
    assert [r["t"][0] for r in rows] == [1, 2]
    assert gdp(rows[-1]) != gdp_after_cold  # advanced beyond the cold fit

    with pytest.raises(TypeError, match="fastrdf Model"):
        warm.fit({"Firm": FIRMS})  # populations are mapped by the caller, not here


def test_fit_takes_a_model_someone_else_built(params):
    """The world is an argument, not something the simulator has to construct.

    Anything reachable through fastrdf is therefore reachable here: a graph
    assembled by other code, deserialized, or intervened on before the first
    tick.  It is advanced in place, so the caller keeps the handle.
    """
    world = Model()
    world.map(template.firm, FIRMS)
    world.map(template.household, HOUSEHOLDS)
    opening(world, opening_balance, **OVERRIDES)
    world.update(
        f"{_PREFIX} DELETE {{ ?f def:price ?p }} INSERT {{ ?f def:price 3e0 }} "
        "WHERE { ?f a ex:Firm ; def:price ?p }"
    )
    sim = RDFSimulator(POLEDNA, params=params, n_periods=2)
    run = pl.concat(sim.fit_iter(world))

    assert sim.model_ is world  # advanced in place, not copied
    assert run["t"].n_unique() == 2
    # the init rules still ran on it, and the intervention was the opening state
    assert world.query(f"{_PREFIX} SELECT ?w WHERE {{ ?h def:wealth ?w }}").height == 3
    first = run.filter((pl.col("t") == 1) & (pl.col("class") == "Firm"))
    assert first["price"].mean() > 2.0


def test_warm_start_takes_the_model_to_continue(params):
    """The replacement for assigning ``model_`` and flipping the flag."""
    cold = RDFSimulator(POLEDNA, params=params, n_periods=2).fit(
        economy(Firm=FIRMS, Household=HOUSEHOLDS)
    )
    owners = cold.model_.query(f"{_PREFIX} SELECT ?h WHERE {{ ?h def:owns ?f }}").height

    warm = RDFSimulator(POLEDNA, params=params, n_periods=2, warm_start=True)
    rows = list(warm.fit_iter(cold.model_))

    assert warm.model_ is cold.model_ and len(rows) == 2
    # init rules did not run again: ownership was assigned once, not twice
    assert (
        warm.model_.query(f"{_PREFIX} SELECT ?h WHERE {{ ?h def:owns ?f }}").height
        == owners
    )


def test_a_placeholder_without_a_published_value_is_named():
    # a parameter with no published value has no default: the caller is told
    # rather than handed a number nobody chose
    entry = {Firm.output: Firm.output + sp.Symbol("entry_barrier")}
    with pytest.raises(KeyError, match="entry_barrier"):
        RDFSimulator(rules=(entry,), n_periods=1).fit(world(Firm=FIRMS))


def test_default_rules_scoped_to_passed_kinds(shocked):
    # only firms: Poledna's rules anchored on absent classes (Household,
    # CentralBank) match nothing and no-op — SPARQL pattern matching scopes
    # the full quarter to the kinds actually mapped
    sim = RDFSimulator(POLEDNA, params=shocked, n_periods=2).fit(world(Firm=FIRMS))

    outputs = sim.model_.query(f"{_PREFIX} SELECT ?f ?y WHERE {{ ?f def:output ?y }}")
    assert outputs.height == 2
    assert (outputs["y"] != FIRMS["output"]).all()  # production rule did run
    incomes = sim.model_.query(f"{_PREFIX} SELECT ?h ?i WHERE {{ ?h def:income ?i }}")
    assert incomes.height == 0  # no household rules without Household=


def test_unreferenced_population_warns(params):
    sim = RDFSimulator(POLEDNA, params=params, n_periods=1)
    ghosts = pl.DataFrame({"id": ["ghost_0"], "x": [1.0]})
    with pytest.warns(UserWarning, match="Ghost"):
        sim.fit(
            economy(
                Firm=FIRMS, Household=HOUSEHOLDS, CentralBank=CENTRAL_BANK, Ghost=ghosts
            )
        )


def test_upserts_do_not_duplicate_state(shocked):
    """An upsert that forgets its DELETE piles values on, one that forgets its INSERT
    loses them: ``Model.describe`` counts both on every field, none named by hand."""
    world = economy(Firm=FIRMS, Household=HOUSEHOLDS, CentralBank=CENTRAL_BANK)
    opening = world.describe()
    ticks = RDFSimulator(POLEDNA, params=shocked, n_periods=3).fit_iter(world)
    next(ticks)
    first = world.describe()
    for _ in ticks:
        pass
    last = world.describe()

    learned = first.diff(opening)  # the first tick only adds the learners' state
    assert (learned.predicates["before"] == 0).all() and learned.classes.is_empty()
    settled = last.diff(first)  # and every later tick holds what it held
    assert settled.predicates.is_empty() and settled.classes.is_empty()
    assert last.predicates["max_triples_per_subject"].max() == 1


def test_production_respects_labor_capacity():
    sim = RDFSimulator(
        rules=[firm.adaptive_output],
        params={"growth_sigma": 0.0},
        n_periods=10,
    ).fit(world(Firm=FIRMS))

    outputs = sim.model_.query(
        f"{_PREFIX} SELECT ?f ?y ?alpha ?n "
        "WHERE { ?f def:output ?y ; def:alpha ?alpha ; def:size ?n }"
    )
    assert (outputs["y"] <= outputs["alpha"] * outputs["n"] + 1e-9).all()


def test_income_by_activity_status(poledna_params):
    # Poledna eq. 49 with Table 2's own θ^UB and θ^DIV
    sim = RDFSimulator(POLEDNA, params=poledna_params, n_periods=1).fit(
        economy(Firm=FIRMS, Household=HOUSEHOLDS, CentralBank=CENTRAL_BANK)
    )

    income = {
        local(row["h"]): row["i"]
        for row in sim.model_.query(
            f"{_PREFIX} SELECT ?h ?i WHERE {{ ?h def:income ?i }}"
        ).to_dicts()
    }
    assert income["hh_0"] == 30.0  # worker: employer's wage
    assert income["hh_1"] == 0.0  # investor in a loss-maker: θ^DIV * max(0, profit)
    # unemployed: θ^UB * average wage
    assert income["hh_2"] == pytest.approx(poledna_params["benefit_replacement"] * 35.0)


def test_ownership_gives_each_firm_an_owner_unless_the_data_does():
    # firm j -> household floor(j / ratio): firm_0 -> hh_0, firm_1 -> hh_3
    households = pl.DataFrame({"id": [f"hh_{i}" for i in range(6)]})
    assert ownership(households, FIRMS, 2 / 6)["owns"].to_list() == [
        "firm_0",
        None,
        None,
        "firm_1",
        None,
        None,
    ]
    # a data-defined owner survives, and the firm is not handed out twice
    owned = households.with_columns(owns=pl.Series([None] * 5 + ["firm_1"]))
    assert ownership(owned, FIRMS, 2 / 6)["owns"].to_list() == [
        "firm_0",
        None,
        None,
        None,
        None,
        "firm_1",
    ]


@pytest.mark.filterwarnings("ignore:population 'Firm'")
def test_bare_link_resolves_from_model(params):
    # both id and the employer link are bare local names; map_population recognizes
    # "firm_0" as a reference (a firm with that id was mapped first) and
    # prefixes it, so the income rule traverses employer -> firm.
    firms = pl.DataFrame(
        {
            "id": ["firm_0"],
            "w_bar": [30.0],
            "alpha": [10.0],
            "margin": [0.1],
            "size": [1.0],
        }
    )
    households = pl.DataFrame({"id": ["hh_0"], "employer": ["firm_0"], "psi": [0.9]})
    sim = RDFSimulator(
        rules=[household.income_by_status], params=params, n_periods=1
    ).fit(world(Firm=firms, Household=households))
    income = sim.model_.query(f"{_PREFIX} SELECT ?i WHERE {{ ?h def:income ?i }}")
    assert income["i"].to_list() == [30.0]


def test_ar_shocks_opt_in(params, shocked):
    # AR(1) innovations (a RAND() normal) are opt-in: sigma defaults to 0 so the
    # default run is a deterministic drift, reproducible with no seed at all.
    def outputs(sim):
        return sorted(
            round(x, 4)
            for x in sim.model_.query(
                f"{_PREFIX} SELECT ?y WHERE {{ ?f def:output ?y }}"
            )["y"]
        )

    base = outputs(
        RDFSimulator(POLEDNA, params=params, n_periods=3).fit(world(Firm=FIRMS))
    )
    assert base == outputs(
        RDFSimulator(POLEDNA, params=params, n_periods=3).fit(world(Firm=FIRMS))
    )

    # growth_sigma > 0 turns FIRM_PRODUCTION stochastic.
    shocked = dict(params, growth_sigma=0.02)
    s1 = outputs(
        RDFSimulator(POLEDNA, params=shocked, n_periods=3).fit(world(Firm=FIRMS))
    )
    s3 = outputs(
        RDFSimulator(POLEDNA, params=shocked, n_periods=3).fit(world(Firm=FIRMS))
    )
    assert s1 != base  # shocks moved the path off the deterministic drift
    assert s1 != s3  # another draw, another path


def test_get_params_and_clone(params):
    sim = RDFSimulator(POLEDNA, params=params, n_periods=7)
    got = sim.get_params()
    assert set(got) == {
        "rules",
        "params",
        "n_periods",
        "warm_start",
        "learner",
    }
    assert got["n_periods"] == 7
    assert got["params"]["total_deposits"] == 3000.0

    # clone deep-copies params; a rule dict compares by its expressions
    fresh = clone(sim)
    fresh_params = fresh.get_params()
    assert fresh_params["params"] == params and fresh_params["n_periods"] == 7
    assert list(fresh_params["rules"]) == list(got["rules"])
    assert fresh.model_.query("SELECT ?s WHERE { ?s ?p ?o }").height == 0


def test_inject_metadata_adds_triples():
    # _inject_metadata is the SPARQL-free provenance path; exercise it
    # directly so the insertion block is covered without a full cold fit.
    from fastrdf import Model

    from skabm.simulation import _inject_metadata

    model = Model()
    _inject_metadata(model, [firm.adaptive_output])
    triples = model.query("SELECT ?s ?p ?o WHERE { ?s ?p ?o }")
    assert triples.height >= 3  # class-behaviour, type, source
    sources = [o for p, o in zip(triples["p"], triples["o"]) if "source" in p]
    assert "Poledna et al. (2023) eqs. 5, 12" in sources[0]  # the rule's citation
    pvals = {str(p).replace("<", "").replace(">", "") for p in triples["p"]}
    assert "http://example.net/skabm#behaviour" in pvals


def test_the_world_and_the_sidecar_stay_separate(params):
    """``model_`` is the world; ``meta_`` is what the simulator knows about the rules.

    Keeping provenance out means a plain ``?s ?p ?o`` over ``model_`` returns the
    world, so the simulation graph stays portable.
    """
    sim = RDFSimulator(POLEDNA, params=params, n_periods=1).fit(
        economy(Firm=FIRMS, Household=HOUSEHOLDS)
    )

    predicates = sim.model_.query(f"{_PREFIX} SELECT ?p WHERE {{ ?s ?p ?o }}")["p"]
    assert predicates.len() > 0
    # the rules' own provenance does not live in the world
    assert not any("behaviour" in p for p in predicates)

    side = sim.meta_.query(f"{_PREFIX} SELECT ?p WHERE {{ ?s ?p ?o }}")["p"]
    assert any("behaviour" in p for p in side)  # provenance
    # ... and no agent leaked into the sidecar
    assert sim.meta_.query(f"{_PREFIX} SELECT ?f WHERE {{ ?f a ex:Firm }}").height == 0


def test_a_tick_yields_every_field(params):
    """A tick's frame is every field the graph holds, none named by hand: the state the
    rules write and the structure the data carries."""
    sim = RDFSimulator(POLEDNA, params=params, n_periods=1)
    (frame,) = sim.fit_iter(economy(Firm=FIRMS, Household=HOUSEHOLDS))
    columns = set(frame.columns)
    assert {"output", "price", "wealth"} <= columns  # state, written by the rules
    assert {"alpha", "size", "psi"} <= columns  # structure, carried by the data


def test_starting_values_fill_in_rather_than_pile_on():
    """``household.opening_balance`` keeps what the data carries and fills in the rest: eq. 49
    for income, the deposits shared in proportion to it for wealth (Section 5.2)."""

    def households(frame):
        state = _extract(economy(Firm=FIRMS, Household=frame))
        return state.filter(pl.col("class") == "Household").sort("agent")

    kept = households(HOUSEHOLDS.with_columns(income=pl.lit(3.0), wealth=pl.lit(7.0)))
    assert kept["income"].to_list() == [3.0] * 3
    assert kept["wealth"].to_list() == [7.0] * 3
    filled = households(HOUSEHOLDS)
    # worker: the wage; investor in a loss-maker: nothing; unemployed: the benefit
    assert filled["income"].to_list() == pytest.approx([30.0, 0.0, 0.4 * 35.0])
    assert filled["wealth"].sum() == pytest.approx(OVERRIDES["total_deposits"])


def test_derivations_are_inferred_each_tick_in_the_order_their_reads_need():
    """A pure rule over a feature or a derived class is inferred, not upserted: re-derived
    from the agents after their rules each tick, inputs first whatever the rules' order,
    one value each, kept out of ``write``; a rule that remembers stays an upsert."""
    from skabm.behaviour import commuter as c
    from skabm.dsl import derived

    assert derived(c.link_load) and derived(c.route_time)
    assert not derived(
        c.option_base
    )  # remembers its base: an upsert on a derived class
    assert not derived(c.route_choice)  # an agent's
    world = Model()
    world.map(
        template.link,
        pl.DataFrame(
            {
                "id": ["l"],
                "src": ["a"],
                "dst": ["b"],
                "length": [1.0],
                "t0": [10.0],
                "capacity": [1.0],
                "car": [1.0],
                "busway": [0.0],
            }
        ),
    )
    world.map(
        template.route,
        pl.DataFrame(
            {
                "id": ["r"],
                "option": ["o"],
                "mode": [0.0],
                "extra": [0.0],
            }
        ),
    )
    world.map(template.via, pl.DataFrame({"id": ["r"], "via": ["l"]}))
    world.map(
        template.commuter, pl.DataFrame({"id": ["c"], "route": ["r"], "weight": [1.0]})
    )
    rules = [c.route_time, c.bpr_delay, c.link_load, c.route_load, c.link_drive]
    sim = RDFSimulator(
        rules=rules,
        params={"peak_factor": 1.0, "bpr_alpha": 1.0, "bpr_beta": 1.0},
        n_periods=2,
    )
    for frame in sim.fit_iter(world):
        route = frame.filter(pl.col("agent") == f"<{EX_NS}r>")  # not those minted
        assert route["time"].to_list() == [20.0]  # 10 s x (1 + 1 car / 1 veh/h)
    ttl = world.writes(format="turtle")
    assert "time" not in ttl and "flow" not in ttl  # derived: the transient graph's


def test_keyed_classes_are_minted_each_tick_and_a_path_is_derived():
    """An option per commuter and mode and a route per option (``template.KEY``), minted
    into the transient graph under the same names each tick; ``dsl.shortest`` fills a car
    route's links with the cheapest path and writes nothing for another mode (``nan``)."""
    from skabm.behaviour import commuter as c

    world = Model()
    world.map(
        template.link,
        pl.DataFrame(
            {
                "id": ["WA", "AB", "WB"],
                "src": ["W", "A", "W"],
                "dst": ["A", "B", "B"],
                "t0": [10.0, 10.0, 30.0],
            }
        ).with_columns(length=1.0, capacity=1.0, car=1.0, busway=0.0),
    )
    world.map(
        template.commuter,
        pl.DataFrame({"id": ["c"], "origin": ["W"], "destination": ["B"]}),
    )
    sim = RDFSimulator(rules=[c.link_drive, c.link_cost, c.car_path], n_periods=1)
    sim.fit(world)
    routes = (
        "SELECT ?r ?m ?l WHERE { ?r a ex:Route ; def:mode ?m ; def:option/def:commuter "
        "ex:c OPTIONAL { ?r def:via ?l } } ORDER BY ?m ?l"
    )
    found = world.query(_PREFIXES + routes)
    car = found.filter(pl.col("m") == 0)["l"].str.extract(r"#(\w+)>$")
    assert car.to_list() == ["AB", "WA"]  # 20 s, not WB's 30
    assert found.height == 5 and found["l"].null_count() == 3  # bus, bike, walk
    sim.derive()
    assert world.query(_PREFIXES + routes).equals(found)  # the same names again
    assert "Route" not in world.writes(format="turtle")  # derived: transient
