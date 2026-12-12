"""
Agent templates: the shape a population has to have to be a graph.

The point of this module is the templates, and the way to use one is fastrdf's
own ``Model.map``::

    from fastrdf import Model
    from skabm.template import firm

    world = Model()
    world.map(firm, firms)

which raises now, naming the column, instead of running twelve ticks of
nothing.  ``map_default`` could not: a template generated from the frame's own
schema accepts anything, so a missing column became a missing predicate, a
typo became a predicate no rule reads, and an ``Int64`` became a basic graph
pattern that joins with nothing.

``id`` and every link column hold plain values (``"firm_0"``, ``7``): the template
mints the ``ex:`` IRI from each at map time, so ``ex:7`` is one agent whichever
frame names it.  A ``geometry`` column is WKT text, a ``geo:wktLiteral`` in the
graph, which GeoSPARQL (``skabm.space``) reads.

A class is of one of three kinds (``KIND``): an ``agent`` decides, its rules run in
the paper's order each tick (``Commuter``, every paper's class); a ``feature``
(GeoSPARQL's ``geo:Feature``: ``Link``, ``Junction``, ``Area``) is a thing in the world
and a ``derived`` class (``Route``, ``Option``) a commuter's choice set: their fields are
data or derivations, re-inferred from the agents each tick (``skabm.simulation``).  A
derived class with a key (``KEY``) is made, not mapped: one node per combination of it, an
``Option`` per commuter and mode, a ``Route`` per option (``mint``).

Required parameters are what the rules read but never write: nothing in the
model can produce them.  Quantities
are ``xsd:double``, which fastrdf fills from any float width; an integer column
is refused at map time rather than joining with nothing at run time.  Undeclared
columns are refused too: drop them, or declare them with ``_agent``.
"""

from __future__ import annotations

import polars as pl
from fastrdf import (
    IRI,
    FunctionCall,
    Literal,
    Parameter,
    Prefix,
    RDFType,
    Template,
    Triple,
    Variable,
    xsd,
)

from skabm.sparql import _PREFIXES, DEF_NS, EX_NS, GEO_NS

EX = Prefix(EX_NS)
DEF = Prefix(DEF_NS)
RDF_TYPE = IRI("http://www.w3.org/1999/02/22-rdf-syntax-ns#type")


class Link(str):
    """A link column's dtype: ``Link("Firm")`` names firms; ``LINK`` names anything.

    ``many=True`` for a link an agent holds several of (a route's ``via`` links).
    """

    def __new__(cls, target: str = "", many: bool = False):
        link = super().__new__(cls, target)
        link.many = many
        return link


LINK = Link()
WKT = "WKT"  # a geometry column's dtype: WKT text, typed geo:wktLiteral

# What each field *is*, per class: ``{class: {field: (dtype | Link, description)}}``.
# The OTTR template knows names and types; this also knows where a link lands and
# what a quantity means, which is what a reader, and ``skabm.dsl``, need.  Filled by
# ``_agent``, so an ad-hoc class is described too.
SCHEMA: dict[str, dict[str, tuple]] = {}
KIND: dict[str, str] = {}  # class -> "agent", "feature" or "derived"
# class -> {field: None, one node per node of the class it links to, or the values it takes}
KEY: dict[str, dict] = {}
ZERO: dict[
    str, tuple
] = {}  # class -> the stocks that open at zero where the data has none
MODES = {"car": 0.0, "bus": 1.0, "bike": 2.0, "walk": 3.0}  # def:mode's codes

_XSD = {
    pl.Boolean: xsd.boolean,
    pl.Date: xsd.date,
    pl.Datetime: xsd.dateTime,
    pl.Duration: xsd.duration,
    pl.Float32: xsd.float,
    pl.Float64: xsd.double,
    pl.Int8: xsd.byte,
    pl.Int16: xsd.short,
    pl.Int32: xsd.int_,
    pl.Int64: xsd.long,
    pl.String: xsd.string,
    pl.UInt8: xsd.unsignedByte,
    pl.UInt16: xsd.unsignedShort,
    pl.UInt32: xsd.unsignedInt,
    pl.UInt64: xsd.unsignedLong,
}


def _rdf_type(dtype) -> RDFType | None:
    """Untyped for a link, a plain value the template mints into an IRI; else the
    column's XSD datatype."""
    if isinstance(dtype, Link):
        return None
    if dtype is WKT:
        return RDFType.Literal(IRI(GEO_NS + "wktLiteral"))
    base = dtype.base_type() if hasattr(dtype, "base_type") else dtype
    return RDFType.Literal(_XSD.get(base, xsd.string))


def _iri(column: str) -> FunctionCall:
    """``ex:`` + the column's value, an IRI minted at map time: ``7`` is ``ex:7``."""
    value = FunctionCall("STR", [Variable(column)])
    return FunctionCall("IRI", [FunctionCall("CONCAT", [Literal(EX_NS), value])])


def _agent(
    klass: str,
    quantities: str = "",
    columns: dict | None = None,
    required: tuple = (),
    doc: dict | None = None,
    kind: str = "agent",
    key: dict | None = None,
    zero: tuple = (),
) -> Template:
    """One row of a population to one agent of *klass*.

    *quantities* is a whitespace-separated list of ``xsd:double`` columns, the
    common case; *columns* maps any other name to its polars dtype, or to a
    ``Link`` when its values name other agents (``Link("Firm")``, or ``LINK`` when
    any class will do).  ``required`` names become non-optional parameters, which
    is what makes a frame lacking them raise.  *doc* says what each column means;
    with the dtypes it is recorded in ``SCHEMA``, *kind* in ``KIND`` and *key* in ``KEY``.
    *zero* names the stocks that open at zero where the frame has none, OTTR default
    values that ``dsl.arrays`` honours too (``ZERO``).
    """
    KIND[klass] = kind
    ZERO[klass] = zero
    if key:
        KEY[klass] = key
    columns = dict.fromkeys(quantities.split(), pl.Float64) | (columns or {})
    SCHEMA[klass] = {
        name: (dtype, (doc or {}).get(name, "")) for name, dtype in columns.items()
    }
    parameters = [Parameter(Variable("id"))]
    instances = [Triple(_iri("id"), RDF_TYPE, EX.suf(klass))]
    for name, dtype in columns.items():
        parameters.append(
            Parameter(
                Variable(name),
                optional=name not in required,
                rdf_type=_rdf_type(dtype),
                default_value=Literal("0.0", data_type=xsd.double)
                if name in zero
                else None,
            )
        )
        value = Variable(name)
        if isinstance(dtype, Link):
            value = _iri(name)
        instances.append(Triple(_iri("id"), DEF.suf(name), value))
    return Template(EX.suf(klass), parameters, instances)


firm = _agent(
    "Firm",
    "alpha margin size w_bar output price liquidity profit dividend delta tech_share "
    "flees_amount supply demand sales inventory gamma_d pi_d pi_c",
    {"industry": pl.String, "holds_at": Link("Bank"), "sector": Link("Sector")},
    required=("alpha", "margin", "size"),
    doc={
        "alpha": "labour productivity: output per employee (Eurostat IO table)",
        "margin": "share of revenue kept as profit",
        "size": "number of employees",
        "w_bar": "average annual wage per employee (Eurostat IO table)",
        "output": "real output this quarter, Y_i",
        "price": "price of the firm's good, P_i",
        "liquidity": "cash held; profits accumulate here",
        "profit": "profit this quarter, before dividends",
        "dividend": "share of profit paid to the owner this quarter",
        "delta": "depreciation as a share of output (Eurostat IO table)",
        "tech_share": "intermediate inputs as a share of output (Eurostat IO table)",
        "industry": "NACE industry code",
        "holds_at": "the bank the firm keeps deposits at (bank.depositors)",
        "flees_amount": "deposits pulled from its bank this step, if distressed",
        "supply": "goods on offer this step: its output plus the inventory carried in, Q^o",
        "demand": "real demand for the firm's good this step, Q^d",
        "sales": "goods sold this step, Q",
        "inventory": "unsold goods carried into the next step, S",
        "gamma_d": "growth of its quantity chosen from last step's market, gamma^d",
        "pi_d": "growth of its price chosen from last step's market (demand-pull), pi^d",
        "pi_c": "growth of its unit costs from last step's prices (cost-push), pi^c",
        "sector": "the sector (industry) whose good the firm produces",
    },
)

# CANVAS's production network (behaviour.firm): a sector is its good.
sector = _agent(
    "Sector",
    "price_index b_hh b_cf final_demand purchases demand price_weight output "
    "labour_cost material_cost capital_cost",
    required=("b_hh", "b_cf"),
    doc={
        "price_index": "producer price index of its good: its firms' prices weighted by "
        "their sales, P_g",
        "b_hh": "weight of its good in the households' basket (the CPI), b^HH_g",
        "b_cf": "weight of its good in capital formation (the capital price index), b^CF_g",
        "final_demand": "nominal final demand for its good this step: households, "
        "government, exports and investment",
        "purchases": "intermediate inputs its firms buy this step, real",
        "demand": "nominal demand for its good this step, final and intermediate",
        "price_weight": "sum over its firms of exp(-2 x price), which a firm's chance of "
        "being picked for its price is divided by",
        "output": "total output of its firms this step",
        "labour_cost": "the consumer price index over its good's price_index, minus 1: "
        "what wages indexed to consumer prices add to its unit costs",
        "material_cost": "the price of its intermediate inputs (each supplier's "
        "price_index weighted by its input share) over its good's price_index, minus 1",
        "capital_cost": "the capital price index over its good's price_index, minus 1",
    },
)
sector_input = _agent(
    "Input",
    "share",
    {"buyer": Link("Sector"), "supplier": Link("Sector")},
    required=("share", "buyer", "supplier"),
    doc={
        "share": "share of the supplier's good in the buyer's intermediate inputs, a_sg",
        "buyer": "the sector using the good as an input, s",
        "supplier": "the sector producing the good, g",
    },
)

household = _agent(
    "Household",
    "psi income wealth flees_amount",
    {
        "status": pl.String,
        "employer": Link("Firm"),
        "owns": Link("Firm"),
        "holds_at": Link("Bank"),
    },
    required=("psi",),
    doc={
        "status": "active (in the labour force), inactive, or investor (owns a firm), Poledna et al. (2023) §3.2",
        "psi": "propensity to consume out of expected income",
        "income": "income this quarter: a wage, dividends, or unemployment benefit",
        "wealth": "deposits; saving adds to it, consumption draws on it",
        "employer": "the firm this household works for; empty if not employed",
        "owns": "the firm this household owns and receives dividends from",
        "holds_at": "the bank the household keeps deposits at (bank.depositors)",
        "flees_amount": "deposits pulled from its bank this step, if distressed",
    },
)

government = _agent(
    "Government",
    "budget tax_rate",
    {"purchase_sector": pl.String},
    doc={
        "budget": "government consumption this quarter",
        "tax_rate": "tax rate (carried; no shipped rule reads it)",
        "purchase_sector": "industry the government buys from (carried)",
    },
)

central_bank = _agent(
    "CentralBank",
    "policy_rate inflation_target prev_output prev_price",
    doc={
        "policy_rate": "nominal policy rate set by the Taylor rule",
        "inflation_target": "inflation target (carried; the rule reads pi_star)",
        "prev_output": "total firm output last quarter, kept for the growth gap",
        "prev_price": "mean firm price last quarter, kept for inflation",
    },
)

foreign_firm = _agent(
    "ForeignFirm",
    "demand_size",
    {"source_industry": pl.String},
    required=("demand_size",),
    doc={
        "demand_size": "export demand from the rest of the world this quarter",
        "source_industry": "industry the demand is for (carried)",
    },
)

bank = _agent(
    "Bank",
    "deposit_share leverage capital_ratio distressed",
    required=("deposit_share", "leverage"),
    doc={
        "deposit_share": "probability that a depositor banks here",
        "leverage": "assets over capital",
        "capital_ratio": "capital over assets; distressed below a threshold",
        "distressed": "1 when the bank is distressed, else 0",
    },
)

cell = _agent(
    "Cell",
    "x y draw occupied resident rank",
    {"geometry": WKT, "neighbor": Link("Cell", many=True)},
    doc={
        "x": "column on the grid",
        "y": "row on the grid",
        "geometry": "WKT point, for irregular spaces",
        "neighbor": "the cells next to this one (space.moore_neighbors, links; space.geo_neighbors)",
        "draw": "uniform draw ranking the vacant cells this step",
        "occupied": "people living in the cell",
        "resident": "the group of the person living in the cell",
        "rank": "position among the vacant cells, by draw",
    },
)

person = _agent(
    "Person",
    "group draw share_similar rank "
    "susceptibility symptomatic fatality wfh employed state exposure",
    {
        "location": Link("Cell"),
        "home": Link("Place"),
        "school": Link("Place"),
        "community": Link("Place"),
        "work": Link("Place"),
        "industry": Link("Industry"),
    },
    doc={
        "group": "the group the person belongs to",
        "location": "the cell the person lives in",
        "draw": "uniform draw ranking the people who move this step",
        "share_similar": "share of the neighbours in the same group",
        "rank": "position among the people who move, by draw",
        "susceptibility": "relative chance of being infected by a contact, by age, chi",
        "symptomatic": "probability that an infection shows symptoms, by age, p",
        "fatality": "probability that a symptomatic infection ends in death, by age",
        "wfh": "1 if the person's job can be done from home",
        "employed": "1 if the person works this step",
        "state": "0 susceptible, 1 latent, 2 pre-symptomatic, 3 symptomatic, "
        "4 asymptomatic, 5 removed, 6 removed and to die, 7 dead, 8 death reported",
        "exposure": "infectious contact weight met this step, summed over the layers",
        "home": "the household the person lives in, as a place of contacts",
        "school": "the school the person attends, as a place of contacts; children only",
        "community": "the community the person meets people in",
        "work": "the workplace the person meets colleagues in; workers only",
        "industry": "the industry the person works in; workers only",
    },
)

# Pangallo et al. (2024): a region, its industries, and the places where people meet.
region = _agent(
    "Region",
    "t deaths reported lockdown mandates",
    doc={
        "t": "days since the simulation's first day",
        "deaths": "deaths reported the day before, D_{t-1}",
        "reported": "deaths reported so far among the region's people",
        "lockdown": "1 while non-essential work is closed, else 0",
        "mandates": "1 once schools close and work moves home, else 0",
    },
)
industry = _agent(
    "Industry",
    "output0 inperson0 fromhome0 essential customer_facing community_weight "
    "government0 other0 consumption0 inperson fromhome staff_inperson staff_fromhome "
    "demand capacity output consumption",
    required=(
        "essential",
        "customer_facing",
        "community_weight",
        "government0",
        "other0",
        "consumption0",
    ),
    doc={
        "output0": "output before the pandemic, x_0, a year's worth",
        "inperson0": "workers who cannot work from home, before the pandemic, l^P_0",
        "fromhome0": "workers who can work from home, before the pandemic, l^H_0",
        "essential": "share of in-person work the lockdown allows, ESS",
        "customer_facing": "1 if consumers fear infection when buying from it, tau",
        "community_weight": "contact weight at its places in the community layer",
        "government0": "government demand before the pandemic, G^d_0",
        "other0": "investment and net exports before the pandemic, f^d_0",
        "consumption0": "households' demand before the pandemic, c^d_0",
        "inperson": "in-person workers employed, l^P",
        "fromhome": "from-home workers employed, l^H",
        "staff_inperson": "people employed in person in it, counted one by one",
        "staff_fromhome": "people employed from home in it, counted one by one",
        "demand": "total demand for its output this step, d",
        "capacity": "output its workforce can make this step, x^cap",
        "output": "output this step, x",
        "consumption": "households' demand for its output this step, c^d",
    },
)
order = _agent(
    "Order",
    "amount coefficient",
    {"buyer": Link("Industry"), "supplier": Link("Industry")},
    required=("amount", "buyer", "supplier"),
    doc={
        "amount": "what the buyer bought from the supplier before the pandemic, Z",
        "coefficient": "the supplier's output the buyer uses per unit of its output, A",
        "buyer": "the industry ordering the input",
        "supplier": "the industry making it",
    },
)
place = _agent(
    "Place",
    "weight mass population commuters",
    {"name": pl.String, "geometry": WKT},
    required=("weight",),
    doc={
        "weight": "contact weight between two people meeting here, kappa x omega / "
        "<omega> (eq. 14)",
        "mass": "infectiousness of the people here this step, summed",
        "population": "residents",
        "commuters": "residents commuting to work",
        "name": "the place's name",
        "geometry": "WKT polygon of its outline, or the point at its centre",
    },
)

# Spatial evolutionary markets (skabm.behaviour.trader): traders on a lattice, the
# market they trade in, and the days of data that drive it.
trader = _agent(
    "Trader",
    "x y strategy demand",
    {"neighbor": Link("Trader", many=True), "market": Link("Market")},
    doc={
        "x": "column on the lattice",
        "y": "row on the lattice",
        "strategy": "0 fundamentalist, 1 chartist (momentum), 2 noise trader",
        "demand": "what the trader asks for this step, as a share of the price",
        "neighbor": "the eight traders around this one, on a torus (space.moore_neighbors, torus=True)",
        "market": "the market the trader trades in",
    },
)

market = _agent(
    "Market",
    "t price fundamental ret momentum fitness_fund fitness_chart fitness_noise",
    doc={
        "t": "days traded",
        "price": "the asset's price",
        "fundamental": "the value fundamentalists believe the price reverts to",
        "ret": "the day's log return of the real asset, added to the traders' impact",
        "momentum": "the price's last relative change, which chartists extrapolate",
        "fitness_fund": "the fundamentalists' discounted past profits",
        "fitness_chart": "the chartists' discounted past profits",
        "fitness_noise": "the noise traders' discounted past profits",
    },
    zero=("t", "ret", "momentum", "fitness_fund", "fitness_chart", "fitness_noise"),
)

day = _agent(
    "Day",
    "t fundamental ret",
    {"market": Link("Market")},
    doc={
        "t": "the day's rank, from 0",
        "fundamental": "the fundamental value that day (trader.days: the log-linear trend)",
        "ret": "the real asset's log return that day",
        "market": "the market this day of data drives",
    },
)

occupation = _agent(
    "Occupation",
    "demand_init demand_final target_demand employment unemployment vacancies "
    "separations openings applications app_norm job_finding "
    "u_spell1 u_spell2 u_spell3 ltu",
    required=("demand_init", "demand_final"),
    zero=(
        "separations",
        "openings",
        "applications",
        "app_norm",
        "job_finding",
        "u_spell2",
        "u_spell3",
        "ltu",
    ),
    doc={
        "demand_init": "labour demand (employed + vacancies) before any shock",
        "demand_final": "labour demand after the automation shock, d-dagger",
        "target_demand": "labour demand the occupation is moving towards this step",
        "employment": "workers employed in the occupation",
        "unemployment": "unemployed workers whose last job was in the occupation",
        "vacancies": "open vacancies",
        "separations": "workers who lost their job this step",
        "openings": "vacancies opened this step",
        "applications": "applications received this step",
        "app_norm": "sum over reachable occupations of vacancies x transition weight",
        "job_finding": "share of the occupation's unemployed hired this step",
        "u_spell1": "unemployed for one step",
        "u_spell2": "unemployed for two steps",
        "u_spell3": "unemployed for three steps",
        "ltu": "long-term unemployed: more than three steps (27 weeks)",
    },
)

edge = _agent(
    "Edge",
    "weight flow",
    {"src": Link("Occupation"), "dst": Link("Occupation")},
    ("src", "dst", "weight"),
    doc={
        "weight": "probability that a job search from src targets dst",
        "flow": "unemployed workers of src hired into dst this step",
        "src": "occupation the job seeker last worked in",
        "dst": "occupation the job seeker applies to",
    },
)

clock = _agent("Clock", "t", doc={"t": "time steps elapsed"})

# Traffic (skabm.behaviour.commuter).  Options and routes are minted from their keys and
# their fields derived; a Route's links are many per route, so a frame of them is a long
# (id, via) one, `via`.
link = _agent(
    "Link",
    "length t0 capacity car busway closed drive perceived cost flow time",
    {
        "src": LINK,
        "dst": LINK,
        "name": pl.String,
        "geometry": WKT,
    },
    required=("src", "dst", "length", "t0", "capacity", "car", "busway"),
    doc={
        "length": "metres",
        "t0": "free-flow travel time, seconds",
        "capacity": "vehicles per hour",
        "car": "1 if cars may use the street (OSM access)",
        "closed": "1 once a scenario closes the street to cars",
        "drive": "1 if cars may drive it now: car, unless closed or in a closed area",
        "busway": "1 if buses run at free-flow speed on a bus lane",
        "perceived": "what drivers believe it takes, seconds: past mornings' times, smoothed",
        "cost": "what a car pays to enter it in a path search: perceived time, or the walk",
        "flow": "cars per peak hour this morning",
        "time": "congested travel time this morning, seconds (BPR)",
        "src": "road-network node the link starts at",
        "dst": "road-network node the link ends at",
        "name": "street name",
        "geometry": "WKT line: the areas it touches are the ones it intersects",
    },
    kind="feature",
)
junction = _agent(
    "Junction",
    "x y",
    {"geometry": WKT},
    ("x", "y", "geometry"),
    doc={
        "x": "metres east of the network's centre",
        "y": "metres north of it",
        "geometry": "WKT point",
    },
    kind="feature",
)
route = _agent(
    "Route",
    "mode extra time open prob cum load",
    {
        "option": Link("Option"),
        "commuter": Link("Commuter"),
        "via": Link("Link", many=True),
    },
    doc={
        "mode": "0 car, 1 bus, 2 bike, 3 walk: its option's",
        "extra": "seconds off the road network: a bus's wait, a ride or a walk",
        "time": "travel time on today's network, seconds",
        "open": "1 if its mode can make the trip: a path, for a car or a bus",
        "prob": "probability a replanning commuter picks this route",
        "cum": "probability summed over its commuter's routes up to this one's mode",
        "option": "the option it is the route of",
        "commuter": "the commuter whose option it is",
        "via": "the road links of its path, in no order",
        "load": "commuters taking the route today",
    },
    kind="derived",
    key={"option": None},
)
option = _agent(
    "Option",
    "mode census share0 s s0 share",
    {"commuter": Link("Commuter")},
    doc={
        "mode": "0 car, 1 bus, 2 bike, 3 walk",
        "census": "commuters drawn on its commuter's home-work pair and this mode, within reach",
        "share0": "observed (census) share of its commuter's pair on this mode",
        "commuter": "the commuter whose trip it is",
        "s": "sum over its open routes of exp(-theta x time)",
        "s0": "s in the base period",
        "share": "share of its commuter's mornings on this mode now",
    },
    kind="derived",
    key={"commuter": None, "mode": tuple(MODES.values())},
)
commuter = _agent(
    "Commuter",
    "weight u mode",
    # a commuter is somebody's household member going to somebody's firm: the link is
    # optional, so a transport-only world leaves it null, and a world that also runs
    # the economic rules has one graph rather than two vocabularies for one person.
    {
        "route": Link("Route"),
        "household": Link("Household"),
        "home": Link("Place"),
        "work": Link("Place"),
        "ring": pl.String,
        "origin": Link("Junction"),
        "destination": Link("Junction"),
    },
    doc={
        "mode": "the census's mode for the commuter, as drawn: 0 car, 1 bus, 2 bike, 3 walk",
        "home": "the place the commuter lives in",
        "work": "the place the commuter works in",
        "ring": "core if home is one of the study's core places, else outer",
        "origin": "the junction the trip starts at, inside home",
        "destination": "the junction it ends at, inside work",
        "weight": "real commuters this sampled one stands for",
        "u": "uniform draw deciding today's replanning",
        "route": "the route taken",
        "household": "the household this commuter belongs to",
    },
)
area = _agent(
    "Area",
    "vkt closed",
    {"name": pl.String, "geometry": WKT},
    ("name", "geometry"),
    kind="feature",
    doc={
        "vkt": "car kilometres per peak hour on the links its polygon intersects",
        "closed": "1 once a scenario closes it to cars",
        "name": "name a policy uses for it",
        "geometry": "WKT polygon",
    },
)


def links(field: str) -> Template:
    """A link an agent holds several of, as a long frame: one ``(id, field)`` row each."""
    return Template(
        EX.suf(field),
        [Parameter(Variable("id")), Parameter(Variable(field))],
        [Triple(_iri("id"), DEF.suf(field), _iri(field))],
    )


via = links("via")


def mint(klass: str) -> str:
    """The CONSTRUCT making *klass*'s nodes from its key (``KEY``): one per node of each
    class it links to and per value listed, named after them (``ex:Option_c1_0``).  A key
    linking to a keyed class brings along that class's key fields this one has: a
    ``Route`` is its option's commuter's, on its option's mode."""
    made, where, name = [f"?new a ex:{klass}"], [], []
    for i, (field, values) in enumerate(KEY[klass].items()):
        made.append(f"?new def:{field} ?k{i}")
        if values is None:
            target = str(SCHEMA[klass][field][0])
            where.append(f"?k{i} a ex:{target} .")
            name.append(f'STRAFTER(STR(?k{i}), "#")')
            for far in KEY.get(target, ()):
                if far in SCHEMA[klass] and far not in KEY[klass]:
                    where.append(f"?k{i} def:{far} ?{far} .")
                    made.append(f"?new def:{far} ?{far}")
        else:
            rows = " ".join(f'({float(v)!r}e0 "{j}")' for j, v in enumerate(values))
            where.append(f"VALUES (?k{i} ?n{i}) {{ {rows} }}")
            name.append(f"?n{i}")
    parts = ', "_", '.join(name)
    where.append(f'BIND(IRI(CONCAT("{EX_NS}{klass}_", {parts})) AS ?new)')
    return (
        _PREFIXES
        + f"CONSTRUCT {{ {' . '.join(made)} }}\nWHERE {{\n"
        + "\n".join(where)
        + "\n}\n"
    )


TEMPLATES = {
    template.iri.iri[len(EX_NS) :]: template
    for template in (
        firm,
        sector,
        sector_input,
        household,
        government,
        central_bank,
        foreign_firm,
        bank,
        cell,
        person,
        region,
        industry,
        order,
        place,
        trader,
        market,
        day,
        occupation,
        edge,
        clock,
        link,
        junction,
        route,
        option,
        commuter,
        area,
    )
}
