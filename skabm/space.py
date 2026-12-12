"""Where agents sit and who their neighbours are: an ``(id, neighbor)`` frame for
``template.links("neighbor")`` on a lattice, and, among points, the SPARQL UPDATE that
writes the same links from each cell's ``geometry``.

``geo_neighbors`` is GeoSPARQL; a world built as
``Model(indexing_options=IndexingOptions(geo=True))`` runs it 6-30x faster.  Which
areas a link touches is not stored at all: a rule reads it, ``dsl.intersects``.
``osm_links`` turns an Overpass answer into the road links and junctions of
``template.link`` and ``template.junction``.
"""

from __future__ import annotations

import itertools
import math

import polars as pl

from skabm.sparql import _PREFIXES


def moore_neighbors(agents: pl.DataFrame, torus: bool = False) -> pl.DataFrame:
    """``(id, neighbor)``: the up to eight *agents* one step away in ``x``, ``y`` or both,
    a Moore neighbourhood, bounded by the lattice's edges or, if *torus*, wrapped around
    them.  *agents* fill a square lattice, one per cell."""
    size = int(agents["x"].max()) + 1
    ids = agents.sort("x", "y")["id"]  # cell (x, y) is row x * size + y
    assert ids.len() == size * size, "moore_neighbors takes a full square lattice"

    def moved(axis: str, step: int) -> pl.Expr:
        to = pl.col(axis).cast(pl.Int64) + step
        return to % size if torus else to

    return pl.concat(
        agents.select("id", x=moved("x", dx), y=moved("y", dy))
        .filter(
            pl.col("x").is_between(0, size - 1) & pl.col("y").is_between(0, size - 1)
        )
        .select("id", neighbor=pl.lit(ids).gather(pl.col("x") * size + pl.col("y")))
        for dx, dy in itertools.product((-1, 0, 1), repeat=2)
        if dx or dy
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


# km/h and veh/h per lane when OSM says nothing: French speed defaults, MATSim's OSM
# reader (Horni, Nagel & Axhausen 2016) for capacities
_DEFAULTS = {
    "motorway": (110, 2000),
    "trunk": (90, 1800),
    "primary": (50, 1500),
    "secondary": (50, 1000),
    "tertiary": (50, 800),
    "unclassified": (40, 600),
    "residential": (30, 500),
    "living_street": (20, 300),
    "pedestrian": (10, 300),
    # only bus-designated service roads survive _access: bus lanes, and a lane if reopened
    "busway": (30, 1000),
    "service": (30, 1000),
}
_MAXSPEED = {
    "FR:urban": 50,
    "FR:rural": 80,
    "FR:zone30": 30,
    "FR:motorway": 130,
    "walk": 6,
}


def _speed(tags: dict, kind: str) -> float:
    raw = tags.get("maxspeed", "")
    if raw in _MAXSPEED:
        return _MAXSPEED[raw]
    number = raw.split()[0] if raw else ""
    if number.isdigit():
        return float(number) * (1.609 if "mph" in raw else 1)
    return _DEFAULTS[kind][0]


def _access(tags: dict, kind: str) -> tuple[bool, bool, bool]:
    """(cars may use it, buses may, it is a bus lane or bus-only)."""
    motor = tags.get("motor_vehicle", tags.get("motorcar", tags.get("vehicle")))
    closed = kind in ("busway", "pedestrian") or tags.get("access") in ("no", "private")
    car = motor in ("yes", "destination", "designated") if (closed or motor) else True
    if kind == "service" and "designated" not in (tags.get("bus"), tags.get("psv")):
        return False, False, False  # driveways and car parks are not the network
    bus = (
        car
        or tags.get("bus") in ("yes", "designated")
        or tags.get("psv") in ("yes", "designated")
    )
    lane = "designated" in tags.get("bus:lanes", "") or tags.get("busway") in (
        "lane",
        "opposite_lane",
    )
    return car, bus, (bus and not car) or lane


def osm_links(elements: list[dict]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """``template.link`` and ``template.junction`` frames from an Overpass answer's
    ``elements`` (``out body; >; out skel qt;``): a directed link per way segment between
    intersections, each way, and the junctions they join, in metres around their centre:
    the network's largest strongly connected part (``fastrdf:component``), so a trip
    between any two of its junctions has a path.

    A link's speed, lanes and access are OSM's tags, else ``_DEFAULTS``; one a bus may
    not use is no link.  ponytail: a Python walk over the ways, until fastrdf maps
    Overpass JSON itself and rules derive the segments.
    """
    where = {e["id"]: (e["lon"], e["lat"]) for e in elements if e["type"] == "node"}
    ways = [e for e in elements if e["type"] == "way"]
    seen: dict = {}
    for way in ways:
        for i, node in enumerate(way["nodes"]):
            seen[node] = seen.get(node, 0) + (
                2 if i in (0, len(way["nodes"]) - 1) else 1
            )
    lon0, lat0 = (sum(c) / len(where) for c in zip(*where.values()))

    def metres(lon: float, lat: float) -> tuple[float, float]:  # equirectangular
        return (lon - lon0) * 111_320 * math.cos(math.radians(lat0)), (
            lat - lat0
        ) * 110_574

    rows = []
    for way in ways:
        tags = way["tags"]
        kind = tags["highway"].removesuffix("_link")
        car, bus, busway = _access(tags, kind)
        if not bus:
            continue
        oneway = (
            tags.get("oneway") in ("yes", "true", "1")
            or (kind == "motorway" or tags.get("junction") == "roundabout")
            and tags.get("oneway") != "no"
        )
        reverse = tags.get("oneway") == "-1"
        lanes = float(tags.get("lanes", "0").split(";")[0] or 0) or (
            2 if kind == "motorway" else 1
        )
        lanes = lanes if oneway or reverse else max(1.0, lanes / 2)
        speed, per_lane = _speed(tags, kind), _DEFAULTS[kind][1]
        cut = (
            [0]
            + [i for i, n in enumerate(way["nodes"][1:-1], 1) if seen[n] > 1]
            + [len(way["nodes"]) - 1]
        )
        for a, b in itertools.pairwise(cut):
            chain = way["nodes"][a : b + 1]
            xy = [metres(*where[n]) for n in chain]
            length = max(sum(math.dist(p, q) for p, q in itertools.pairwise(xy)), 1.0)
            line = [f"{where[n][0]:.6f} {where[n][1]:.6f}" for n in chain]
            for src, dst, points in (
                [] if reverse else [(chain[0], chain[-1], line)]
            ) + ([] if oneway else [(chain[-1], chain[0], line[::-1])]):
                rows.append(
                    (
                        f"w{way['id']}_{a}_{src}",
                        str(src),
                        str(dst),
                        length,
                        length / (speed / 3.6),
                        lanes * per_lane,
                        float(car),
                        float(busway),
                        tags.get("name"),
                        kind,
                        f"LINESTRING({', '.join(points)})",
                    )
                )
    links = pl.DataFrame(
        rows,
        orient="row",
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
            "kind",
            "geometry",
        ],
    ).unique("id", maintain_order=True)
    used = pl.concat([links["src"], links["dst"]]).unique(maintain_order=True)
    junctions = pl.DataFrame(
        [
            (
                n,
                *metres(*where[int(n)]),
                f"POINT({where[int(n)][0]:.6f} {where[int(n)][1]:.6f})",
            )
            for n in used
        ],
        schema=["id", "x", "y", "geometry"],
        orient="row",
    )
    from fastrdf import Model  # a network's own, before any world

    from skabm import template

    network = Model()
    network.map(template.link, links.drop("kind"))
    parts = network.query(
        _PREFIXES
        + """SELECT ?n ?c WHERE { ?n fastrdf:component [ fastrdf:inversePredicate def:src ;
    fastrdf:predicate def:dst ; fastrdf:strong true ; fastrdf:componentId ?c ] }"""
    )
    largest = parts.group_by("c").len().sort("len", "c", descending=[True, False])
    core = (
        parts.filter(pl.col("c") == largest["c"][0])["n"]
        .str.extract(r"#(.+)>$")
        .implode()
    )
    return links.filter(pl.col("id").is_in(core)), junctions.filter(
        pl.col("id").is_in(core)
    )
