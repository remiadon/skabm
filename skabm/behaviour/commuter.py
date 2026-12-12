"""Commuters, the routes and modes they choose among, and the road links they load.

Day-to-day route choice on perceived times (Horowitz 1984; Cascetta 1989), fastest paths
(Dijkstra 1959), pivot-point nested-logit mode shares (Koppelman 1983), daily replanning
(Horni, Nagel & Axhausen 2016), BPR link delays (Bureau of Public Roads 1964), and the
traffic an area's links carry.

Commuters are the agents: they draw, replan and remember their base period, and drivers
what each link took (``perceived``).  The rest is derived from them (``dsl.derived``): an
option per commuter and mode and a route per option (``template.KEY``), each car or bus
route a fastest path between the junctions its commuter's trip starts and ends at, the
streets cars may drive, times, shares and loads.  A closure is a fact, ``closed`` on a link
or an area, whose streets cars park and walk.  ``make_graph`` draws a commuter's home, work,
the junctions in them and the census mode; ``option_census`` gives its options their pair's
census shares, the pivot's base.
"""

from __future__ import annotations

import sympy as sp
from sympy.stats import Uniform

from skabm.dsl import (
    Agents,
    coalesce,
    count,
    distance,
    gather,
    intersects,
    pick,
    running_sum,
    shortest,
    sum_over,
    sum_where,
    total,
    total_by,
)
from skabm.template import MODES

Route, Option, Commuter = Agents("Route"), Agents("Option"), Agents("Commuter")
Link, Area, Place = Agents("Link"), Agents("Area"), Agents("Place")
bus_factor, theta, anchor, mu, replan = sp.symbols("bus_factor theta anchor mu replan")
walk_reach, bike_reach = sp.symbols("walk_reach bike_reach")
peak_factor, demand, bpr_alpha, bpr_beta = sp.symbols(
    "peak_factor demand bpr_alpha bpr_beta"
)
learn, bus_wait, walk_speed, bike_speed, detour, short_trip = sp.symbols(
    "learn bus_wait walk_speed bike_speed detour short_trip"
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
    learn: 0.5,  # unsourced: this morning's weight in what drivers believe a link takes
    bus_wait: 480.0,  # unsourced: seconds at the stop, half a typical headway
    walk_speed: 1.3,  # unsourced: metres per second on foot
    bike_speed: 4.2,  # unsourced: metres per second by bike
    detour: 1.3,  # unsourced: street over crow-fly metres, for a ride or a walk
    short_trip: 500.0,  # unsourced: crow-fly metres a ride or a walk is at least
}


def _leg(route):
    """Seconds on each link of *route*: a car in this morning's congestion (free flow before
    any load), on foot where cars may not drive; a bus slower by bus_factor, at free flow
    on a bus lane."""
    loaded = coalesce(route.via.time, route.via.t0)
    car = sp.Piecewise(
        (loaded, route.via.drive > 0), (route.via.length / walk_speed, True)
    )
    bus = sp.Piecewise((route.via.t0, route.via.busway > 0), (loaded, True))
    return sp.Piecewise(
        (car, sp.Eq(route.mode, MODES["car"])), (bus_factor * bus, True)
    )


# skabm: a street cars may drive now: open to them (OSM), neither closed by name nor in a
# closed area (GeoSPARQL)
in_closed = sum_where(Area, intersects(Link.geometry, Area.geometry), Area.closed)
link_drive = {
    Link.drive: sp.Piecewise(
        (0, (coalesce(Link.closed, 0) > 0) | (in_closed > 0)), (Link.car, True)
    )
}
# Horowitz (1984) TR-B 18(1); Cascetta (1989) TR-B 23(1): what drivers believe a link
# takes, this morning's time weighed into what they believed (at first, the time itself)
link_perceived = {
    Link.perceived: coalesce(
        learn * Link.time + (1 - learn) * Link.perceived, Link.time, Link.t0
    )
}
# skabm: what a car pays to enter a link: its perceived time where cars may drive, the walk
# where they may not, so a drive to a closed area parks at its edge and walks in
link_cost = {
    Link.cost: sp.Piecewise(
        (coalesce(Link.perceived, Link.t0), Link.drive > 0),
        (Link.length / walk_speed, True),
    )
}
start, end = Route.commuter.origin, Route.commuter.destination
# Dijkstra (1959) Numer. Math. 1: a car's path, the fastest by what drivers believe
car_path = {
    Route.via: sp.Piecewise(
        (shortest(start, end, Link.cost), sp.Eq(Route.mode, MODES["car"])),
        (sp.nan, True),
    )
}
# Dijkstra (1959) Numer. Math. 1: a bus's, the fastest at free flow on any street
# ponytail: derived again each tick though it never changes; a derivation kept until its
# inputs change would keep it
bus_path = {
    Route.via: sp.Piecewise(
        (shortest(start, end, Link.t0), sp.Eq(Route.mode, MODES["bus"])),
        (sp.nan, True),
    )
}
ride = detour * sp.Max(distance(start.geometry, end.geometry), short_trip)
# skabm: seconds off the road network: a bus's wait, a ride or a walk as the crow flies
# times a detour
route_extra = {
    Route.extra: sp.Piecewise(
        (bus_wait, sp.Eq(Route.mode, MODES["bus"])),
        (ride / bike_speed, sp.Eq(Route.mode, MODES["bike"])),
        (ride / walk_speed, sp.Eq(Route.mode, MODES["walk"])),
        (0, True),
    )
}
# Horowitz (1984) TR-B 18(1); Cascetta (1989) TR-B 23(1)
route_time = {
    Route.time: Route.extra + sum_over(Route.via, _leg(Route)),
    Route.open: sp.Piecewise(
        (1, (Route.mode >= MODES["bike"]) | (sum_over(Route.via, 1) > 0)), (0, True)
    ),
}
# skabm: the commuters drawn on the trip's home-work pair whom the census puts on the
# option's mode, none where the mode cannot make the trip: a census walk of 25 km is a
# home-worker's or a second home's, not an option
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
        (sum_where(Commuter, pair & sp.Eq(Commuter.mode, Option.mode), 1), reachable),
        (0, True),
    )
}
# Koppelman (1983) J. Transp. Eng. 109(4): the observed share the pivot starts from
option_share0 = {
    Option.share0: sp.Piecewise(
        (
            Option.census / total_by(Option.commuter, Option.census),
            total_by(Option.commuter, Option.census) > 0,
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
base = coalesce(Option.s0, Option.s)  # today's, before a base period was kept
weight = sp.Piecewise(
    (Option.share0 * (Option.s / base) ** mu, (Option.s > 0) & (base > 0)),
    (0, True),
)
# Koppelman (1983) J. Transp. Eng. 109(4); Daly, Fox & Tsang (2005): anchored, the
# observed share itself
option_share = {
    Option.share: sp.Piecewise(
        (Option.share0, anchor > 0),
        (
            weight / total_by(Option.commuter, weight),
            total_by(Option.commuter, weight) > 0,
        ),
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
route_cum = {Route.cum: running_sum(Route.mode, Route.prob, Route.commuter)}
# skabm: the real commuters each drawn one stands for, the places' over those drawn
commuter_weight = {Commuter.weight: total(Place.commuters) / count(Commuter)}
# skabm: the draw deciding today's replanning and route
commuter_draw = {Commuter.u: Uniform("u", 0, 1)}
draw = sp.Piecewise(
    (Commuter.u / replan, Commuter.u < replan),
    ((Commuter.u - replan) / (1 - replan), True),
)
# Horni, Nagel & Axhausen (2016), The Multi-Agent Transport Simulation MATSim
route_choice = {
    Commuter.route: coalesce(
        pick(
            Route,
            sp.Eq(Route.commuter, Commuter)  # its own routes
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
# Bureau of Public Roads (1964), Traffic Assignment Manual: the cars, not those parked and
# walking a closed street
cars = sum_over(Route.via, sp.Piecewise((Route.load, sp.Eq(Route.mode, 0)), (0, True)))
link_load = {
    Link.flow: sp.Piecewise((cars * peak_factor * demand, Link.drive > 0), (0, True))
}
bpr_delay = {
    Link.time: Link.t0 * (1 + bpr_alpha * (Link.flow / Link.capacity) ** bpr_beta)
}
# skabm: the exposure an old town's foundations feel, on the links the area intersects
area_traffic = {
    Area.vkt: sum_where(
        Link, intersects(Link.geometry, Area.geometry), Link.flow * Link.length
    )
    / 1000
}
