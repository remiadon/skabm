"""Poledna et al. (2023) — every number here is the paper's, nothing is invented.

Paper: "Economic forecasting with an agent-based model."
       European Economic Review 151, 104306.  Austria, reference quarter 2010:Q4.

Covered: the quarter's (``worlds.POLEDNA``) own defaults are the values the ``poledna_params``
fixture cites, one for every placeholder.  The population (census activity shares, Section
4.1.1; IO-table coefficients, Section 4.1.2) is generated from the facts file
research/facts_calibration/facts/poledna.ttl on notebooks/poledna.ipynb.
"""

from __future__ import annotations

from worlds import POLEDNA

from skabm.behaviour import defaults
from skabm.behaviour.household import TOTAL_DEPOSITS
from skabm.dsl import _Rule


def test_default_rules_carry_the_cited_values(poledna_params):
    """Every parameter the default rules read defaults to the paper's number, and no
    cited value goes unread: D^H seeds the starting wealth (``household.opening_balance``)."""
    read = set().union(*(_Rule(r).parameters() for r in POLEDNA))
    assert read | {"total_deposits"} == set(poledna_params)
    assert {k: defaults()[k] for k in read} == {k: poledna_params[k] for k in read}
    assert poledna_params["total_deposits"] == TOTAL_DEPOSITS
