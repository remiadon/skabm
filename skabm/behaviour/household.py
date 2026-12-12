"""Households: what they earn and what they spend.

- Income from a wage, else a dividend on the firm owned, else a benefit; consumption from
  a propensity to consume out of expected income: Poledna et al. (2023), European
  Economic Review 151, 104306, eqs. 40, 49, 50.
"""

from __future__ import annotations

import polars as pl
import sympy as sp

from skabm.behaviour.learning import expect
from skabm.dsl import Agents, coalesce, fill, mean, total

Household, Firm = Agents("Household"), Agents("Firm")
dividend_ratio, benefit_replacement = sp.symbols("dividend_ratio benefit_replacement")
vat_rate, total_deposits = sp.symbols("vat_rate total_deposits")

PARAMETERS = {
    benefit_replacement: 0.3586,  # θ^UB, Poledna et al. (2023) Table 2
    total_deposits: 222_933.2e6,  # D^H, Poledna et al. (2023) Table 2; rescale to the population
}

# Poledna et al. (2023) eq. 49
earned = coalesce(
    Household.employer.w_bar,
    dividend_ratio * sp.Max(Household.owns.profit, 0),
    benefit_replacement * mean(Firm.w_bar),
)
income_by_status = {Household.income: earned}
# Poledna et al. (2023) eqs. 40, 50
spent = (
    Household.psi
    * Household.income
    * (1 + expect("SUM", "Household", "income"))
    / (1 + vat_rate)
)
propensity_consumption = {Household.wealth: Household.wealth + Household.income - spent}


# Poledna et al. (2023) §5.2: the households' deposits, shared in proportion to income
opening_wealth = {
    Household.wealth: total_deposits * Household.income / total(Household.income)
}
# the households' opening balance where the data gives none: eq. 49 on the opening firms,
# then the deposits
opening_balance = [fill(income_by_status), fill(opening_wealth)]


def ownership(
    households: pl.DataFrame,
    firms: pl.DataFrame,
    ratio: float = 0.03,  # unsourced: investor share of households, Poledna et al. (2023) §3.2
) -> pl.DataFrame:
    """*households* with ``owns`` filled in: the firm in row j owned by the household in
    row floor(j / ratio), unless the data already names the firm's owner or gives that
    household a firm.

    ponytail: one firm per household (``owns`` is a single link); with ratio > 1 the
    later firms of a household stay unowned.
    """
    if "owns" not in households.columns:
        households = households.with_columns(owns=pl.lit(None, pl.String))
    taken = set(households["owns"].drop_nulls())
    rows = households.height
    pairs = {}
    for j, owned in enumerate(firms["id"]):
        i = int(j // ratio)
        if owned not in taken and i < rows:
            pairs.setdefault(i, owned)
    assigned = pl.Series([pairs.get(i) for i in range(rows)], dtype=pl.String)
    return households.with_columns(owns=pl.coalesce("owns", assigned))
