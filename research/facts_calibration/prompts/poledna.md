With the skabm-facts skill, print the facts Austria's agents in 2010 are generated from
(Poledna et al. 2023, §4.1; chapter 0 of notebooks/poledna.ipynb).

Agents: ex:Firm, one per enterprise, with columns
- `industry`: its product in Eurostat's symmetric input-output table (naio_10_cp1700,
  coded as there, `CPA_C19`), for the products business demography (bd_9bd_sz_cl_r2)
  counts enterprises in, a product group's NACE activities summed (CPA_C31_32 = C31 + C32);
- `size`: persons employed, a whole number from 1 to 100,000 (an unsourced bound);
- `alpha`, `w_bar`, `delta`, `tech_share`, `margin`: Poledna §4.1.2's coefficients of its
  industry, the same for every enterprise of the industry, and `price`, 1 for all.

ex:Household, with `status` (active, inactive, investor), `psi`, and the links `employer`
(active households, in proportion to the firm's size) and `owns` (investors, one firm each).
ex:Government with `purchase_sector` and `tax_rate`; ex:ForeignFirm with `source_industry`;
ex:CentralBank with `policy_rate`, `inflation_target` and `prev_price`.

Facts, Austria 2010 (business demography: the nearest year with a figure):
- the share of enterprises in each industry (active enterprises, V11910);
- the mean size in each industry (persons employed V16910 over active enterprises);
- each industry's coefficients from the IO table in millions of EUR: `alpha` output P1
  per person employed (EUR), `w_bar` wages D1 per person employed (EUR a year), `delta`
  depreciation P51C over output, `tech_share` intermediate consumption P2_ADJ over output.
- `margin`: 1 - (1 + tau^SIF) w_bar / alpha - delta - tech_share, tau^SIF from Table 2;
- households: the census's active (4,729,215) and inactive (4,130,385) of §4.1.1, and one
  investor per enterprise (§3.2); psi from Table 2;
- governments and foreign buyers: the industry they buy from, in proportion to its output P1
  (unsourced: standing in for the final demand columns); tau^INC from Table 2;
- the central bank: pi* from Table 2, an opening policy rate of 0.009 and last quarter's price
  level 1 (both unsourced).
