With the skabm-facts skill, print the facts the households of metropolitan France are
generated from.

Agents: ex:Household, with columns
- `home`: a 20 km cell, `cell_<x>_<y>`, x and y the easting and northing (EPSG:3035,
  metres) in a Filosofi square's `idcar_200m` code, floor-divided by 20,000;
- `band`: the household's age band, one of `25-39`, `40-54`, `55-64`, `65-79`, `80+`;
- `owner`: true when the household owns its home.

Facts, from Filosofi alone:
- the share of households in each cell;
- in France, the share of households in each age band and the share of owner households;
- in a cell, its age band shares, and its owner share, only where they place at least 1,000
  households differently from France's: elsewhere France's figures hold.  Say in the file
  how many cells that keeps and the share of households the others differ by.

Left out, because they disagree with Filosofi and are weaker: the census owner rates by age
band (employed persons, not households; 65+ copied from 55-64) and
notebooks/france_housing.ipynb's national 58% (no source).  Say so in the file.

Data: INSEE Filosofi 2019 200 m squares, notebooks/data/insee/carreaux_200m_met.csv
(`men` households, `men_prop` owner households, `ind_25_39` ... `ind_80p` individuals by
age).
