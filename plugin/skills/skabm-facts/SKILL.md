---
name: skabm-facts
description: Writing stylized facts about a population (means and shares of agents' columns, per group, with a target, a tolerance and a source) as a Turtle file in the vocabulary of skabm/shacl_repair.ttl, from what a user states or from published sources scouted on request (INSEE, Eurostat, a paper's tables). The file is what people review and agree on before make_graph() draws a population from it alone, or skabm.shacl_repair repairs a mapped population to it. Use when the user states facts about a population, asks to find the figures a population should match, or a DVC stage asks for a facts file. skabm-simulation loads it for its populations.
---

# skabm-facts: from a description to a facts graph

A facts file is the population's specification: each published figure the agents must
match, where it comes from, and how it was read. People audit and agree on the file, then
`generate(facts, n_agents)` draws a population from it with no other input, or
`skabm.shacl_repair.repair` repairs a mapped population to it. No code is written to produce it, and none
to use it: you read the sources and write the Turtle, so the file must say everything a
population needs.

## The vocabulary

Read `skabm/shacl_repair.ttl` first. Its header is the whole language:

- `fact:Mean` (with `fact:log true`, of the log) or `fact:Share` (of agents whose
  `fact:of` is `fact:value`), over the agents of `fact:among` meeting every
  `fact:where [ fact:on def:<column> ; fact:equals "<value>" ]`.
- `fact:target`, `fact:tolerance` in the statistic's units (the published rounding or
  interval, `0.0` when the source gives none), `dct:source` the page the figure is on.
- A **collection** for many figures from one table: a named node with what they share
  (`fact:by def:<column>` for the column they are about) and one `fact:at` member per
  figure, `[ fact:equals "<by value>" ; fact:target ... ]`, or `fact:value` when the
  members differ by value (shares of each band), or both.

Columns are the agents' (`def:<column>`), classes `ex:<Class>` (skabm's templates: Firm,
Household, ...), every class of the population in one file. Take the names from the user's
agents or the request. Since `generate` reads nothing else:

- **Name every value** of a categorical column, its shares summing to 1: a value no fact
  names is never drawn. A boolean is `fact:value "true"`; `false` is implied.
- **Numbers unquoted** (`fact:value 0.146`), labels quoted (`"CPA_C19"`, `"25-39"`, a code
  such as `"64102"`): `generate` keeps a quoted value as text.
- **A mean's column declares its range**, `def:size fact:min 1 ; fact:max 100000 .`
  (integers when both bounds are), from the source or, labelled unsourced, a safe bound.
  Within it, generation spreads values as evenly as the facts allow (most entropy): a
  mean gives a geometric shape, a mean of logs a power law, so state a mean of logs only
  when the source gives one.
- **A value every agent of a group has** (an industry's coefficient) is a share of 1:
  `[ fact:equals "CPA_B" ; fact:value 275227.5 ; fact:target 1.0 ]`.
- **Things that are as they are, not drawn** (the places commuters name, a table's
  industries, one agent per code) are plain individuals, not facts: `ex:64102 a ex:Place ;
  def:name "Bayonne" ; def:population 53312.0 ; def:geometry "POLYGON(...)"^^geo:wktLiteral .`,
  their id the code the drawn agents' columns name (`fact:equals "64102"`), one `#` line
  above them giving each column's source. `make_graph` reads them as they are.
- **A categorical column a rule compares to numbers** (a commuter's `def:mode`, read
  against a route's) takes the rule module's codes (`MODES`: 0 car, 1 bus, 2 bike, 3 walk),
  stated in the header.
- **A link column** (a template field naming another class's agents, a household's
  `employer`) is a `fact:Link`: `fact:among ex:Household ; fact:of def:employer ;
  fact:weight def:size ; fact:where [ fact:on def:status ; fact:equals "active" ]`, each
  agent meeting the conditions naming one firm in proportion to its size, the others none.
  A link to nodes the facts do not draw (a road network's junctions, in the world
  `make_graph` is given) adds `fact:within def:home`: one lying in the place the agent's
  `home` names (its outline, or the nearest to a place given as a point).

## Writing it

1. **Each figure as a formula, first.** "60% of women in care" is P(care | F) or
   P(F | care); a mean is per person or per household, monthly or yearly, in which unit.
   With a user present, write each back and get a yes. Run headless (`claude -p`, a DVC
   stage), the prompt is the agreed description: never ask, decide, and say so in the file.
2. **Scouting**: search the official source, and give the page's URL as `dct:source`.
   Prefer the table a paper cites. A figure you cannot find is not invented: leave it out
   and say which.
3. **Tables**: read local files, or download one into a scratch folder, and compute the
   figures with a throwaway `uv run python` snippet (polars). The snippet is not kept:
   the file is the record, so its comment says enough to redo the computation.
4. **Comments carry the audit.** A `#` line above each node or collection says how the
   figure was made whenever it is not read straight off the source: an aggregation (200 m
   squares summed to 20 km cells), a proxy (adults' age bands for households'), a copy
   (55-64's rate used for 65+), a mismatch (the log of a mean given for a mean of logs).
   A figure the user gives without a source is `# unsourced: the user's`.
5. **The study's scope, first.** A population is drawn for a question about a study
   area (a polygon, a list of communes, the area a model's network covers): keep only the
   agents the question can see, the trips with an end in the area or a crow-fly line
   through it, and say the rule and its count in the header. A Biarritz-to-Biarritz walk
   says nothing about Bayonne's old town; a Tarnos-to-Anglet drive crosses it.
6. **Fewer facts.** A figure earns its line by changing the population. State a group's
   figures only where they place at least N agents differently from the broader figure
   (France's, the industry's) that holds for the groups left unstated, with N and what the
   rest differ by in the header; leave out a figure the others imply.  Never round a
   group's shares: they must sum to 1, or generation fights the rounding.  Facts that
   disagree (census rates implying 65% owners against Filosofi's 59%) cannot all hold:
   keep the direct measure of the column, leave the proxy out, and say which and why.
7. **Check** that it parses, says what you meant, and generates (headless, from a
   scratch copy of the file):
   `uv run python -c "from skabm.datasets import generate, read_facts, report; t = open('<path>').read(); print(report(generate(t, {'Household': 1000}), read_facts(t)))"`, one count per class.

Write to the path asked for, or keep the Turtle in the conversation and pass it to
`generate` as a string. Headless and asked to print it (a DVC stage redirects your
answer into the file), your final message is the Turtle itself: no code fence, no prose.

```turtle
@prefix fact: <http://example.net/skabm/fact#> .
@prefix def:  <urn:fastrdf_default:> .
@prefix ex:   <http://example.net/skabm#> .
@prefix dct:  <http://purl.org/dc/terms/> .

# Filosofi 2019: owner households (men_prop) / households (men), 200 m squares summed per 20 km cell
fact:owners_by_cell a fact:Share ;
    fact:among ex:Household ; fact:of def:owner ; fact:value "true" ; fact:by def:home ;
    fact:tolerance 0.0 ; dct:source <https://www.insee.fr/fr/statistiques/7655475> ;
    fact:at [ fact:equals "cell_3_45" ; fact:target 0.61 ] ,
            [ fact:equals "cell_3_46" ; fact:target 0.57 ] .

# unsourced: the user's
fact:income_women a fact:Mean ;
    fact:among ex:Person ; fact:of def:income ;
    fact:where [ fact:on def:sex ; fact:equals "F" ] ;
    fact:target 2.8 ; fact:tolerance 0.05 .
```
