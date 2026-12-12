"""Engine tests for skabm.datasets: populations drawn from facts."""

import io
import json
import os
import runpy
import subprocess
import sys

import numpy as np
import polars as pl
import pytest
from fastrdf import Model

from skabm import datasets
from skabm.datasets import generate, make_graph, read_facts, report
from skabm.shacl_repair import SHAPES

PREFIXES = """@prefix fact: <http://example.net/skabm/fact#> .
@prefix def: <urn:fastrdf_default:> .
@prefix ex: <http://example.net/skabm#> .
"""


def test_generation_draws_a_column_before_the_facts_conditioned_on_it():
    # two layers of facts: band by city, owners by band; city has no fact, so it is uniform
    facts = (
        PREFIXES
        + """
fact:young a fact:Share ; fact:among ex:Household ; fact:of def:band ; fact:value "young" ; fact:by def:city ;
    fact:tolerance 0.01 ; fact:at [ fact:equals "A" ; fact:target 0.8 ] , [ fact:equals "B" ; fact:target 0.2 ] .
fact:old_A a fact:Share ; fact:among ex:Household ; fact:of def:band ; fact:value "old" ; fact:target 0.2 ;
    fact:where [ fact:on def:city ; fact:equals "A" ] .
fact:owners a fact:Share ; fact:among ex:Household ; fact:of def:owner ; fact:value "true" ; fact:by def:band ;
    fact:tolerance 0.01 ; fact:at [ fact:equals "young" ; fact:target 0.3 ] , [ fact:equals "old" ; fact:target 0.7 ] .
"""
    )
    df = generate(facts, {"Household": 1000})["Household"]
    assert report(df, read_facts(facts))["ok"].all()
    assert df["owner"].dtype == pl.Boolean and df["city"].value_counts()[
        "count"
    ].to_list() == [500, 500]


WORK = (
    PREFIXES
    + """
fact:size a fact:Share ; fact:among ex:Firm ; fact:of def:size ; fact:value 3 ; fact:target 0.5 .
def:size fact:min 1 ; fact:max 3 .
fact:status a fact:Share ; fact:among ex:Household ; fact:of def:status ; fact:value "active" ; fact:target 0.5 .
fact:employment a fact:Link ; fact:among ex:Household ; fact:of def:employer ; fact:weight def:size ;
    fact:where [ fact:on def:status ; fact:equals "active" ] .
fact:ownership a fact:Link ; fact:among ex:Household ; fact:of def:owns ;
    fact:where [ fact:on def:status ; fact:equals "inactive" ] .
"""
)


def test_a_quoted_code_stays_text_and_a_number_stays_a_number():
    # INSEE codes are labels: "01001" must not become 1001.0, as the shapes keep them apart
    facts = (
        PREFIXES
        + """
fact:code a fact:Share ; fact:among ex:Commune ; fact:of def:code ;
    fact:at [ fact:value "01001" ; fact:target 0.5 ] , [ fact:value "64102" ; fact:target 0.5 ] .
fact:pop a fact:Share ; fact:among ex:Commune ; fact:of def:population ; fact:by def:code ;
    fact:at [ fact:equals "01001" ; fact:value 859 ; fact:target 1.0 ] ,
            [ fact:equals "64102" ; fact:value 51411 ; fact:target 1.0 ] .
"""
    )
    df = generate(facts, {"Commune": 2})["Commune"].sort("code")
    assert df["code"].to_list() == ["01001", "64102"]
    assert df["population"].to_list() == [859.0, 51411.0]
    assert report(df, read_facts(facts))["ok"].all()


def test_many_one_agent_groups_add_up_to_the_share():
    # mode by group, one agent each: rounding each to its likeliest value gives every one a car
    facts = (
        PREFIXES
        + """
fact:grp a fact:Share ; fact:among ex:Commuter ; fact:of def:grp ;
    fact:at """
        + " , ".join(f'[ fact:value "g{i}" ; fact:target 0.0025 ]' for i in range(400))
        + """ .
fact:mode a fact:Share ; fact:among ex:Commuter ; fact:of def:mode ;
    fact:at [ fact:value "car" ; fact:target 0.8 ] , [ fact:value "bus" ; fact:target 0.2 ] .
fact:g0 a fact:Share ; fact:among ex:Commuter ; fact:of def:mode ; fact:value "bus" ; fact:target 1.0 ;
    fact:where [ fact:on def:grp ; fact:equals "g0" ] .
"""
    )
    df = generate(facts, {"Commuter": 400})["Commuter"]
    assert df["grp"].n_unique() == 400  # 400 groups of one agent
    assert df["mode"].eq("car").mean() == pytest.approx(0.8, abs=0.05)  # 2.5 sd


def test_a_link_names_agents_of_its_template_class_in_proportion_to_their_weight():
    # firms of 1 and 3 persons; the 4 active households of 8 work for them, 1 and 3
    agents = generate(WORK, {"Household": 8, "Firm": 2})
    firms, households = agents["Firm"], agents["Household"]
    assert (
        firms["size"].to_list() in ([1, 3], [3, 1])
        and households["id"][0] == "Household_0"
    )
    work = (
        households.group_by("employer", "status")
        .len()
        .with_columns(
            size=pl.col("employer").replace_strict(
                firms["id"], firms["size"], default=None
            )
        )
    )
    assert (
        work.filter(pl.col("status") == "active")
        .select((pl.col("len") == pl.col("size")).all())
        .item()
    )
    assert work.filter(pl.col("status") == "inactive")["employer"].to_list() == [None]
    owned = households.filter(pl.col("status") == "inactive")[
        "owns"
    ]  # uniform: two each
    assert owned.value_counts()["count"].to_list() == [2, 2]


def test_a_seed_draws_the_same_population_in_every_process():
    code = (
        "import sys; from skabm.datasets import generate; "
        "print({c: d.to_dicts() for c, d in generate(sys.stdin.read(), {'Household': 40, 'Firm': 20}).items()})"
    )
    draws = {
        subprocess.run(
            [sys.executable, "-c", code],
            input=WORK,
            text=True,
            capture_output=True,
            check=True,
            env=os.environ | {"PYTHONHASHSEED": h},
        ).stdout
        for h in "0123"
    }
    assert len(draws) == 1 and "Firm_" in draws.pop()


def test_the_dvc_script_prints_the_error_of_each_population(monkeypatch, capsys):
    facts = (
        WORK
        + "fact:m a fact:Mean ; fact:among ex:Firm ; fact:of def:margin ; fact:target 0.5 ; fact:tolerance 0.01 .\n"
        "def:margin fact:min 0.0 ; fact:max 1.0 .\n"
    )
    monkeypatch.setattr("sys.stdin", io.StringIO(facts))
    monkeypatch.setattr(
        "sys.argv", ["datasets", "Firm=200,Household=400", "Firm=2,Household=3"]
    )
    runpy.run_path(datasets.__file__, run_name="__main__")
    whole, odd = json.loads(capsys.readouterr().out).values()
    assert (
        whole["facts_missed"] == whole["shares_agents_off"] == 0
        and whole["means_worst_relative_error"] < 0.02
    )
    assert (
        odd["shares_agents_off"] == odd["shares_rounding_floor"] == 0.5
    )  # half of 3 households


def ranged(fact: str, lo: int = 0, hi: int = 9) -> str:
    return (
        PREFIXES
        + f"fact:f a fact:Mean ; fact:among ex:Person ; fact:of def:income ; {fact} .\n"
        f"def:income fact:min {lo} ; fact:max {hi} .\n"
    )


def test_a_mean_the_uniform_already_has_leaves_it_uniform():
    # Jaynes: with no constraint the uniform has the most entropy; 0..9 averages 4.5
    df = generate(ranged("fact:target 4.5"), {"Person": 1000})["Person"]
    assert df["income"].value_counts()["count"].to_list() == [100] * 10


def test_a_mean_of_logs_makes_a_power_law():
    # most entropy under a fixed E[log x] on 1..1000: p(x) ~ x^w, a line in log-log
    df = generate(
        ranged("fact:log true ; fact:target 1.0", lo=1, hi=1000), {"Person": 1_000_000}
    )["Person"]
    counts = df.filter(pl.col("income") <= 20).group_by("income").len().sort("income")
    x, y = np.log(counts["income"].to_numpy()), np.log(counts["len"].to_numpy())
    assert np.corrcoef(x, y)[0, 1] < -0.9999
    assert abs(np.log(df["income"]).mean() - 1.0) < 1e-3


def test_a_mean_needs_a_range():
    with pytest.raises(ValueError, match="income"):
        generate(
            PREFIXES
            + "fact:f a fact:Mean ; fact:among ex:Person ; fact:of def:income ; fact:target 2.0 .",
            {"Person": 1},
        )


def test_the_shape_fails_the_facts_the_report_fails():
    facts = (
        PREFIXES
        + """fact:income a fact:Mean ; fact:among ex:Person ; fact:of def:income ; fact:by def:sex ;
    fact:at [ fact:equals "F" ; fact:target 2.5 ] , [ fact:equals "M" ; fact:target 2.0 ] .
fact:sexes a fact:Share ; fact:among ex:Person ; fact:of def:sex ;
    fact:at [ fact:value "F" ; fact:target 0.5 ] , [ fact:value "M" ; fact:target 0.4 ] .
"""
    )  # women 1..4 meet theirs, men 5..8 miss theirs; a collection without fact:by is about everyone
    df = pl.DataFrame(
        {
            "sex": ["F"] * 4 + ["M"] * 4,
            "income": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        }
    )
    world = Model()
    world.reads(
        facts
        + "".join(
            f'ex:p{i} a ex:Person ; def:sex "{s}" ; def:income {x} .\n'
            for i, (s, x) in enumerate(df.iter_rows())
        ),
        format="turtle",
    )
    world.reads(SHAPES, format="turtle", graph="urn:shapes")
    shacl = world.validate(shape_graph="urn:shapes")
    missed = report(df, read_facts(facts)).filter(~pl.col("ok"))["fact"]
    assert (
        {f.split("#")[1].strip(">") for f in shacl.results()["focus_node"]}
        == set(missed)
        == {"income.M", "sexes.M"}
    )


def test_make_graph_maps_a_population_that_meets_its_facts():
    world = make_graph(
        WORK
        + """
fact:alpha a fact:Share ; fact:among ex:Firm ; fact:of def:alpha ; fact:value 2.0 ; fact:target 1 .
fact:margin a fact:Share ; fact:among ex:Firm ; fact:of def:margin ; fact:value 0.1 ; fact:target 1 .
fact:psi a fact:Share ; fact:among ex:Household ; fact:of def:psi ; fact:value 0.9 ; fact:target 1 .
""",
        {"Household": 8, "Firm": 2},
    )
    assert world.validate(shape_graph="urn:shapes").conforms
    work = "PREFIX ex: <http://example.net/skabm#> PREFIX def: <urn:fastrdf_default:> SELECT ?f WHERE { ?h def:employer ?f . ?f a ex:Firm }"
    assert world.query(work).height == 4  # a link is an edge between two agents
