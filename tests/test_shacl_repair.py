"""Engine tests for skabm.shacl_repair: facts as SHACL shapes, repaired as a MILP."""

from graphlib import CycleError

import pytest
from fastrdf import Model

from skabm.shacl_repair import SHAPES, Fact, apply, facts, repair

PREFIXES = """@prefix fact: <http://example.net/skabm/fact#> .
@prefix ex: <http://ex/> .
"""
INCOME = (
    PREFIXES
    + """fact:income a fact:Mean ; fact:among ex:Person ; fact:of ex:income ; fact:by ex:sex ;
    fact:tolerance 0.1 ; fact:at [ fact:equals "F" ; fact:target {F} ] , [ fact:equals "M" ; fact:target {M} ] .
"""
)


def world(facts: str, incomes=(1, 2, 3, 4, 5, 6, 7, 8)) -> Model:
    """Four women then four men, with these incomes, and the facts."""
    people = "".join(
        f'ex:p{i} a ex:Person ; ex:sex "{"FM"[i // 4]}" ; ex:income {x}.0 .\n'
        for i, x in enumerate(incomes)
    )
    m = Model()
    m.reads(facts + people, format="turtle")
    m.reads(SHAPES, format="turtle", graph="urn:shapes")
    return m


def incomes(m: Model) -> list:
    return sorted(
        m.query("PREFIX ex: <http://ex/> SELECT ?x WHERE { ?p ex:income ?x }")["x"]
    )


def test_the_fewest_moves_meet_the_facts_and_keep_the_values():
    # women 1..4 average 2.5; 3.0 takes one swap of two cards apart (3 for 5, or 4 for 6)
    m = world(INCOME.format(F=3.0, M=6.0))
    moves = repair(m, "urn:shapes")
    apply(m, moves)
    assert m.validate(shape_graph="urn:shapes").conforms
    assert moves.height == 2 and moves["property"].to_list() == ["http://ex/income"] * 2
    assert incomes(m) == list(range(1, 9))
    assert repair(m, "urn:shapes").is_empty()  # a graph that conforms is left alone


def test_repeated_values_keep_their_counts():
    # five 1s and three 9s: men averaging 7 must take all three 9s
    m = world(INCOME.format(F=1.0, M=7.0), (9, 1, 9, 1, 1, 9, 1, 1))
    apply(m, repair(m, "urn:shapes"))
    assert (
        m.validate(shape_graph="urn:shapes").conforms
        and incomes(m) == [1] * 5 + [9] * 3
    )


def test_an_unreachable_mean_comes_as_close_as_it_can():
    # women at 8 is beyond 6.5, the most four of the cards average: they take 5..8
    m = world(INCOME.format(F=8.0, M=2.5))
    apply(m, repair(m, "urn:shapes"))
    assert m.validate(shape_graph="urn:shapes").results()["value"].to_list() == [6.5]


def test_two_properties_conditioning_each_other_are_refused():
    m = world(
        PREFIXES
        + """
fact:a a fact:Share ; fact:among ex:Person ; fact:of ex:income ; fact:value 1 ; fact:target 0.5 ;
    fact:where [ fact:on ex:sex ; fact:equals "F" ] .
fact:b a fact:Share ; fact:among ex:Person ; fact:of ex:sex ; fact:value "F" ; fact:target 0.5 ;
    fact:where [ fact:on ex:income ; fact:equals 1 ] .
"""
    )
    with pytest.raises(CycleError):
        repair(m, "urn:shapes")


def test_the_shapes_compare_numbers_and_fail_nodes_outside_a_range():
    # the share holds (3 matches 3.0 as a number); only the range fails, on 8
    m = world(
        PREFIXES
        + """fact:threes a fact:Share ; fact:among ex:Person ; fact:of ex:income ; fact:value 3 ;
    fact:target 0.125 .
ex:income fact:min 0 ; fact:max 7 .
"""
    )
    assert m.validate(shape_graph="urn:shapes").results()["value"].to_list() == [8.0]


def test_a_collection_is_its_members_expanded():
    got = sorted(
        facts(world(INCOME.format(F=6.5, M="25e-1")), "urn:shapes"),
        key=lambda f: f.name,
    )  # a decimal, a double
    assert got == [
        Fact(
            f"http://example.net/skabm/fact#income.{s}",
            "Mean",
            "http://ex/Person",
            "http://ex/income",
            t,
            tolerance=0.1,
            where=(("http://ex/sex", s),),
        )
        for s, t in (("F", 6.5), ("M", 2.5))
    ]
