"""``skabm.player`` — engine tests: the Run / watch / replay contract, no model behind it."""

import ipywidgets as w
import numpy as np
import polars as pl
import pytest

from skabm.player import Player


def test_a_run_draws_every_step_then_the_slider_replays_it():
    drawn, finished = [], []
    player = Player(
        lambda: iter("abc"),
        lambda history, k: drawn.append(history[k]),
        pace=0.0,
        done=finished.append,
    )
    player.button.click()
    assert drawn == ["a", "b", "c"] and finished == [["a", "b", "c"]]
    assert (player.slider.max, player.slider.value, player.slider.disabled) == (
        2,
        2,
        False,
    )
    assert not player.button.disabled and player.button.description == "Run"
    player.slider.value = 0
    assert drawn[-1] == "a"


def test_one_step_leaves_nothing_to_replay():
    player = Player(lambda: iter("a"), lambda history, k: None, pace=0.0)
    player.button.click()
    assert player.slider.disabled and player.slider.max == 0


def test_a_failing_run_hands_the_controls_back():
    def play():
        yield "a"
        raise RuntimeError("the model died")

    drawn = []
    player = Player(play, lambda history, k: drawn.append(k), pace=0.0)
    player.button.click()  # outside a kernel the dispatcher logs the error
    assert (
        player.history == ["a"]
        and not player.button.disabled
        and player.slider.disabled
    )
    player.history = []
    player.slider.max, player.slider.value = 1, 1
    assert drawn == [0]  # a replay with no run behind it draws nothing


def test_fetch_reads_only_the_members_asked_for(tmp_path, monkeypatch):
    """``fetch`` opens a remote zip by range requests and keeps what it already has."""
    import io
    import zipfile

    import httpx

    from skabm import player

    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("deep/dir/wanted.csv", "a,b\n1,2\n")
        z.writestr("other.csv", "x" * 10_000)
    body, ranges = archive.getvalue(), []

    def serve(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            return httpx.Response(200, headers={"content-length": str(len(body))})
        start, end = map(int, request.headers["range"][6:].split("-"))
        ranges.append((start, end))
        return httpx.Response(206, content=body[start : end + 1])

    real = httpx.Client
    monkeypatch.setattr(
        player.httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(serve))
    )
    got = player.fetch("https://example.org/a.zip", ["wanted.csv"], tmp_path / "data")
    assert got["wanted.csv"].read_text() == "a,b\n1,2\n"
    assert ranges and not (tmp_path / "data" / "other.csv").exists()
    ranges.clear()
    player.fetch("https://example.org/a.zip", ["wanted.csv"], tmp_path / "data")
    assert ranges == []  # already there


def test_targets_are_queries_each_with_its_value_and_line():
    from skabm.player.sql import parse

    text = "-- a comment; with a semicolon\n(SELECT SUM(x) AS t\n FROM A WHERE y = 2) = 4;\n\nSELECT AVG(x) FROM A = -1.5"
    queries, asked, lines = parse(text)
    assert queries == [
        "SELECT SUM(x) AS t\n FROM A WHERE y = 2",
        "SELECT AVG(x) FROM A",
    ]
    assert asked.tolist() == [4.0, -1.5] and lines == [
        2,
        5,
    ]  # the last "=" is the value's
    for wrong, why in [
        ("(SELECT 1 FROM A) = five;", "line 1: no number"),
        ("\nSUM(x) = 4;", "line 2: a target is a query"),
        ("-- none", "no target"),
    ]:
        with pytest.raises(ValueError, match=why):
            parse(wrong)


def test_rdf_frames_give_each_class_its_own_columns():
    from skabm.player.sql import Targets

    targets = Targets("(SELECT SUM(x) FROM A) = 3;", {"A": {}, "B": {}})
    frame = pl.DataFrame(
        {"class": ["A", "A", "B"], "x": [1.0, 2.0, None], "y": [None, None, 5.0]}
    )
    assert list(targets.tables(frame)) == ["A"] and targets.tables(frame)[
        "A"
    ].columns == ["class", "x"]
    targets.name(frame)
    assert targets.read(frame).tolist() == [3.0] and targets.names == [
        "x"
    ]  # no AS: its column


def toy(params: dict):
    """Three steps of agents A, as JAX arrays: SUM(x) = 2k + 1, whatever j."""
    for t in range(3):
        yield {"x": t, "agents": {"A": {"x": np.array([2 * params["k"], 1.0])}}}


def page(targets: str):
    from skabm.player import Page

    return Page(
        [],
        toy,
        lambda steps: None,
        w.HTML(),
        free={"k": (0.5, 4.0), "j": (0.5, 4.0)},
        start={"k": 1.0, "j": 1.0},
        schema={"A": {"x": "a value"}},
        targets=targets,
        pace=0.0,
        tries=24,
    )


def test_fit_moves_the_sliders_its_targets_pin_then_runs_there():
    pytest.importorskip("black_it")
    shown = page("(SELECT SUM(x) AS total FROM A) = 4;")
    shown.fit.click()
    assert shown.sliders["k"].value == pytest.approx(1.5, rel=0.02)  # 2k + 1 = 4
    assert (
        shown.sliders["j"].value == 1.0 and "(j)" in shown.note.value
    )  # it moves nothing
    run = shown.played(shown.player.history)
    assert (
        len(run) == 3
        and "agents" not in run[-1]
        and run[-1]["values"] == pytest.approx([4.0], rel=0.02)
    )
    shown.sliders["k"].value = 2.0  # the other way round: tweak, Run, watch the targets
    shown.player.button.click()
    assert (
        shown.player.history[-1]["values"].tolist() == [5.0]
        and "total" in shown.reached.value
    )
    for targets, why in [
        ("(SELECT x FROM A) = 2;", "line 1: 2 row(s)"),
        ("(SELECT COUNT(x) FROM A) = 2;", "barely move any slider"),
    ]:
        refused = page(targets)
        refused.fit.click()
        assert refused.player.history == [] and why in refused.note.value


def test_the_rules_pane_shows_the_rules_the_sliders_act_on():
    from skabm.behaviour import labour_market
    from skabm.player.rules import pane

    text = pane(
        [labour_market.clock, labour_market.separations_openings], ["gamma"]
    ).data
    assert (
        "clock" not in text and "2. **separations_openings**" in text
    )  # numbered as they run
    assert r"{\color{orange} \gamma}" in text and text.count(r"\leftarrow") == 2
