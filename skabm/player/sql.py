"""Targets written in SQL, and the sliders fitted to them by black-it.

A target is a query giving one number on a step's agents, then the value to reach:
``(SELECT ... AS name FROM <class> [WHERE ...]) = value;``.  ``Targets`` reads them on a
step; ``pick`` finds the sliders the targets can pin, ``search`` fits those."""

import contextlib
import html
import io
import itertools
import math
import re
import warnings
from collections.abc import Callable, Iterator

import anywidget
import numpy as np
import polars as pl
import traitlets

from skabm.player.rules import text
from skabm.template import SCHEMA

FORM = "(SELECT ... FROM <table>) = value;"
# ponytail: targets pin sliders a 10% nudge moves by 0.1% (elasticity 0.01), none of whose
# mixes leaves them still (condition number <= 100; labour: 3, 8 pinned, 279-644 not).
STILL, CONDITION = 0.01, 100


class SQLEditor(anywidget.AnyWidget):
    """A SQL box completing keywords, tables and columns with their meaning (*schema*:
    ``{table: {column: meaning}}``): CodeMirror from esm.sh, whose modules share one copy of
    CodeMirror's own, its completions in the page's body (widget boxes would clip them); a
    plain text box when the browser cannot load it."""

    _esm = """
    export default {
      async render({ model, el }) {
        const schema = Object.fromEntries(Object.entries(model.get("schema")).map(([table, columns]) =>
          [table, Object.entries(columns).map(([label, info]) => ({ label, info, type: "property" }))]));
        try {
          const [{ EditorView, basicSetup }, { sql }, { tooltips }] = await Promise.all([
            import("https://esm.sh/codemirror@6.0.2"), import("https://esm.sh/@codemirror/lang-sql@6.10.0"),
            import("https://esm.sh/@codemirror/view@^6.0.0")]);
          new EditorView({ doc: model.get("value"), parent: el, extensions: [
            basicSetup, tooltips({ parent: document.body }),
            sql({ schema, defaultTable: Object.keys(schema)[0], upperCaseKeywords: true }),
            EditorView.lineWrapping, EditorView.updateListener.of((update) => {
              if (update.docChanged) { model.set("value", update.state.doc.toString()); model.save_changes(); }
            })] });
        } catch (error) {
          el.append(Object.assign(document.createElement("textarea"), { value: model.get("value"), rows: 8,
            oninput: (event) => { model.set("value", event.target.value); model.save_changes(); } }));
        }
      },
    };
    """
    _css = """
    .cm-editor { border: 1px solid #c8c6bf; font-size: 12px; max-height: 24em; background: white; }
    .cm-scroller { overflow: auto; }
    textarea { width: 100%; font-family: monospace; font-size: 12px; }
    """
    value = traitlets.Unicode("").tag(sync=True)
    schema = traitlets.Dict().tag(sync=True)


def columns(klass: str, names: list | None = None, **extra: str) -> dict[str, str]:
    """The fields *names* of *klass* (every one by default), each with its meaning in
    ``template.SCHEMA``, and the *extra* columns a page adds: one table of a page's schema."""
    return {
        **{name: SCHEMA[klass][name][1] for name in (names or SCHEMA[klass])},
        **extra,
    }


def parse(text: str) -> tuple[list[str], np.ndarray, list[int]]:
    """Each target of *text*: a query giving one number, ``=``, the value to reach, ``;``
    (``--`` starts a comment).  Their queries, the values asked, the line each starts on."""
    code = re.sub(r"--[^\n]*", "", text)  # comments out, line breaks kept
    queries, values, lines, at = [], [], [], 0
    for statement in code.split(";"):
        line = code[: at + len(statement) - len(statement.lstrip())].count("\n") + 1
        at += len(statement) + 1
        if not statement.strip():
            continue
        query, _, value = statement.rpartition("=")  # the last "=" is the equation's
        query = query.strip()
        if query.startswith("(") and query.endswith(")"):
            query = query[1:-1].strip()
        try:
            values.append(float(value))
        except ValueError:
            raise ValueError(
                f"line {line}: no number after its last '=' ({FORM})"
            ) from None
        if not query.upper().startswith("SELECT"):
            raise ValueError(f"line {line}: a target is a query, {FORM}")
        queries.append(query)
        lines.append(line)
    if not queries:
        raise ValueError(f"no target: write one, {FORM}")
    return queries, np.array(values), lines


class Targets:
    """The targets of *text*, read on a step's agents: JAX arrays (``{class: {field:
    array}}``) or an RDF frame (a row per agent, its class in ``class``), from the tables
    of *schema* the queries name."""

    def __init__(self, text: str, schema: dict):
        self.queries, self.asked, self.lines = parse(text)
        self.schema, self.names = schema, None

    def tables(self, agents) -> dict:
        found = {}
        for name in self.schema:
            if not any(re.search(rf"\b{name}\b", query) for query in self.queries):
                continue
            # RDF: the class's rows, its own fields
            if isinstance(agents, pl.DataFrame):
                rows = agents.filter(pl.col("class") == name)
                found[name] = rows[
                    [c for c in rows.columns if rows[c].null_count() < rows.height]
                ]
            else:
                found[name] = pl.DataFrame(
                    {k: np.asarray(v) for k, v in agents[name].items()}
                )
        return found

    def read(self, agents) -> np.ndarray:
        tables = pl.SQLContext(self.tables(agents))
        return np.array(
            [tables.execute(q, eager=True).item() for q in self.queries], dtype=float
        )

    def name(self, agents) -> None:
        """Names each target by its AS (else its line) once its query gives one number on
        *agents*; or raises why not, naming its line."""
        tables, self.names = pl.SQLContext(self.tables(agents)), []
        for query, line in zip(self.queries, self.lines):
            try:
                result = tables.execute(query, eager=True)
            except pl.exceptions.PolarsError as error:  # its first line, not its plan
                raise ValueError(f"line {line}: {str(error).splitlines()[0]}") from None
            if result.shape != (1, 1):
                raise ValueError(
                    f"line {line}: {result.height} row(s) of {result.width} "
                    "column(s): aggregate the rows (SUM, AVG, ...) into one number"
                )
            if not isinstance(result.item(), int | float) or math.isnan(result.item()):
                raise ValueError(
                    f"line {line}: {result.item()!r} is not a number (empty WHERE?)"
                )
            self.names.append(
                result.columns[0] if result.columns[0] != "literal" else f"line {line}"
            )


def _scale(asked: np.ndarray) -> np.ndarray:  # every target weighs the same
    return np.where(asked != 0, np.abs(asked), 1.0)


def pick(
    ends: Callable[[dict], np.ndarray],
    asked: np.ndarray,
    centre: dict,
    sliders: list,
    base: np.ndarray,
) -> tuple[list, str]:
    """The sliders the targets can pin, as many as can be, and why: how much a 10% change of
    each, from *centre* (where the targets read *base*), moves each target over the value
    asked.  *ends(params)* is the targets at a run's last step."""
    moves = np.array(
        [
            (ends({**centre, n: centre[n] * 1.1}) - base)
            / _scale(asked)
            / math.log(1.1)
            for n in sliders
        ]
    ).T
    for k in range(min(len(asked), len(sliders)), 0, -1):
        fitted = max(
            itertools.combinations(range(len(sliders)), k),
            key=lambda c: np.linalg.svd(moves[:, list(c)], compute_uv=False)[-1],
        )
        size = np.linalg.svd(moves[:, list(fitted)], compute_uv=False)
        if size[-1] >= STILL and size[0] / size[-1] <= CONDITION:
            chosen = [sliders[i] for i in fitted]
            kept = ", ".join(text(n) for n in sliders if n not in chosen)
            return chosen, f"Fitting {', '.join(map(text, chosen))}" + (
                f": your targets pin no more; the rest stay as set ({kept})"
                if kept
                else ""
            )
    raise ValueError(
        "your targets barely move any slider: write one that a slider moves"
    )


def search(
    ends: Callable[[dict], np.ndarray],
    asked: np.ndarray,
    centre: dict,
    ranges: dict,
    tries: int,
    done: float = 0.01,
) -> Iterator[dict]:
    """The sliders of *ranges* (``{name: (low, high)}``) fitted by black-it a try at a time:
    Halton, a Gaussian process and best-batch in turn on log(value / *centre*), up to *tries*
    per slider, until every target is within *done* (on the labour page: two targets within
    1% in 48 tries, where other samplers missed by 5-21% and a linear search by 32%)."""
    from black_it.calibrator import Calibrator
    from black_it.loss_functions.minkowski import MinkowskiLoss
    from black_it.samplers.best_batch import BestBatchSampler
    from black_it.samplers.gaussian_process import GaussianProcessSampler
    from black_it.samplers.halton import HaltonSampler

    names, scale = list(ranges), _scale(asked)
    middle = np.array([centre[n] for n in names])

    # one run per try: a page's run is deterministic (its seed fixed)
    def model(theta, N, seed):
        return (
            ends({**centre, **dict(zip(names, map(float, middle * np.exp(theta))))})
            / scale
        )[None, :]

    bounds = np.log(np.array([ranges[n] for n in names]) / middle[:, None])
    # black-it prints its progress, and its Gaussian process warns, whatever verbose says
    with contextlib.redirect_stdout(io.StringIO()):
        cal = Calibrator(
            samplers=[
                HaltonSampler(batch_size=1),
                GaussianProcessSampler(batch_size=1),
                BestBatchSampler(batch_size=1),
            ],
            real_data=(asked / scale)[None, :],
            model=model,
            parameters_bounds=bounds.T,
            parameters_precision=(bounds[:, 1] - bounds[:, 0]) / 1000,
            ensemble_size=1,
            loss_function=MinkowskiLoss(),
            random_state=0,
            n_jobs=1,
            verbose=False,
        )
    for n in range(tries * len(names)):
        with (
            contextlib.redirect_stdout(io.StringIO()),
            warnings.catch_warnings(action="ignore"),
        ):
            cal.calibrate(1)
        values = cal.series_samp[-1, 0, 0] * scale
        miss = float(np.max(np.abs(values - asked) / scale))
        yield {
            "try": n,
            "of": tries * len(names),
            "values": values,
            "miss": miss,
            "theta": dict(zip(names, map(float, middle * np.exp(cal.params_samp[-1])))),
        }
        if miss <= done:
            break


def caption(tries: list) -> str:
    """The search so far, as one line: the sliders show what it tries."""
    best = min(t["miss"] for t in tries)
    return (
        f"<b>Fitting</b>, try {len(tries)} of up to {tries[-1]['of']} &nbsp;·&nbsp; "
        f"misses by <b>{100 * tries[-1]['miss']:.1f}%</b>, closest so far {100 * best:.1f}%"
    )


def reached(names: list, values, asked) -> str:
    """Each target against the value asked, as one line."""
    return "your targets " + ", ".join(
        f"<b>{html.escape(n)} {v:.3g}</b> ({a:g})"
        for n, v, a in zip(names, values, asked)
    )
