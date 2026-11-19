"""The rules a page's sliders act on, as LaTeX: each rule reading a slider's parameter,
with the comment citing its source and what it writes with that parameter (a
sub-expression several fields share named once, ``sp.cse``), the parameters in colour."""

import inspect
import sys
from functools import partial

import sympy as sp
from IPython.display import Markdown
from sympy.printing.latex import greek_letters_set

from skabm.dsl import _Rule


def _greek(name: str) -> bool:
    return len(name) == 1 or name.split("_")[0] in greek_letters_set


def latex(name: str) -> str:
    """A parameter's or a field's name as LaTeX, Greek ones as Greek."""
    if _greek(name):
        return sp.latex(sp.Symbol(name))
    # {.}: a field's class prefix, without the space MathJax puts after a full stop
    return r"\mathrm{" + name.replace("_", r"\_").replace(".", "{.}") + "}"


def text(name: str) -> str:
    """A parameter's name as text, Greek ones as Greek: δᵤ."""
    return sp.pretty(sp.Symbol(name)) if _greek(name) else name


def named(rule: dict) -> str:
    """The rule's name in its behaviour module and the comment citing its source, the
    nearest one above it, past the sub-expressions in between."""
    for module in [
        m for n, m in list(sys.modules.items()) if n.startswith("skabm.behaviour.")
    ]:
        for name, value in vars(module).items():
            if value is rule:
                lines = inspect.getsource(module).splitlines()
                at = next(
                    i for i, line in enumerate(lines) if line.startswith(f"{name} = ")
                )
                while at and not lines[at - 1].startswith("#"):
                    at -= 1
                above = []
                while at and lines[at - 1].startswith("#"):
                    at -= 1
                    above.insert(0, lines[at].lstrip(" #"))
                return f"**{name}** — {' '.join(above)}"
    return "a rule of this page"


def pane(rules: list, sliders) -> Markdown:
    """The rules of *rules* reading a parameter of *sliders*, numbered as they run."""
    sliders = set(sliders)
    lines = [
        "### The rules your sliders act on",
        "",
        "In colour, the parameters on the sliders; the other rules read none of them.",
        "",
    ]
    for i, rule in enumerate(rules, 1):
        r = _Rule(rule)
        if not r.parameters() & sliders:
            continue
        shown = {
            latex(f"{r.klass}.{field}"): e
            for field, e in r.writes.items()
            if {s.name for s in e.free_symbols} & sliders
        }
        names = {
            s: rf"{{\color{{orange}} {latex(s.name)}}}"
            if s.name in sliders
            else latex(s.name)
            for e in shown.values()
            for s in e.free_symbols
        }
        # a dot between factors, or two names in roman type read as one
        printed = partial(sp.latex, symbol_names=names, mul_symbol="dot")
        subs, exprs = sp.cse(list(shown.values()))
        lines += [
            f"{i}. {named(rule)}",
            "",
            *(f"$${sp.latex(x)} = {printed(e)}$$" for x, e in subs),
            *(rf"$${f} \leftarrow {printed(e)}$$" for f, e in zip(shown, exprs)),
            "",
        ]
    return Markdown("\n".join(lines))
