"""Run, watch, replay: the controls every live simulation page shares.

A page (a Voilà notebook) builds its own model controls and drawing, and hands
``Player`` two functions: *play()*, which reads those controls and returns the run as
an iterator of steps, and *show(history, k)*, which draws step k of the steps so far.
``Player`` adds the rest: nothing runs until ``button`` is clicked, each step is drawn
as it comes and stays at least ``pace`` seconds, ``slider`` replays the run afterwards,
and ``errors`` shows what a callback raised, which Voilà would otherwise swallow.
``fetch`` gets the data files a page needs out of a remote zip archive, and ``rules``
prints the rules a page's sliders act on in LaTeX, those sliders' parameters in colour.
"""

import inspect
import io
import sys
import time
import zipfile
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path

import httpx
import ipywidgets as w
import sympy as sp
from IPython.display import Markdown
from sympy.printing.latex import greek_letters_set

from skabm.dsl import _Rule


class _HttpFile(io.RawIOBase):
    """A seekable file over HTTP range requests, so zipfile can open a remote archive."""

    def __init__(self, url: str, client: httpx.Client):
        self.url, self.client, self.pos = url, client, 0
        self.size = int(client.head(url).headers["content-length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def readinto(self, buffer):
        n = min(len(buffer), self.size - self.pos)
        if n <= 0:
            return 0
        response = self.client.get(
            self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"}
        )
        response.raise_for_status()
        buffer[:n] = response.content
        self.pos += n
        return n


def fetch(url: str, names: list[str], into: Path) -> dict[str, Path]:
    """``{name: path}``: the members of the zip archive at *url* with these base names,
    saved in *into*.  Only their bytes are downloaded, and a file already there is
    kept."""
    into.mkdir(exist_ok=True)
    missing = [name for name in names if not (into / name).exists()]
    if missing:
        with httpx.Client(follow_redirects=True, timeout=120.0) as client:
            remote = io.BufferedReader(_HttpFile(url, client), buffer_size=1 << 20)
            with zipfile.ZipFile(remote) as archive:
                members = {Path(n).name: n for n in archive.namelist()}
                for name in missing:
                    (into / name).write_bytes(archive.read(members[name]))
    return {name: into / name for name in names}


class Player:
    def __init__(
        self,
        play: Callable[[], Iterator],
        show: Callable[[list, int], None],
        *,
        pace: float = 0.25,
        unit: str = "tick",
        done: Callable[[list], None] | None = None,
    ):
        self.play, self.show, self.done = play, show, done
        self.history: list = []
        self.pace = w.FloatSlider(
            pace,
            min=0.0,
            max=max(2.0, 3 * pace),
            step=0.05,
            description=f"Seconds per {unit}",
            style={"description_width": "11em"},
            layout=w.Layout(width="100%"),
        )
        self.button = w.Button(
            description="Run",
            button_style="danger",
            icon="play",
            layout=w.Layout(width="100%"),
        )
        self.slider = w.IntSlider(
            0,
            min=0,
            max=0,
            description=unit.capitalize(),
            disabled=True,
            continuous_update=False,
        )
        self.errors = w.Output()
        self.button.on_click(self.errors.capture(clear_output=True)(self.run))
        self._replay = self.errors.capture()(self.replay)
        self.slider.observe(self._replay, names="value")

    def run(self, _=None) -> None:
        """Play the run step by step, then hand it to *done* and the slider."""
        self.button.disabled, self.slider.disabled = True, True
        self.button.description = "Running…"
        self.history, shown = [], 0.0
        try:
            for step in self.play():
                self.history.append(step)
                time.sleep(max(0.0, shown + self.pace.value - time.monotonic()))
                self.show(self.history, len(self.history) - 1)
                shown = time.monotonic()
        finally:
            self.slider.unobserve(self._replay, names="value")  # the last step is drawn
            self.slider.max = self.slider.value = max(len(self.history) - 1, 0)
            self.slider.observe(self._replay, names="value")
            self.slider.disabled = self.slider.max == 0  # one step: nothing to replay
            self.button.disabled, self.button.description = False, "Run"
        if self.done:
            self.done(self.history)

    def replay(self, change: dict) -> None:
        if self.history:  # a run that failed before its first step leaves nothing
            self.show(self.history, change["new"])


def _latex(name: str) -> str:
    """A parameter's or a field's name as LaTeX, Greek ones as Greek."""
    if len(name) == 1 or name.split("_")[0] in greek_letters_set:
        return sp.latex(sp.Symbol(name))
    # {.}: a field's class prefix, without the space MathJax puts after a full stop
    return r"\mathrm{" + name.replace("_", r"\_").replace(".", "{.}") + "}"


def _named(rule: dict) -> str:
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


def rules(steps: list, sliders) -> Markdown:
    """The rules of *steps* reading a parameter named in *sliders*, numbered as they
    run, with what each writes from it (a sub-expression several fields share named
    once, ``sp.cse``), those parameters in colour."""
    sliders = set(sliders)
    lines = [
        "### The rules your sliders act on",
        "",
        "In colour, the parameters on the sliders; the other rules read none of them.",
        "",
    ]
    for i, rule in enumerate(steps, 1):
        r = _Rule(rule)
        if not r.parameters() & sliders:
            continue
        shown = {
            _latex(f"{r.klass}.{field}"): e
            for field, e in r.writes.items()
            if {s.name for s in e.free_symbols} & sliders
        }
        names = {
            s: rf"{{\color{{orange}} {_latex(s.name)}}}"
            if s.name in sliders
            else _latex(s.name)
            for e in shown.values()
            for s in e.free_symbols
        }
        # a dot between factors, or two names in roman type read as one
        printed = partial(sp.latex, symbol_names=names, mul_symbol="dot")
        subs, exprs = sp.cse(list(shown.values()))
        lines += [
            f"{i}. {_named(rule)}",
            "",
            *(f"$${sp.latex(x)} = {printed(e)}$$" for x, e in subs),
            *(rf"$${f} \leftarrow {printed(e)}$$" for f, e in zip(shown, exprs)),
            "",
        ]
    return Markdown("\n".join(lines))
