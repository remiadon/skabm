"""A live simulation page, top to bottom: its controls and the sliders a user tweaks or
fits, with Run, left of its physical environment; its targets in SQL, with Fit, left of
the targets along the run; and the rules the sliders act on, in LaTeX."""

import html
from collections import deque
from collections.abc import Callable, Iterator

import ipywidgets as w
import traitlets
from IPython.display import display

from skabm.player import Player, plots
from skabm.player.rules import pane
from skabm.player.sliders import sliders
from skabm.player.sql import SQLEditor, Targets, caption, pick, reached, search


def _row(left: list, right: list) -> w.HBox:  # visible: no scrollbar over the buttons
    return w.HBox(
        [
            w.VBox(left, layout=w.Layout(width="380px", overflow="visible")),
            w.VBox(right, layout=w.Layout(flex="1")),
        ]
    )


class Page:
    """*run(params, **controls)* yields a run's steps, each with that step's agents under
    ``"agents"`` (read for the targets, then dropped); *draw(steps, **controls)* updates
    *environment*.  *free* gives the sliders, ``{name: (low, high)}``, at their value in
    *start* (every value a run reads); *schema* the targets' tables, ``{table: {column:
    meaning}}``.  Run plays at the sliders' values; Fit moves the sliders the targets can
    pin, up to *tries* runs each, then plays there."""

    def __init__(
        self,
        rules: list,
        run: Callable,
        draw: Callable,
        environment: w.Widget,
        *,
        free: dict,
        start: dict,
        schema: dict,
        targets: str,
        controls: dict | None = None,
        unit: str = "tick",
        pace: float = 0.25,
        tries: int = 48,
        done: Callable | None = None,
    ):
        self.run, self.draw, self.tries = run, draw, tries
        self.free, self.start, self.schema = free, start, schema
        self.controls, self.ran = controls or {}, {}
        self.sliders = sliders(free, start)
        self.editor = SQLEditor(value=targets, schema=schema)
        self.note, self.reached = w.HTML(), w.HTML()
        # flex-start: its own size, not stretched to the column (only maps get room)
        self.chart = w.Image(
            format="png", layout=w.Layout(display="none", align_self="flex-start")
        )
        self.player = Player(self._run, self._show, pace=pace, unit=unit, done=done)
        self.fit = w.Button(
            description="Fit", icon="bullseye", layout=w.Layout(width="100%")
        )
        self.fit.on_click(
            self.player.errors.capture(clear_output=True)(
                lambda _: self.player.run(play=self._fit)
            )
        )
        traitlets.dlink((self.player.button, "disabled"), (self.fit, "disabled"))
        self.widget = w.VBox(
            [
                _row(
                    [
                        *self.controls.values(),
                        *self.sliders.values(),
                        self.player.pace,
                        self.player.button,
                    ],
                    [self.player.slider, environment, self.player.errors],
                ),
                _row([self.editor, self.fit, self.note], [self.reached, self.chart]),
            ]
        )
        self.rules = pane(rules, free)

    def _ipython_display_(self) -> None:
        display(self.widget, self.rules)

    @staticmethod
    def played(steps: list) -> list:
        """The steps of *steps* that are the run, not a fit's tries."""
        return [step for step in steps if "try" not in step]

    def _params(self) -> dict:
        return {**self.start, **{n: s.value for n, s in self.sliders.items()}}

    def _chosen(self) -> dict:
        return {name: control.value for name, control in self.controls.items()}

    def _run(self) -> Iterator:
        """Run: the sliders' values, the targets monitored where they read."""
        try:
            targets, self.note.value = Targets(self.editor.value, self.schema), ""
        except ValueError as error:
            targets, self.note.value = (
                None,
                f"Not monitoring: {html.escape(str(error))}",
            )
        yield from self._play(self._params(), self._chosen(), targets)

    def _play(self, params: dict, chosen: dict, targets: Targets | None) -> Iterator:
        self.ran = {"controls": chosen, "targets": targets}
        for step in self.run(params, **chosen):
            agents = step.pop("agents")  # a page keeps what it draws, not every agent
            if targets is not None and targets.names is None:
                try:
                    targets.name(agents)
                except ValueError as error:
                    self.note.value = f"Not monitoring: {html.escape(str(error))}"
                    targets = self.ran["targets"] = None
            if targets is not None:
                step["values"] = targets.read(agents)
            yield step

    def _fit(self) -> Iterator:
        """Fit: the sliders the targets can pin, moved try by try, then the run at the
        closest try."""
        chosen, centre = self._chosen(), self._params()

        def ends(
            params: dict,
        ):  # the targets at a run's last step, one step held at a time
            return targets.read(
                deque(self.run(params, **chosen), maxlen=1)[0]["agents"]
            )

        try:
            targets = Targets(self.editor.value, self.schema)
            self.note.value = "Reading your targets, then which sliders they can pin …"
            last = deque(self.run(centre, **chosen), maxlen=1)[0]["agents"]
            targets.name(last)
            fitted, self.note.value = pick(
                ends, targets.asked, centre, list(self.free), targets.read(last)
            )
        except ValueError as error:
            self.note.value = f"<b>Nothing fitted</b>: {html.escape(str(error))}"
            return
        self.ran, tries = {"targets": targets}, []
        ranges = {name: self.free[name] for name in fitted}
        for step in search(ends, targets.asked, centre, ranges, self.tries):
            tries.append(step)
            for name, value in step["theta"].items():  # the sliders follow the search
                self.sliders[name].value = value
            yield step
        best = min(tries, key=lambda t: t["miss"])["theta"]
        for name, value in best.items():
            self.sliders[name].value = value
        yield from self._play({**centre, **best}, chosen, targets)

    def _show(self, history: list, k: int) -> None:
        targets, unit = self.ran["targets"], self.player.slider.description
        if "try" in history[k]:
            tries = [s for s in history[: k + 1] if "try" in s]
            self.reached.value = caption(tries)
            self.chart.value = plots.search(tries, targets.names, targets.asked)
        else:
            steps = self.played(history[: k + 1])
            self.draw(steps, **self.ran["controls"])
            if targets is None:  # nothing monitored: say so, and no stale chart
                self.reached.value, self.chart.layout.display = (
                    "No targets monitored.",
                    "none",
                )
                return
            self.reached.value = reached(
                targets.names, steps[-1]["values"], targets.asked
            )
            self.chart.value = plots.along(steps, targets.names, targets.asked, unit)
        self.chart.layout.display = None
