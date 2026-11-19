"""A slider per parameter a page lets its users tweak and fit: at the run's value over the
page's range, labelled as the rules pane names it."""

import ipywidgets as w

from skabm.player.rules import latex


def sliders(free: dict, start: dict) -> dict[str, w.FloatSlider]:
    """``{name: slider}`` for each ``{name: (low, high)}`` of *free*, at its *start*."""
    return {
        name: w.FloatSlider(
            start[name],
            min=low,
            max=high,
            step=(high - low) / 1000,
            readout_format=".3g",
            description=rf"\({latex(name)}\)",
            style={"description_width": "10em"},
            continuous_update=False,
            layout=w.Layout(width="100%"),
        )
        for name, (low, high) in free.items()
    }
