"""The targets pane's figures, kept small (only maps get room): the search while it runs,
and the targets along a run."""

import io

import matplotlib.pyplot as plt
import numpy as np

COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # dataviz categorical slots 1-4


def png(fig) -> bytes:
    """*fig* as a PNG, for an Image widget, and closed."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=80)
    plt.close(fig)
    return buffer.getvalue()


def _chart(title: str, xlabel: str):
    fig, ax = plt.subplots(figsize=(5.5, 2.8), layout="constrained")
    ax.set_title(title, loc="left", fontsize=9)
    ax.set_xlabel(xlabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e6e5e0")
    return fig, ax


def search(tries: list, names: list, asked) -> bytes:
    """Each target at each try, over the value asked (dashed at 1)."""
    fig, ax = _chart("Your targets at each try, over the values asked", "try")
    scale = np.where(np.asarray(asked) != 0, np.abs(asked), 1.0)
    for i, name in enumerate(names):
        values = [t["values"][i] / scale[i] for t in tries]
        ax.plot(
            range(1, len(tries) + 1),
            values,
            "o",
            ms=4,
            color=COLOURS[i % 4],
            label=name,
        )
    ax.axhline(1, color="#b4b2a9", lw=1, ls="--")
    ax.set_xlim(0.5, tries[0]["of"] + 0.5)
    ax.legend(frameon=False, fontsize=8)
    return png(fig)


def along(steps: list, names: list, asked, unit: str) -> bytes:
    """Each target along the run's *steps*, against the value asked (dashed)."""
    fig, ax = _chart("Your targets, against the values asked (dashed)", unit)
    x = [s.get("x", k) for k, s in enumerate(steps)]
    for i, (name, value) in enumerate(zip(names, asked)):
        ax.plot(
            x, [s["values"][i] for s in steps], color=COLOURS[i % 4], lw=2, label=name
        )
        ax.axhline(value, color=COLOURS[i % 4], lw=1, ls="--")
    ax.legend(frameon=False, fontsize=8)
    return png(fig)
