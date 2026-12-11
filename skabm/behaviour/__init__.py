"""Agent behaviours, one module per type of agent (``firm``, ``household``, ``person``,
``labour_market``, ``trader``, ``commuter``, ``bank``, ``macro``) and the expectations
they share (``learning``).  A rule is named for the mechanism it implements and cites the
source that introduced it; its ``PARAMETERS`` are that source's values.  The polars
functions that build an agent's opening state sit with its rules.  A model is a list of
rules, composed in a paper's validation test and on its page.

``defaults()`` merges every module's ``PARAMETERS``, which is what ``RDFSimulator`` lays
its ``params=`` over; ``citations()`` reads every rule's name and source.
"""

import importlib
import inspect
import pkgutil
from functools import cache
from itertools import groupby

from skabm.dsl import is_rule


@cache
def defaults() -> dict:
    """Every behaviour's ``PARAMETERS``, by name; a name has one value across modules."""
    cited = {
        (str(symbol), value)
        for info in pkgutil.iter_modules(__path__)
        for symbol, value in getattr(
            importlib.import_module(f"{__name__}.{info.name}"), "PARAMETERS", {}
        ).items()
    }
    names = [name for name, _ in cited]
    assert len(names) == len(set(names)), (
        f"a name with two values: {sorted(c for c in cited if names.count(c[0]) > 1)}"
    )
    return dict(cited)


@cache
def citations() -> dict:
    """``id(rule) -> (name, source)`` for every rule.  The source is the nearest comment
    above it: one comment covers the sub-expressions and rules down to the next."""
    found = {}
    for info in pkgutil.iter_modules(__path__):
        module = importlib.import_module(f"{__name__}.{info.name}")
        lines, source = inspect.getsource(module).splitlines(), ""
        for comment, block in groupby(lines, lambda line: line.startswith("#")):
            if comment:
                source = " ".join(line.lstrip("# ") for line in block)
                continue
            for name in (line.split(" = ")[0] for line in block):
                if is_rule(rule := vars(module).get(name)):
                    found[id(rule)] = (name, source)
    return found
