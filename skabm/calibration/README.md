# skabm.calibration

The behavioural parameters θ fitted to macro series (Fagiolo et al. 2019). The population is
drawn once by `skabm.datasets`, outside the search loop, and held frozen while θ moves.

skabm does not implement the search:
[black-it](https://github.com/bancaditalia/black-it) does it well, and
`simulator_model(world, free, ...)` is the adapter. It turns an `RDFSimulator`
configuration into the `model(theta, N, seed) -> (N, D)` callable black-it (and most
calibration toolboxes) expect. `summarise` turns one tick's telemetry into the `D`
numbers a loss compares, in polars. `stop=` ends a diverging candidate early.

`noise_floor` is the diagnostic that belongs next to it. A simulated loss is an estimate,
so a loss gap between two candidates means nothing until it exceeds the spread one
candidate shows across seeds. Run it at the parameters you believe and at a clearly wrong
candidate: if the two ranges overlap, the observables do not identify that parameter.

`pip install "skabm[model-calibration]"` brings in black-it. Chapter 4 of
[notebooks/poledna](../../notebooks/poledna.ipynb) shows both in use.
