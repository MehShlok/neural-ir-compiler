# Endpoint experiments

## 2026-12-06

A reversal passes when both Python endpoint queries retrieve the correct Java loop. Each cell counts passing reversals out of 24. An empty cell means the checkpoint has not been recorded.

| Input | Seed | GeoWarP | vec2vec 600 | 2,000 | 3,000 | 4,000 |
|---|---:|---:|---:|---:|---:|---:|
| header | 3 | 2 | 0 | 0 | 0 | 0 |
| context | 3 | 0 | 2 | 1 | 2 | 0 |
| header | 13 | 2 | 0 | 1 | 2 | 1 |
| context | 13 | 0 | 1 | 4 | 8 | 9 |
| header | 23 | 0 | 0 | 0 | 0 | 0 |
| context | 23 | 0 | 1 | 0 | 0 | 0 |

Fitting used unpaired source text. The 24 cases reuse the same endpoint template with different counters, bounds and start values. Training duration was fixed in advance. A final checkpoint records the result at the budget limit and does not establish convergence.

The [project log](PROJECT_LOG.md) records decisions, controls and interpretation. The [experiment notes](ENDPOINT_EXPERIMENT.md) describe the original pilot.
