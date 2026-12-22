# spillover-network-check

[![CI](https://github.com/The-Science-of-Insight/spillover-network-check/actions/workflows/ci.yml/badge.svg)](https://github.com/The-Science-of-Insight/spillover-network-check/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/soi-spillover-network-check.svg)](https://pypi.org/project/soi-spillover-network-check/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/The-Science-of-Insight/spillover-network-check/blob/main/LICENSE)
![Status](https://img.shields.io/badge/status-prototype%2C%20simulation--tested-orange)

**In simulation, missing ties shrank spillover estimates more than random extra ties.**

network_spillover_audit is a Python tool: given outcomes, treatments and one or more candidate networks, it returns spillover estimates for each network and their union, a rescaled estimate, a tipping point, a randomization test and warnings. Use it to see how much an experiment's spillover estimate depends on the assumed network. Tested only in simulation.

In its case study, and in the docstring below, this tool is called `network_spillover_audit`. Import it as `spillover_network_check`.

A product of [The Science of Insight](https://github.com/The-Science-of-Insight). It came out of a published
Data science methods case study (2026-12-15): [overview](https://insight.agenticstandardmodel.ai/datascience/2026-12-15/case/) · [paper](https://insight.agenticstandardmodel.ai/datascience/2026-12-15/case/paper/) ·
[software](https://insight.agenticstandardmodel.ai/datascience/2026-12-15/case/software/) · [knowledge graph](https://insight.agenticstandardmodel.ai/datascience/2026-12-15/case/graph/).

## Install

```bash
pip install soi-spillover-network-check
```

numpy is the only dependency (pandas optional). Python 3.10 or newer.

## Use

```python
import spillover_network_check
```

```bash
spillover-network-check --help          # or: python -m spillover_network_check --help
```

| Function |
|---|
| `weights(A, W, pi)` |
| `top_eigvecs(A, r)` |
| `pc_estimate(A, Y, W, pi, r=R_PC, vecs=None)` |
| `unbiased_estimate(A, Y, W, pi)` |
| `centre_within_arm(Y, W)` |
| `delete_ties(A, q, rng)` |
| `add_ties(A, k, rng)` |
| `n_ties(A)` |
| `perturb_delete_add(A, q, rng)` |
| `tipping_point(A, Y, W, pi, rng, grid=(0.1, 0.2, 0.3, 0.4, 0.5), n_perturb=20, r=R_PC, stop=False)` |
| `randomization_test(A, Y, W, pi, rng, n_draws=200, focal=None)` |
| `wilson(k, n, z=1.959964)` |
| `any_exposure(A, W)` |
| `hajek_any(A, Y, W, pi)` |
| `direct_effect_leak(A, r=R_PC, vecs=None)` |
| `shuffle_reference(A, Y, W, pi, rng, r=R_PC, n_shuffle=100)` |
| `audit(Y, W, pi, graphs, rule="share", r=R_PC, recorded_share=None, tipping_on=None, tipping=True, test=True, measured_after_treatment=None, n_perturb=20, n_draws=500, seed=0, centre="none", conflict_check=True, n_shuffle=100, conflict_z=3.0)` |
| `read_units(path)` |
| `read_edges(path, ids)` |

## Worked example

[docs/examples/walkthrough.ipynb](examples/walkthrough.ipynb) applies the tool to data outside its case study, step by step, with outputs.

## When to trust it

Every result from this tool is scoped to the case study's simulation. The docstring below, copied verbatim from the reviewed code, says when to trust it and when not to.

```text

```

## Tests

The tests re-run the case study's simulation and check every number matches the published results exactly
(same seed, same code hash), check the tool's functions agree with the investigation's, and check bad input is
refused. CI builds the wheel, installs it and tests the installed package on Python 3.10 to 3.13.

```bash
pip install -e ".[test]"
pytest                 # everything
pytest -m "not slow"   # skip the full simulation re-run
```

## Benchmarks

```bash
python benchmarks/bench.py
```

## Documentation

[https://the-science-of-insight.github.io/spillover-network-check/](https://the-science-of-insight.github.io/spillover-network-check/) (built from `docs/` with `mkdocs serve`).

## Releases

Tag `vX.Y.Z` matching the version in `pyproject.toml`; the release workflow tests the wheel and publishes it
to PyPI with trusted publishing.

## License

Apache 2.0. Copyright The Science of Insight.
