"""Benchmark case for network_spillover_audit: make(n, rng) returns a zero-argument call to time."""
import numpy as np

import network_spillover_audit as tool

SIZES = {"small": 100, "large": 400}


def make(n, rng):
    a = (rng.random((n, n)) < 8 / n).astype(float)
    a = np.triu(a, 1)
    a = a + a.T
    w = (rng.random(n) < 0.5).astype(float)
    y = rng.normal(0, 1, n) + 0.5 * w
    return lambda: tool.audit(y, w, 0.5, {"g": a}, n_perturb=5, n_draws=50, n_shuffle=20)
