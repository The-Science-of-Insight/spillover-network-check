#!/usr/bin/env python3
"""network_spillover_audit 0.2.0: check how much a spillover estimate from a randomised experiment depends on
the network you assumed.

What it does. Given unit outcomes Y, 0/1 treatments W drawn independently with probability pi, and one or
more candidate interference networks (adjacency matrices over the same units), it reports

  * the PC balancing estimate of the average indirect effect (Li and Wager; Algorithm 1 of Li, Wang and Li)
    on each candidate network and on their union, for the "share of treated neighbours" exposure rule,
    optionally with outcomes first centred within their own treatment arm (centre="arm");
  * the same estimate rescaled by 1/p when you know that each true tie was recorded with probability p
    (Li, Wang and Li, Theorem 7);
  * optionally, a Hajek contrast for the "any treated neighbour" rule on each network;
  * Li, Wang and Li's tipping point: the smallest share q of ties that can be replaced at random before the
    95% band of perturbed estimates covers zero;
  * a conditional randomization test of no spillover on each network (focal outcomes centred within their
    own treatment arm);
  * the direct-effect leak of each network (see below) and a check that warns when an estimate is large
    relative to its spread with outcomes shuffled across the network while the randomization test does
    not reject;
  * warnings.

When to trust it (all of this was shown only in the simulations of the case study, with networks drawn from
a low-rank random-graph model, Bernoulli(0.5) treatments, 400 to 1,500 units and quadratic or additive
outcomes; nothing has been tested on real networks):
  * Missing ties pulled the share-rule estimate toward zero roughly in proportion to the share missing;
    rescaling by a known recording probability removed that shift.
  * Extra random ties changed the share-rule estimate little, and its spread hardly at all, but they did
    bias the "any treated neighbour" rule, and a union of candidates was then no longer safe.
  * The union of candidates removed most of the bias of a wrong candidate for the share rule, at a cost in
    spread, when one candidate was the true network.

When not to trust it:
  * Large direct effects with the default, uncentred estimate. The PC projection mixes unit i's own
    treatment into its own weight, so in finite samples the estimate absorbs part of the direct effect:
    with no spillover its expected value is minus the direct effect times the network's direct_leak.
    An independent reviewer's four-block network with 500 units and a direct effect of 2 showed a clear
    negative bias that vanished with no direct effect or with arm-centring. The case study's outcomes have
    a small direct effect, which favours the default. centre="arm" removes the leak; in the case study it
    also cut the spread of the estimate sharply, but it is not the estimator Li, Wang and Li analyse.
  * Networks recorded after treatment. Ties that treated units formed among themselves shifted the
    uncentred share-rule estimate by more than three times the true effect. With no spillover the
    randomization test correctly did not reject, and it kept most of its power with spillover; the failure
    is the estimate. A large estimate beside a non-rejecting test is a visible conflict, which audit() now
    flags; arm-centring removed most of this shift in the case study. Use a network measured before
    treatment.
  * The tipping point is not a significance test. In the case study it was at least 0.3 about as often
    with no spillover at all as with a real effect, because its band reflects only the random perturbations,
    not the sampling variability of the estimate. Report it only beside a test or an interval.
  * The randomization test had modest power (well under half of datasets rejected with 400 units and a
    true effect about 0.4), so a non-rejection is not evidence of no spillover.
  * Non-Bernoulli designs (cluster or graph-cluster randomisation), weighted or directed networks, and
    exposure rules other than the two above are not supported.

Python:
    from network_spillover_audit import audit
    rep = audit(Y, W, pi=0.5, graphs={"survey": A1, "messages": A2}, rule="share", seed=1)
    print(rep.summary())

Command line (units.csv has columns id, W, Y; each edge file has columns source, target):
    python network_spillover_audit.py units.csv --pi 0.5 --graph survey=survey.csv --graph msgs=msgs.csv \\
        --recorded-share msgs=0.8 --centre arm

Numpy only. The functions weights() to hajek_any() and centre_within_arm() are copied unchanged from the case
study's investigate.py, and the tests check that they reproduce its four rounds exactly.
"""
import csv
import sys

import numpy as np

__version__ = "0.2.0"
R_PC = 3


def weights(A, W, pi):
    """Li and Wager's unbiased weights (M_i - pi N_i) / (pi (1 - pi)) from graph A."""
    A = np.asarray(A, float)
    W = np.asarray(W, float)
    return (A @ W - pi * A.sum(1)) / (pi * (1 - pi))


def top_eigvecs(A, r):
    """Eigenvectors of the r eigenvalues largest in absolute value (exact, numpy eigh)."""
    lam, vec = np.linalg.eigh(np.asarray(A, float))
    idx = np.argsort(-np.abs(lam), kind="stable")[:r]
    return vec[:, idx]


def pc_estimate(A, Y, W, pi, r=R_PC, vecs=None):
    """PC balancing estimator (Li and Wager; Algorithm 1 of Li, Wang and Li): the unbiased weights made
    orthogonal to the leading r eigenvectors of A, then mean(Y * weight)."""
    w = weights(A, W, pi)
    P = top_eigvecs(A, r) if vecs is None else vecs
    w = w - P @ (P.T @ w)
    return float(np.mean(np.asarray(Y, float) * w))


def unbiased_estimate(A, Y, W, pi):
    return float(np.mean(np.asarray(Y, float) * weights(A, W, pi)))


def centre_within_arm(Y, W):
    """Outcomes minus the mean outcome of their own treatment arm. Added after independent review 1: the PC
    projection mixes a unit's own treatment into its weight, so a direct effect can leak into the estimate;
    centring within arm removes the arm means before weighting. Uses no random numbers."""
    Y = np.asarray(Y, float).copy()
    W = np.asarray(W, float)
    for a in (0.0, 1.0):
        m = W == a
        if m.any():
            Y[m] -= Y[m].mean()
    return Y


def delete_ties(A, q, rng):
    """Delete each tie independently with probability q."""
    keep = np.triu(rng.random(A.shape) >= q, 1)
    B = np.triu(A, 1) * keep
    return B + B.T


def add_ties(A, k, rng):
    """Add k ties uniformly at random among unconnected pairs (rejection sampling of random pairs; the
    first k distinct new pairs in draw order, which is a uniform draw without replacement)."""
    A = np.asarray(A, float)
    n = len(A)
    B = np.triu(A, 1).copy()
    k = int(min(int(k), n * (n - 1) // 2 - int(B.sum())))
    got = np.empty(0, dtype=np.int64)
    while len(got) < k:
        m = 2 * (k - len(got)) + 16
        i = rng.integers(0, n, m)
        j = rng.integers(0, n, m)
        lo, hi = np.minimum(i, j), np.maximum(i, j)
        ok = (lo != hi) & (B[lo, hi] == 0)
        code = np.concatenate([got, lo[ok].astype(np.int64) * n + hi[ok]])
        _, first = np.unique(code, return_index=True)
        got = code[np.sort(first)][:k]
    B.ravel()[got] = 1.0
    return B + B.T


def n_ties(A):
    return int(np.triu(A, 1).sum())


def perturb_delete_add(A, q, rng):
    """Li, Wang and Li's check: delete each tie with probability q and add as many ties at random."""
    B = delete_ties(A, q, rng)
    return add_ties(B, n_ties(A) - n_ties(B), rng)


def tipping_point(A, Y, W, pi, rng, grid=(0.1, 0.2, 0.3, 0.4, 0.5), n_perturb=20, r=R_PC, stop=False):
    """Li, Wang and Li's robustness check: smallest perturbation level q at which the central 95% band of
    PC estimates on perturbed graphs covers zero (None if no level in the grid does). With stop=True the
    levels after the first covering one are skipped. Returns (q_star, {q: (lo, hi)})."""
    bands = {}
    q_star = None
    for q in grid:
        est = [pc_estimate(perturb_delete_add(A, q, rng), Y, W, pi, r) for _ in range(n_perturb)]
        lo, hi = np.quantile(est, [0.025, 0.975])
        bands[q] = (float(lo), float(hi))
        if q_star is None and lo <= 0 <= hi:
            q_star = q
            if stop:
                break
    return q_star, bands


def randomization_test(A, Y, W, pi, rng, n_draws=200, focal=None):
    """Conditional randomization test of no spillover (outcomes depend only on own treatment), in the
    spirit of Hoshino and Yanagi and of Athey, Eckles and Imbens: hold the treatments of a random half of
    units (the focal units) fixed, redraw the others' treatments from the design, and compare the focal
    statistic mean_i Yc_i (M_i - pi N_i) over non-focal neighbours, Yc the focal outcome centred within its own
    treatment arm, with its redrawn values. Two-sided p."""
    A = np.asarray(A, float)
    W = np.asarray(W, float)
    Y = np.asarray(Y, float)
    n = len(W)
    if focal is None:
        focal = rng.random(n) < 0.5
    Anf = A[focal][:, ~focal]
    Yf, Wf = Y[focal], W[focal]
    # centre focal outcomes within own-treatment arm (focal treatments are held fixed, so this keeps the
    # test exact while removing the variance of the direct effect)
    Yc = Yf - np.where(Wf == 1, Yf[Wf == 1].mean() if (Wf == 1).any() else 0.0,
                       Yf[Wf == 0].mean() if (Wf == 0).any() else 0.0)

    def stat(w_nf):
        return float(np.mean(Yc * (Anf @ w_nf - pi * Anf.sum(1))))

    t0 = stat(W[~focal])
    draws = (rng.random((n_draws, int((~focal).sum()))) < pi).astype(float)
    t = np.array([stat(d) for d in draws])
    return float((1 + np.sum(np.abs(t) >= abs(t0))) / (n_draws + 1))


def wilson(k, n, z=1.959964):
    if n == 0:
        return {"lo": 0.0, "hi": 1.0}
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"lo": float(c - h), "hi": float(c + h)}


def any_exposure(A, W):
    """1 when at least one neighbour in graph A is treated."""
    return (np.asarray(A, float) @ np.asarray(W, float) > 0).astype(float)


def hajek_any(A, Y, W, pi):
    """Hajek contrast for the "any treated friend" rule among untreated units with at least one neighbour
    in graph A: weighted mean outcome of exposed minus unexposed, weights one over the design probability
    of the unit's exposure under A (1 - (1 - pi)^N_i for exposed). Returns nan if a group is empty."""
    A = np.asarray(A, float)
    W = np.asarray(W, float)
    Y = np.asarray(Y, float)
    N = A.sum(1)
    keep = (W == 0) & (N > 0)
    e = any_exposure(A, W)
    p1 = 1 - (1 - pi) ** N
    w1 = keep * e / np.where(p1 > 0, p1, 1)
    w0 = keep * (1 - e) / np.where(p1 < 1, 1 - p1, 1)
    if w1.sum() == 0 or w0.sum() == 0:
        return float("nan")
    return float(np.sum(w1 * Y) / w1.sum() - np.sum(w0 * Y) / w0.sum())


def direct_effect_leak(A, r=R_PC, vecs=None):
    """How much of a direct effect the uncentred PC estimate absorbs on graph A: with Y_i = d W_i + noise and
    no spillover, its expected value is -d times this number, mean_i (P P' A)_ii for the r leading
    eigenvectors P. Arm-centring (centre_within_arm) removes this term."""
    P = top_eigvecs(A, r) if vecs is None else vecs
    return float(np.mean(np.einsum("ij,ij->i", P, (np.asarray(A, float) @ P))))


def shuffle_reference(A, Y, W, pi, rng, r=R_PC, n_shuffle=100):
    """Mean and standard deviation of the PC estimate when the (Y, W) pairs are shuffled across the units of
    graph A, which breaks any link between the network and the outcomes. Used only to flag an estimate that
    is large while the randomization test does not reject; it is not a test of spillover."""
    Y = np.asarray(Y, float)
    W = np.asarray(W, float)
    P = top_eigvecs(A, r)
    est = []
    for _ in range(n_shuffle):
        o = rng.permutation(len(Y))
        est.append(pc_estimate(A, Y[o], W[o], pi, r, vecs=P))
    return float(np.mean(est)), float(np.std(est, ddof=1))


# ---------- the audit ----------
class Report:
    """Result of audit(): estimates per network, union, tipping point, test p-values and warnings."""

    def __init__(self, rows, union, tipping, warnings, settings):
        self.rows, self.union, self.tipping, self.warnings, self.settings = rows, union, tipping, warnings, settings

    def summary(self):
        s = self.settings
        out = [f"network_spillover_audit {__version__}: {s['n']} units, pi={s['pi']}, rule={s['rule']}, r={s['r']}, "
               f"centre={s['centre']}"]
        for name, row in self.rows.items():
            line = f"  {name:<16} ties={row['ties']:<7} estimate={row['estimate']:+.4f}"
            if row.get("rescaled") is not None:
                line += f"  rescaled(1/p)={row['rescaled']:+.4f}"
            if row.get("p_value") is not None:
                line += f"  no-spillover p={row['p_value']:.3f}"
            if row.get("shuffle_z") is not None:
                line += f"  z vs shuffled={row['shuffle_z']:+.1f}"
            out.append(line)
        if self.union is not None:
            out.append(f"  {'union':<16} ties={self.union['ties']:<7} estimate={self.union['estimate']:+.4f}")
        if self.tipping is not None:
            q = self.tipping["q_star"]
            out.append(f"  tipping point on {self.tipping['graph']}: "
                       + ("band never covers zero up to q=0.5" if q is None else f"q*={q}")
                       + " (not a significance test)")
        out += [f"  WARNING: {w}" for w in self.warnings]
        return "\n".join(out)


def _check(Y, W, pi, graphs):
    Y = np.asarray(Y, float)
    W = np.asarray(W, float)
    if Y.ndim != 1 or W.ndim != 1 or len(Y) != len(W):
        raise ValueError("Y and W must be one-dimensional and of the same length")
    if len(Y) < 20:
        raise ValueError("need at least 20 units")
    if not np.all(np.isfinite(Y)):
        raise ValueError("Y contains missing or infinite values")
    if not np.all((W == 0) | (W == 1)):
        raise ValueError("W must be 0/1")
    if not (isinstance(pi, (int, float, np.floating)) and 0 < float(pi) < 1):
        raise ValueError("pi must be a number strictly between 0 and 1")
    if not isinstance(graphs, dict) or not graphs:
        raise ValueError("graphs must be a non-empty dict of name -> adjacency matrix")
    out = {}
    for name, A in graphs.items():
        A = np.asarray(A, float)
        if A.shape != (len(Y), len(Y)):
            raise ValueError(f"graph {name!r} must be {len(Y)} x {len(Y)}")
        if not np.all((A == 0) | (A == 1)):
            raise ValueError(f"graph {name!r} must be 0/1 (weighted graphs are not supported)")
        if not np.array_equal(A, A.T):
            raise ValueError(f"graph {name!r} must be symmetric (undirected)")
        if np.any(np.diag(A) != 0):
            raise ValueError(f"graph {name!r} has self-ties")
        out[name] = A
    return Y, W, float(pi), out


def audit(Y, W, pi, graphs, rule="share", r=R_PC, recorded_share=None, tipping_on=None, tipping=True,
          test=True, measured_after_treatment=None, n_perturb=20, n_draws=500, seed=0, centre="none",
          conflict_check=True, n_shuffle=100, conflict_z=3.0):
    """Audit a spillover estimate across candidate networks.

    Y, W: outcomes and 0/1 treatments (independent Bernoulli(pi) design). graphs: dict name -> symmetric 0/1
    adjacency matrix. rule: "share" (PC balancing, average indirect effect) or "any" (Hajek contrast of any
    treated neighbour among untreated units). r: principal components balanced per network (the union uses
    r times the number of networks). recorded_share: dict name -> known probability p that a true tie was
    recorded in that network (adds a rescaled estimate; share rule only). tipping_on: network for the
    tipping point (default the first). measured_after_treatment: dict name -> bool; True adds a warning.
    centre: "none" (default, the case study's estimator) or "arm" (outcomes centred within their own
    treatment arm before the share-rule estimate, its union and tipping point; see centre_within_arm). It has
    no effect on the any-treated rule, which compares untreated units only, or on the randomization test,
    which already centres within arm. conflict_check: for the share rule with test=True, compare each
    estimate with its spread when (Y, W) pairs are shuffled across the network (n_shuffle shuffles, own
    random stream, so the other results do not change) and warn when it lies at least conflict_z standard
    deviations away while the randomization test does not reject at 5%.
    """
    if rule not in ("share", "any"):
        raise ValueError('rule must be "share" or "any"')
    if not (isinstance(r, (int, np.integer)) and r >= 1):
        raise ValueError("r must be a positive whole number")
    if centre not in ("none", "arm"):
        raise ValueError('centre must be "none" or "arm"')
    Y, W, pi, graphs = _check(Y, W, pi, graphs)
    for label, d in (("recorded_share", recorded_share), ("measured_after_treatment", measured_after_treatment)):
        unknown = [k for k in (d or {}) if k not in graphs]
        if unknown:
            raise ValueError(f"{label} names networks that are not among the graphs: {unknown}")
    Yraw = Y
    if centre == "arm" and rule == "share":
        Y = centre_within_arm(Y, W)
    rng = np.random.default_rng(seed)
    rng_shuffle = np.random.default_rng([seed, 1])
    warnings = []
    rows = {}
    for name, A in graphs.items():
        row = {"ties": n_ties(A)}
        if rule == "share":
            row["estimate"] = pc_estimate(A, Y, W, pi, r)
            row["direct_leak"] = direct_effect_leak(A, r)
            p = (recorded_share or {}).get(name)
            if p is not None:
                if not 0 < float(p) <= 1:
                    raise ValueError("recorded_share values must be in (0, 1]")
                row["rescaled"] = row["estimate"] / float(p)
        else:
            row["estimate"] = hajek_any(A, Y, W, pi)
            if recorded_share:
                warnings.append("recorded_share is ignored for the any-treated-neighbour rule; rescaling "
                                "does not correct missing ties for that rule")
        if test:
            row["p_value"] = randomization_test(A, Yraw, W, pi, rng, n_draws=n_draws)
            if conflict_check and rule == "share" and np.isfinite(row["estimate"]):
                m, sd = shuffle_reference(A, Y, W, pi, rng_shuffle, r, n_shuffle)
                row["shuffle_z"] = (row["estimate"] - m) / sd if sd > 0 else 0.0
                if abs(row["shuffle_z"]) >= conflict_z and row["p_value"] > 0.05:
                    warnings.append(
                        f"network {name!r}: the estimate lies {abs(row['shuffle_z']):.1f} standard deviations from "
                        f"its values with outcomes shuffled across the network, but the randomization test does "
                        f"not reject (p={row['p_value']:.3f}); the two disagree. In the case study this happened "
                        "when ties formed among treated units after treatment, which the uncentred estimate "
                        "absorbed through the direct effect; check how and when the network was recorded and "
                        'compare with centre="arm"')
        rows[name] = row
    union = None
    if len(graphs) > 1:
        U = np.max(np.stack(list(graphs.values())), axis=0)
        est = pc_estimate(U, Y, W, pi, r * len(graphs)) if rule == "share" else hajek_any(U, Y, W, pi)
        union = {"ties": n_ties(U), "estimate": est, "graphs": list(graphs)}
        if rule == "any":
            warnings.append("under the any-treated-neighbour rule extra ties biased the estimate toward zero "
                            "in the case study, so the union is not a safe fallback for this rule")
        ests = [row["estimate"] for row in rows.values()]
        if np.all(np.isfinite(ests)) and (max(ests) > 0 > min(ests)):
            warnings.append("candidate networks give estimates of opposite sign")
    all_ests = [row["estimate"] for row in rows.values()] + ([union["estimate"]] if union else [])
    if not np.all(np.isfinite(all_ests)):
        warnings.append("an estimate is undefined (nan): with this network every eligible unit, or none, "
                        "is exposed")
    if centre == "arm" and rule == "any":
        warnings.append('centre="arm" has no effect on the any-treated-neighbour rule, which compares untreated '
                        "units only")
    tip = None
    if tipping and rule == "share":
        g = tipping_on or next(iter(graphs))
        if g not in graphs:
            raise ValueError(f"tipping_on {g!r} is not one of the graphs")
        q, bands = tipping_point(graphs[g], Y, W, pi, rng, n_perturb=n_perturb, r=r)
        tip = {"graph": g, "q_star": q, "bands": bands}
        warnings.append("the tipping point reflects only random perturbations of the network, not sampling "
                        "variability; in the case study it was nearly as often high with no spillover as "
                        "with a real effect, so read it only beside a test or interval")
    for name, after in (measured_after_treatment or {}).items():
        if after:
            warnings.append(f"network {name!r} was measured after treatment: ties formed in response to "
                            "treatment shifted the share-rule estimate by more than three times the effect in "
                            "the case study (uncentred estimate); the randomization test correctly did not reject "
                            "with no spillover, so the conflict between a large estimate and a non-rejecting test "
                            "is the visible sign. Prefer a network measured before treatment")
    if len(Y) < 400:
        warnings.append("fewer than 400 units: the case study did not test smaller samples")
    return Report(rows, union, tip, warnings, {"n": len(Y), "pi": pi, "rule": rule, "r": r, "centre": centre})


# ---------- command line ----------
def read_units(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or not {"id", "W", "Y"} <= set(rows[0]):
        raise ValueError("units file needs columns id, W, Y")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate unit ids")
    return ids, np.array([float(r["W"]) for r in rows]), np.array([float(r["Y"]) for r in rows])


def read_edges(path, ids):
    pos = {u: i for i, u in enumerate(ids)}
    A = np.zeros((len(ids), len(ids)))
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            a, b = r["source"], r["target"]
            if a not in pos or b not in pos:
                raise ValueError(f"edge {a}-{b} names a unit not in the units file")
            if a != b:
                A[pos[a], pos[b]] = A[pos[b], pos[a]] = 1.0
    return A


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("units")
    ap.add_argument("--pi", type=float, required=True)
    ap.add_argument("--graph", action="append", required=True, help="name=edges.csv (repeatable)")
    ap.add_argument("--rule", default="share", choices=["share", "any"])
    ap.add_argument("--r", type=int, default=R_PC)
    ap.add_argument("--after-treatment", action="append", default=[], help="name of a network measured after treatment")
    ap.add_argument("--recorded-share", action="append", default=[],
                    help="name=p: known probability p that a true tie was recorded in that network (repeatable)")
    ap.add_argument("--centre", default="none", choices=["none", "arm"],
                    help="centre outcomes within treatment arm before the share-rule estimate")
    ap.add_argument("--no-tipping", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    ids, W, Y = read_units(a.units)
    graphs = {}
    for g in a.graph:
        name, _, path = g.partition("=")
        graphs[name] = read_edges(path, ids)
    shares = {}
    for s in a.recorded_share:
        name, _, p = s.partition("=")
        try:
            shares[name] = float(p)
        except ValueError:
            ap.error(f"--recorded-share needs name=p, got {s!r}")
    rep = audit(Y, W, a.pi, graphs, rule=a.rule, r=a.r, tipping=not a.no_tipping, seed=a.seed,
                recorded_share=shares or None, centre=a.centre,
                measured_after_treatment={n: True for n in a.after_treatment})
    print(rep.summary())
    return rep


if __name__ == "__main__":
    main()
