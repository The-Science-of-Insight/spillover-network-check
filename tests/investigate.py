"""Active synthesis: our own investigation of one candidate, bounded at four rounds.

Data Science Methods, issue 17 (2026-12-15), theme "interference-graph-error" (which errors in an assumed
interference network bias spillover estimates). Our own simulations, not peer reviewed, not evidence for the
theme's grade.

Opening question: when a team estimates a spillover effect from a randomised experiment using a network it
measured imperfectly, which network errors bias the estimate in a setting like Li, Wang and Li's, does the
answer depend on the exposure rule, and can the checks the papers propose (rescaling for known missing ties,
a union of candidate graphs, a tipping-point perturbation check) tell a team whether its conclusion is
safe? We set no expected answer. Each round's question was chosen after reading the previous round's
result, and every round is reported.

Run everything:   python investigate.py
Run one round:    python investigate.py R2
Faster, rougher:  python investigate.py --scale 0.25      (numpy only; also runs in the browser)

Setting (Li and Wager's random-graph model, as used by Li, Wang and Li): each unit has a latent type
U ~ Unif[0, 1]; ties are independent with probability rho * G(U_i, U_j), G(u, v) = 27/4 uv (1 - uv)^2;
treatments are independent Bernoulli(pi); outcomes are Y_i = 0.5 (W_i + U_i x_i)^2 + noise, x_i the share
of i's true neighbours who are treated. The estimand is the average indirect effect (AIE), computed exactly
for the realised graph and types. The functions weights(), pc_estimate(), unbiased_estimate(),
top_eigvecs(), perturb_delete_add(), tipping_point(), randomization_test() and centre_within_arm() are the
ones the tool
network_spillover_audit.py packages; the tests check that the tool reproduces them exactly.
"""
import json, os, sys, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # one thread: faster for these small matrices
import numpy as np

SEED, SCALE = 20261215, 1.0
N_DENSE = 600                  # units in the dense design (rounds 1, 3, 4)
PI = 0.5                       # treatment probability in the dense design
NOISE = 0.2                    # outcome noise sd
R_PC = 3                       # principal components balanced (as in Li, Wang and Li)


def reps(n):
    return max(10, int(round(n * SCALE)))


# ---------- simulated world ----------
def graphon(u, v):
    uv = np.multiply.outer(u, v)
    return 27.0 / 4.0 * uv * (1 - uv) ** 2


def graphon_mirror(u, v):
    """A wrong candidate: the same graphon on 1 - U, so it links other pairs at the same density."""
    return graphon(1 - u, 1 - v)


def draw_graph(U, rho, rng, kernel=graphon):
    n = len(U)
    P = np.minimum(1.0, rho * kernel(U, U))
    A = np.triu(rng.random((n, n)) < P, 1)
    return (A | A.T).astype(float)


def share_outcomes(A, W, U, rng, spill=True):
    """Y = 0.5 (W + U x)^2 + noise, x = share of treated true neighbours (0 for isolated units). With
    spill=False every unit's exposure is fixed at PI, so other units' treatments have no effect."""
    N = A.sum(1)
    M = A @ W
    x = np.where(N > 0, M / np.maximum(N, 1), 0.0) if spill else np.full(len(W), PI)
    return 0.5 * (W + U * x) ** 2 + rng.normal(0, NOISE, len(W))


def exact_aie(A, U, pi):
    """Finite-population AIE for the share rule: sum over i of the expected effect on Y_i of switching
    each true neighbour's treatment, averaged over units (exact for the quadratic outcome)."""
    N = A.sum(1)
    Ns = np.maximum(N, 1)
    per = U * (pi + U * pi * (N - 1) / Ns + U / (2 * Ns))
    return float(np.mean(np.where(N > 0, per, 0.0)))


# ---------- the methods packaged in the tool ----------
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


def summ(est, truth):
    e = np.asarray(est) - np.asarray(truth)
    sd = float(np.std(est, ddof=1))
    return {"bias": float(np.mean(e)), "sd": sd, "rmse": float(np.sqrt(np.mean(e ** 2))),
            "bias_in_sd": float(np.mean(e) / sd), "bias_se": float(np.std(e, ddof=1) / np.sqrt(len(e)))}


def dense_world(rng, n=N_DENSE, spill=True):
    U = rng.random(n)
    rho = n ** -0.4
    A = draw_graph(U, rho, rng)
    W = (rng.random(n) < PI).astype(float)
    Y = share_outcomes(A, W, U, rng, spill)
    return U, rho, A, W, Y


# ---------- round 1 ----------
def round1(rng):
    R = reps(100)
    keys = ["true", "del_10", "del_30", "del_10_rescaled", "del_30_rescaled", "add_10", "add_30",
            "wrong", "union"]
    est = {k: [] for k in keys}
    ub = {k: [] for k in ["true", "del_30", "add_30"]}
    tau, deg, union_ties_ratio = [], [], []
    est_c = []                 # arm-centred estimate on the true network (added after review 1; no random numbers)
    for _ in range(R):
        U, rho, A, W, Y = dense_world(rng)
        tau.append(exact_aie(A, U, PI))
        deg.append(A.sum(1).mean())
        est["true"].append(pc_estimate(A, Y, W, PI))
        est_c.append(pc_estimate(A, centre_within_arm(Y, W), W, PI))
        ub["true"].append(unbiased_estimate(A, Y, W, PI))
        for q in (0.1, 0.3):
            D = delete_ties(A, q, rng)
            k = n_ties(A) - n_ties(D)
            e = pc_estimate(D, Y, W, PI)
            est[f"del_{int(q * 100)}"].append(e)
            est[f"del_{int(q * 100)}_rescaled"].append(e / (1 - q))
            Ad = add_ties(A, k, rng)
            est[f"add_{int(q * 100)}"].append(pc_estimate(Ad, Y, W, PI))
            if q == 0.3:
                ub["del_30"].append(unbiased_estimate(D, Y, W, PI))
                ub["add_30"].append(unbiased_estimate(Ad, Y, W, PI))
        Wr = draw_graph(U, rho, rng, graphon_mirror)
        Un = np.maximum(A, Wr)
        union_ties_ratio.append(n_ties(Un) / n_ties(A))
        est["wrong"].append(pc_estimate(Wr, Y, W, PI))
        # the union of two rank-3 candidates is balanced on 6 components, as the paper does for unions
        est["union"].append(pc_estimate(Un, Y, W, PI, r=2 * R_PC))
    out = {"reps": R, "n": N_DENSE, "pi": PI, "mean_degree": float(np.mean(deg)),
           "tau_mean": float(np.mean(tau)), "union_ties_ratio": float(np.mean(union_ties_ratio)),
           "pc": {k: summ(v, tau) for k, v in est.items()},
           "unbiased": {k: summ(v, tau) for k, v in ub.items()}}
    out["pc_arm_centred"] = {"true": summ(est_c, tau)}
    out["pc_paired_diff_vs_true"] = {k: summ(np.subtract(v, est["true"]), np.zeros(R)) for k, v in est.items()
                                     if k != "true"}
    out["pc_del_30_bias_share_of_tau"] = out["pc"]["del_30"]["bias"] / out["tau_mean"]
    out["pc_del_10_bias_share_of_tau"] = out["pc"]["del_10"]["bias"] / out["tau_mean"]
    return out


# ---------- round 2: the "any treated friend" rule ----------
N_SPARSE = 1500                # units in the sparse design (round 2)
DEG_SPARSE = 3.0               # target mean degree in the sparse design
GRAPHON_MEAN = 351.0 / 576.0   # integral of the graphon over the unit square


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


def round2(rng):
    R = reps(200)
    n = N_SPARSE
    rho = DEG_SPARSE / ((n - 1) * GRAPHON_MEAN)
    keys = ["true", "del_10", "del_30", "add_10", "add_30", "wrong", "union"]
    est = {k: [] for k in keys}
    tau, deg, iso, flip_add30, flip_del30 = [], [], [], [], []
    for _ in range(R):
        U = rng.random(n)
        A = draw_graph(U, rho, rng)
        W = (rng.random(n) < PI).astype(float)
        c = 0.5 + U                                   # unit-level effect of any treated true neighbour
        E = any_exposure(A, W)
        Y = U + W + c * E + rng.normal(0, NOISE, n)
        N = A.sum(1)
        tau.append(float(np.mean(c[N > 0])))
        deg.append(float(N.mean()))
        iso.append(float(np.mean(N == 0)))
        est["true"].append(hajek_any(A, Y, W, PI))
        for q in (0.1, 0.3):
            D = delete_ties(A, q, rng)
            k = n_ties(A) - n_ties(D)
            Ad = add_ties(A, k, rng)
            est[f"del_{int(q * 100)}"].append(hajek_any(D, Y, W, PI))
            est[f"add_{int(q * 100)}"].append(hajek_any(Ad, Y, W, PI))
            if q == 0.3:
                c0 = W == 0
                flip_del30.append(float(np.mean(any_exposure(D, W)[c0] != E[c0])))
                flip_add30.append(float(np.mean(any_exposure(Ad, W)[c0] != E[c0])))
        Wr = draw_graph(U, rho, rng, graphon_mirror)
        est["wrong"].append(hajek_any(Wr, Y, W, PI))
        est["union"].append(hajek_any(np.maximum(A, Wr), Y, W, PI))
    out = {"reps": R, "n": n, "mean_degree": float(np.mean(deg)), "isolated_share": float(np.mean(iso)),
           "tau_mean": float(np.mean(tau)),
           "exposure_misread_del_30": float(np.mean(flip_del30)),
           "exposure_misread_add_30": float(np.mean(flip_add30)),
           "hajek": {k: summ(v, tau) for k, v in est.items()}}
    for k in keys:
        out[f"bias_share_of_tau_{k}"] = out["hajek"][k]["bias"] / out["tau_mean"]
    return out


# ---------- round 3: does the tipping point tell a real effect from none? ----------
N_CHECK = 400                  # units in rounds 3 and 4 (smaller, because the check needs many eigendecompositions)


def check_world(rng, spill, n=N_CHECK):
    return dense_world(rng, n=n, spill=spill)


def round3(rng):
    R = reps(40)
    out = {"reps": R, "n": N_CHECK, "grid_max": 0.5, "n_perturb": 10}
    for cond, spill in (("null", False), ("effect", True)):
        qs, pos, rej, est, tau = [], [], [], [], []
        for _ in range(R):
            U, rho, A, W, Y = check_world(rng, spill)
            e = pc_estimate(A, Y, W, PI)
            q, _ = tipping_point(A, Y, W, PI, rng, n_perturb=10, stop=True)
            qs.append(np.inf if q is None else q)
            pos.append(e > 0)
            est.append(e)
            tau.append(exact_aie(A, U, PI) if spill else 0.0)
            rej.append(randomization_test(A, Y, W, PI, rng, n_draws=200) <= 0.05)
        qs = np.array(qs)
        k_stable = int(np.sum(qs > 0.5))
        k_robust = int(np.sum(qs >= 0.3))
        k_rej = int(np.sum(rej))
        out[cond] = {"tau_mean": float(np.mean(tau)), "estimate_mean": float(np.mean(est)),
                     "estimate_sd": float(np.std(est, ddof=1)), "positive": float(np.mean(pos)),
                     "q_star_le_0_2": float(np.mean(qs <= 0.2)),
                     "q_star_ge_0_3": k_robust / R, "q_star_ge_0_3_ci95": wilson(k_robust, R),
                     "stable_to_0_5": k_stable / R, "stable_to_0_5_ci95": wilson(k_stable, R),
                     "randomization_reject": k_rej / R, "randomization_reject_ci95": wilson(k_rej, R)}
    out["robust_gap"] = out["effect"]["q_star_ge_0_3"] - out["null"]["q_star_ge_0_3"]
    return out


# ---------- round 4: errors that depend on treatment ----------
def add_ties_among(A, k, members, rng):
    """Add k ties uniformly at random among unconnected pairs of the given member units (for example the
    treated units, when ties are recorded after treatment and treated units link to each other)."""
    A = np.asarray(A, float)
    idx = np.flatnonzero(members)
    sub = A[np.ix_(idx, idx)]
    new = add_ties(sub, k, rng) - sub
    B = A.copy()
    B[np.ix_(idx, idx)] += new
    return B


def round4(rng):
    R = reps(100)
    out = {"reps": R, "n": N_CHECK, "added_share": 0.1}
    for cond, spill in (("null", False), ("effect", True)):
        est = {k: [] for k in ("true", "random_add", "treated_add")}
        est_c = {k: [] for k in est}     # arm-centred estimates (added after review 1; no random numbers)
        rej = {k: 0 for k in est}
        tau = []
        for _ in range(R):
            U, rho, A, W, Y = check_world(rng, spill)
            k = int(round(0.1 * n_ties(A)))
            graphs = {"true": A, "random_add": add_ties(A, k, rng),
                      "treated_add": add_ties_among(A, k, W == 1, rng)}
            tau.append(exact_aie(A, U, PI) if spill else 0.0)
            focal = rng.random(len(W)) < 0.5
            for g, G in graphs.items():
                est[g].append(pc_estimate(G, Y, W, PI))
                est_c[g].append(pc_estimate(G, centre_within_arm(Y, W), W, PI))
                rej[g] += int(randomization_test(G, Y, W, PI, rng, n_draws=200, focal=focal) <= 0.05)
        out[cond] = {"tau_mean": float(np.mean(tau)),
                     "pc": {g: summ(v, tau) for g, v in est.items()},
                     "pc_shift_vs_true": {g: summ(np.subtract(v, est["true"]), np.zeros(R))
                                          for g, v in est.items() if g != "true"},
                     "pc_arm_centred": {g: summ(v, tau) for g, v in est_c.items()},
                     "pc_arm_centred_shift_vs_true": {g: summ(np.subtract(v, est_c["true"]), np.zeros(R))
                                                      for g, v in est_c.items() if g != "true"},
                     "randomization_reject": {g: v / R for g, v in rej.items()},
                     "randomization_reject_ci95": {g: wilson(v, R) for g, v in rej.items()}}
    return out


ROUNDS = {"R1": round1, "R2": round2, "R3": round3, "R4": round4}


def _own_sha():
    """sha256 of this file, so the article can show which code produced its numbers (None in a browser)."""
    try:
        import hashlib
        with open(__file__, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except Exception:
        return None


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return round(float(o), 6)
    if isinstance(o, np.integer):
        return int(o)
    return o


def main(argv):
    global SCALE
    if "--scale" in argv:
        SCALE = float(argv[argv.index("--scale") + 1])
    which = [a for a in argv if a in ROUNDS] or list(ROUNDS)
    out = {"seed": SEED, "scale": SCALE, "code_sha256": _own_sha(), "results": {}}
    for k in which:
        t0 = time.time()
        r = ROUNDS[k](np.random.default_rng([SEED, int(k[1])]))
        r["seconds"] = round(time.time() - t0, 1)
        out["results"][k] = _clean(r)
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
