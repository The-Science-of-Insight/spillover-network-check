"""Tests for network_spillover_audit: it must reproduce the case study's four rounds exactly and refuse bad input.

Run: python3 -B test_network_spillover_audit.py   (or pytest). The four-round reproduction takes about two minutes."""
from conftest import load_study
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
inv = load_study()  # noqa: E402
import network_spillover_audit as nsa  # noqa: E402

SHARED = ("weights", "top_eigvecs", "pc_estimate", "unbiased_estimate", "delete_ties", "add_ties", "n_ties",
          "perturb_delete_add", "tipping_point", "randomization_test", "wilson", "any_exposure", "hajek_any",
          "centre_within_arm")


def _results():
    with open(os.path.join(HERE, "results.json")) as fh:
        return json.load(fh)


def _rerun_with_tool(rid):
    """Run one round of investigate.py with every shared function swapped for the tool's."""
    saved = {k: getattr(inv, k) for k in SHARED}
    try:
        for k in SHARED:
            setattr(inv, k, getattr(nsa, k))
        r = inv.ROUNDS[rid](np.random.default_rng([inv.SEED, int(rid[1])]))
    finally:
        for k, v in saved.items():
            setattr(inv, k, v)
    r = inv._clean(r)
    r.pop("seconds", None)
    return r


def _expected(rid):
    r = dict(_results()["results"][rid])
    r.pop("seconds", None)
    return r


def test_round1_reproduced():
    got, exp = _rerun_with_tool("R1"), _expected("R1")
    assert got == exp
    assert abs(got["pc_paired_diff_vs_true"]["del_30_rescaled"]["bias"]) < 2 * got["pc_paired_diff_vs_true"]["del_30_rescaled"]["bias_se"]


def test_round2_reproduced():
    assert _rerun_with_tool("R2") == _expected("R2")


def test_round3_reproduced():
    assert _rerun_with_tool("R3") == _expected("R3")


def test_round4_reproduced():
    got = _rerun_with_tool("R4")
    assert got == _expected("R4")
    assert got["null"]["pc_shift_vs_true"]["treated_add"]["bias"] > 1.0
    # arm-centring removes most of the treated-tie shift
    assert abs(got["null"]["pc_arm_centred_shift_vs_true"]["treated_add"]["bias"]) < 0.1


def _world(seed=7, n=400):
    rng = np.random.default_rng(seed)
    return inv.dense_world(rng, n=n)


def test_rescaling_is_one_over_p():
    U, rho, A, W, Y = _world()
    rep = nsa.audit(Y, W, 0.5, {"g": A}, recorded_share={"g": 0.8}, tipping=False, test=False)
    assert abs(rep.rows["g"]["rescaled"] - rep.rows["g"]["estimate"] / 0.8) < 1e-12
    assert rep.rows["g"]["estimate"] == nsa.pc_estimate(A, Y, W, 0.5)


def test_union_and_warnings():
    U, rho, A, W, Y = _world()
    B = inv.draw_graph(U, rho, np.random.default_rng(1), inv.graphon_mirror)
    rep = nsa.audit(Y, W, 0.5, {"a": A, "b": B}, n_perturb=5, n_draws=50,
                    measured_after_treatment={"b": True})
    assert rep.union["ties"] == nsa.n_ties(np.maximum(A, B))
    assert abs(rep.union["estimate"] - nsa.pc_estimate(np.maximum(A, B), Y, W, 0.5, 6)) < 1e-12
    text = rep.summary()
    assert "measured after treatment" in text and "not a significance test" in text


def test_centre_option_default_unchanged():
    U, rho, A, W, Y = _world()
    base = nsa.audit(Y, W, 0.5, {"g": A}, tipping=False, n_draws=50, seed=3)
    cen = nsa.audit(Y, W, 0.5, {"g": A}, tipping=False, n_draws=50, seed=3, centre="arm")
    assert base.rows["g"]["estimate"] == nsa.pc_estimate(A, Y, W, 0.5)
    assert cen.rows["g"]["estimate"] == nsa.pc_estimate(A, nsa.centre_within_arm(Y, W), W, 0.5)
    assert base.rows["g"]["p_value"] == cen.rows["g"]["p_value"]
    assert np.allclose([nsa.centre_within_arm(Y, W)[W == a].mean() for a in (0, 1)], 0)


def _sbm(n=500, seed=0):
    rng = np.random.default_rng(seed)
    z = np.repeat(np.arange(4), n // 4)
    P = np.where(z[:, None] == z[None, :], 0.1, 0.01)
    A = np.triu(rng.random((n, n)) < P, 1)
    return (A | A.T).astype(float)


def test_centring_removes_direct_effect_leak():
    """Four-block network, direct effect 2, no spillover: the uncentred PC estimate is biased by about
    -2 * direct_leak; the arm-centred one is not."""
    A = _sbm()
    V = nsa.top_eigvecs(A, nsa.R_PC)
    leak = nsa.direct_effect_leak(A, vecs=V)
    rng = np.random.default_rng(1)
    raw, cen = [], []
    for _ in range(400):
        W = (rng.random(len(A)) < 0.5).astype(float)
        Y = 2.0 * W + rng.normal(0, 1, len(A))
        raw.append(nsa.pc_estimate(A, Y, W, 0.5, vecs=V))
        cen.append(nsa.pc_estimate(A, nsa.centre_within_arm(Y, W), W, 0.5, vecs=V))
    se_raw, se_cen = np.std(raw, ddof=1) / 20, np.std(cen, ddof=1) / 20
    assert -2 * leak < -0.1
    assert abs(np.mean(raw) + 2 * leak) < 3 * se_raw
    assert np.mean(raw) < -3 * se_raw
    assert abs(np.mean(cen)) < 3 * se_cen


def test_conflict_warning():
    """Ties among treated units, no spillover: the estimate is large, the test does not reject, and audit()
    should flag the conflict; on the true network it should mostly stay quiet."""
    rng = np.random.default_rng(11)
    flagged = {"true": 0, "treated_add": 0}
    for i in range(10):
        U, rho, A, W, Y = inv.dense_world(rng, n=400, spill=False)
        k = int(round(0.1 * nsa.n_ties(A)))
        for g, B in (("true", A), ("treated_add", inv.add_ties_among(A, k, W == 1, rng))):
            rep = nsa.audit(Y, W, 0.5, {g: B}, tipping=False, n_draws=200, seed=i)
            flagged[g] += any("disagree" in w for w in rep.warnings)
    assert flagged["treated_add"] >= 7 and flagged["true"] <= 2, flagged


def test_names_and_nan_warning():
    U, rho, A, W, Y = _world()
    for kw in (dict(recorded_share={"nope": 0.8}), dict(measured_after_treatment={"nope": True}),
               dict(centre="mean")):
        try:
            nsa.audit(Y, W, 0.5, {"g": A}, tipping=False, test=False, **kw)
        except ValueError:
            continue
        raise AssertionError(f"accepted {kw}")
    # a star around a treated centre: every untreated unit with a neighbour is exposed, so the any-rule is nan
    n = 60
    S = np.zeros((n, n))
    S[0, 1:] = S[1:, 0] = 1
    Wst = np.r_[1.0, (np.arange(1, n) % 2).astype(float)]
    rep = nsa.audit(np.arange(n, dtype=float), Wst, 0.5, {"star": S}, rule="any", tipping=False, test=False)
    assert any("undefined" in w for w in rep.warnings)


def test_add_ties_adds_exactly_k_new_ties():
    rng = np.random.default_rng(0)
    U, rho, A, W, Y = _world()
    B = nsa.add_ties(A, 500, rng)
    assert nsa.n_ties(B) - nsa.n_ties(A) == 500 and np.all(B >= A) and np.array_equal(B, B.T)


def test_bad_input_refused():
    U, rho, A, W, Y = _world(n=60)
    bad = [
        dict(Y=Y[:-1], W=W, pi=0.5, graphs={"g": A}),
        dict(Y=Y, W=W * 2, pi=0.5, graphs={"g": A}),
        dict(Y=Y, W=W, pi=1.0, graphs={"g": A}),
        dict(Y=Y, W=W, pi=0.5, graphs={}),
        dict(Y=Y, W=W, pi=0.5, graphs={"g": A[:-1, :-1]}),
        dict(Y=Y, W=W, pi=0.5, graphs={"g": np.triu(A)}),
        dict(Y=Y, W=W, pi=0.5, graphs={"g": A * 0.5}),
        dict(Y=np.where(np.arange(60) == 0, np.nan, Y), W=W, pi=0.5, graphs={"g": A}),
        dict(Y=Y, W=W, pi=0.5, graphs={"g": A}, rule="all"),
        dict(Y=Y, W=W, pi=0.5, graphs={"g": A}, recorded_share={"g": 0.0}),
    ]
    for kw in bad:
        try:
            nsa.audit(tipping=False, test=False, **kw)
        except ValueError:
            continue
        raise AssertionError(f"accepted bad input {sorted(kw)}")


def test_cli():
    U, rho, A, W, Y = _world(n=120)
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "units.csv"), "w") as fh:
            fh.write("id,W,Y\n" + "".join(f"u{i},{int(W[i])},{float(Y[i])!r}\n" for i in range(len(W))))
        with open(os.path.join(d, "edges.csv"), "w") as fh:
            i, j = np.nonzero(np.triu(A, 1))
            fh.write("source,target\n" + "".join(f"u{a},u{b}\n" for a, b in zip(i, j)))
        out = subprocess.run([sys.executable, "-B", nsa.__file__,
                              os.path.join(d, "units.csv"), "--pi", "0.5", "--graph", "g=" + os.path.join(d, "edges.csv"),
                              "--no-tipping", "--recorded-share", "g=0.8"], capture_output=True, text=True,
                             check=True).stdout
    assert f"{nsa.pc_estimate(A, Y, W, 0.5):+.4f}" in out
    assert f"rescaled(1/p)={nsa.pc_estimate(A, Y, W, 0.5) / 0.8:+.4f}" in out


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = failed = 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
            print("ok  ", name)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print("FAIL", name, repr(e))
    print(f"{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
