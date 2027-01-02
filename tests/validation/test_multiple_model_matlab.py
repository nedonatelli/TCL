"""``multiple_model_pred`` / ``multiple_model_update`` (IMM, AMM, GPB1, GPB2).

REFERENCE: MATLAB ``multipleModelPred`` / ``multipleModelUpdate`` over a
15-step scenario with models of unequal state dimension (4, 5 and 6; the
5-state model's last element does not mix) and two missed detections
(``scripts/matlab_capture/capture_multiple_model.m``). The IMM is pinned
against a MATLAB copy with one line corrected: on a missed detection
MATLAB's IMM keeps the prior model probabilities, while the port (like
MATLAB's own GPB1 and GPB2 paths) propagates them through the transition
matrix.

Independent of MATLAB: one model reduces every algorithm to a Kalman filter,
and with equal-dimension models the IMM equals pytcl's IMM primitives
composed in MATLAB's order.
"""

from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import block_diag

from pytcl.dynamic_estimation.imm import (
    combine_estimates,
    compute_mixing_probabilities,
    mix_states,
    multiple_model_pred,
    multiple_model_update,
)
from pytcl.dynamic_estimation.kalman.linear import kf_predict, kf_update

FIXTURES = Path(__file__).parent.parent / "fixtures" / "matlab"
ALGS = {1: "IMM", 2: "AMM", 3: "GPB1", 4: "GPB2"}
MISSED = (6, 11)
STEPS = 15

T = 1.0
F4 = np.array([[1, 0, T, 0], [0, 1, 0, T], [0, 0, 1, 0], [0, 0, 0, 1.0]])
G4 = np.array([[T**2 / 2, 0], [0, T**2 / 2], [T, 0], [0, T]])
F5 = np.block(
    [[F4, np.array([[0], [0], [T], [0]])], [np.zeros((1, 4)), np.ones((1, 1))]]
)
F6 = np.array(
    [
        [1, 0, T, 0, T**2 / 2, 0],
        [0, 1, 0, T, 0, T**2 / 2],
        [0, 0, 1, 0, T, 0],
        [0, 0, 0, 1, 0, T],
        [0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 1.0],
    ]
)
G6 = np.array(
    [[T**3 / 6, 0], [0, T**3 / 6], [T**2 / 2, 0], [0, T**2 / 2], [T, 0], [0, T]]
)
R = 0.5 * np.eye(2)
LAMBDA = np.array([[0.90, 0.05, 0.05], [0.05, 0.90, 0.05], [0.10, 0.10, 0.80]])
NSD = [4, 5, 6]
NMD = [4, 4, 6]
MU0 = np.array([0.5, 0.3, 0.2])


def _q4(q):
    return q * (G4 @ G4.T)


def _lin_pred(F, Q):
    return lambda x, P: (F @ x, F @ P @ F.T + Q)


def _lin_update(x, P, z, R):
    H = np.hstack([np.eye(2), np.zeros((2, len(x) - 2))])
    S = H @ P @ H.T + R
    K = np.linalg.solve(S.T, (P @ H.T).T).T
    innov = z - H @ x
    return x + K @ innov, P - K @ S @ K.T, innov, S


TRANS_UNEQUAL = [
    _lin_pred(F4, _q4(0.1)),
    _lin_pred(F5, block_diag(_q4(0.1), 0.01)),
    _lin_pred(F6, 0.05 * (G6 @ G6.T)),
]
TRANS_GPB1 = [_lin_pred(F4, _q4(q)) for q in (0.01, 1.0, 10.0)]


def _z(k):
    if k in MISSED:
        return None
    return np.array([3 * k + 2 * np.sin(0.7 * k), 0.5 * k**2 / 10 + np.cos(0.4 * k)])


def _initial(alg):
    if alg == "GPB1":
        return np.array([0, 0, 3, 0.0]), np.diag([1, 1, 0.5, 0.5])
    x = np.zeros((6, 3))
    x[:4, 0] = [0, 0, 3, 0]
    x[:5, 1] = [0, 0, 3, 0, 0]
    x[:, 2] = [0, 0, 3, 0, 0, 0.1]
    P = np.zeros((6, 6, 3))
    P[:4, :4, 0] = np.diag([1, 1, 0.5, 0.5])
    P[:5, :5, 1] = np.diag([1, 1, 0.5, 0.5, 0.1])
    P[:, :, 2] = np.diag([1, 1, 0.5, 0.5, 0.05, 0.05])
    return x, P


def _run(alg):
    x, P = _initial(alg)
    mu = MU0.copy()
    trans, nsd, nmd = (
        (TRANS_GPB1, None, None) if alg == "GPB1" else (TRANS_UNEQUAL, NSD, NMD)
    )
    rows = []
    for k in range(1, STEPS + 1):
        xp, Pp = multiple_model_pred(alg, x, P, trans, nsd, nmd)
        res = multiple_model_update(
            alg, xp, Pp, _z(k), R, _lin_update, mu, LAMBDA, nsd, nmd
        )
        x, P, mu = res.x_post, res.P_post, res.mu_post
        rows.append(
            {
                "mu": res.mu_post,
                "x_merged": res.x_merged,
                "P_merged": res.P_merged.ravel(order="F"),
                "x_post": x.ravel(order="F"),
                "P_post": P.ravel(order="F"),
            }
        )
    return rows


def _ref_blocks(row):
    return {
        "mu": row[2:5],
        "x_merged": row[5:9],
        "P_merged": row[9:25],
        "x_post": row[25:43],
        "P_post": row[43:151],
    }


def _assert_matches(rows, ref, steps, rtol):
    for k in steps:
        want = _ref_blocks(ref[k - 1])
        for key, got in rows[k - 1].items():
            w = want[key][: got.size]
            err = np.abs(got - w).max() / np.abs(w).max()
            assert err < rtol, f"step {k} {key}: {err:.2e}"


def _load(name):
    return np.loadtxt(FIXTURES / name, delimiter=",")


_REF = _load("multiple_model.csv")
_REF_IMM_PATCHED = _load("multiple_model_imm_patched.csv")


@pytest.mark.matlab_validated
class TestMatchesMatlab:
    @pytest.mark.parametrize("alg_id", [2, 3, 4], ids=["AMM", "GPB1", "GPB2"])
    def test_amm_gpb1_gpb2(self, alg_id):
        ref = _REF[_REF[:, 0] == alg_id]
        _assert_matches(_run(ALGS[alg_id]), ref, range(1, STEPS + 1), 1e-13)

    def test_imm_against_corrected_matlab(self):
        _assert_matches(_run("IMM"), _REF_IMM_PATCHED, range(1, STEPS + 1), 1e-13)

    def test_imm_matches_unmodified_matlab_until_the_first_miss(self):
        ref = _REF[_REF[:, 0] == 1]
        _assert_matches(_run("IMM"), ref, range(1, MISSED[0]), 1e-13)

    def test_imm_missed_detection_deviation_is_real(self):
        """Unmodified MATLAB keeps mu_prev at step 6; the port does not."""
        ref = _REF[_REF[:, 0] == 1]
        rows = _run("IMM")
        assert np.abs(rows[5]["mu"] - ref[5, 2:5]).max() > 1e-3
        np.testing.assert_allclose(ref[5, 2:5], ref[4, 2:5], rtol=0, atol=0)


class TestSingleModelIsKalman:
    @pytest.mark.parametrize("alg", ["IMM", "AMM", "GPB1", "GPB2"])
    def test_reduces_to_kalman_filter(self, alg):
        Q = _q4(0.3)
        f = _lin_pred(F4, Q)
        H = np.hstack([np.eye(2), np.zeros((2, 2))])
        x0, P0 = np.array([0, 0, 3, 0.0]), np.diag([1, 1, 0.5, 0.5])
        x = x0 if alg == "GPB1" else x0[:, None].copy()
        P = P0 if alg == "GPB1" else P0[:, :, None].copy()
        xk, Pk = x0.copy(), P0.copy()
        mu = np.array([1.0])
        for k in range(1, 9):
            xp, Pp = multiple_model_pred(alg, x, P, [f])
            res = multiple_model_update(
                alg, xp, Pp, _z(k), R, _lin_update, mu, np.eye(1)
            )
            x, P, mu = res.x_post, res.P_post, res.mu_post
            pred = kf_predict(xk, Pk, F4, Q)
            if _z(k) is None:
                xk, Pk = pred.x, pred.P
            else:
                upd = kf_update(pred.x, pred.P, _z(k), H, R)
                xk, Pk = upd.x, upd.P
            assert mu.tolist() == [1.0]
            np.testing.assert_allclose(res.x_merged, xk, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(res.P_merged, Pk, rtol=1e-12, atol=1e-12)


class TestImmMatchesPrimitives:
    def test_equal_dimensions(self):
        """MATLAB's order -- predict, mix, update, combine -- from pytcl's IMM
        primitives, which share no code with the port's mixing."""
        H = np.hstack([np.eye(2), np.zeros((2, 2))])
        Qs = [_q4(q) for q in (0.01, 1.0, 10.0)]
        trans = [_lin_pred(F4, Q) for Q in Qs]
        x0, P0 = np.array([0, 0, 3, 0.0]), np.diag([1, 1, 0.5, 0.5])
        x = np.stack([x0] * 3, axis=1)
        P = np.stack([P0] * 3, axis=2)
        mu = MU0.copy()
        xs, Ps, mu_ref = [x0.copy()] * 3, [P0.copy()] * 3, MU0.copy()
        for k in range(1, STEPS + 1):
            z = _z(k)
            if z is None:
                continue
            xp, Pp = multiple_model_pred("IMM", x, P, trans)
            res = multiple_model_update("IMM", xp, Pp, z, R, _lin_update, mu, LAMBDA)
            x, P, mu = res.x_post, res.P_post, res.mu_post

            preds = [kf_predict(xs[j], Ps[j], F4, Qs[j]) for j in range(3)]
            mixing, c_bar = compute_mixing_probabilities(mu_ref, LAMBDA)
            mx, mP = mix_states([p.x for p in preds], [p.P for p in preds], mixing)
            upds = [kf_update(mx[j], mP[j], z, H, R) for j in range(3)]
            lik = np.array([u.likelihood for u in upds])
            mu_ref = c_bar * lik / np.sum(c_bar * lik)
            xs, Ps = [u.x for u in upds], [u.P for u in upds]
            xm, Pm = combine_estimates(xs, Ps, mu_ref)

            np.testing.assert_allclose(mu, mu_ref, rtol=1e-11, atol=1e-14)
            np.testing.assert_allclose(res.x_merged, xm, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(res.P_merged, Pm, rtol=1e-11, atol=1e-11)


class TestValidation:
    def test_unknown_algorithm(self):
        with pytest.raises(ValueError, match="Unknown algorithm"):
            multiple_model_pred("IMM2", np.zeros((2, 1)), np.zeros((2, 2, 1)), [None])
        with pytest.raises(ValueError, match="Unknown algorithm"):
            multiple_model_update(
                "imm", np.zeros((2, 1)), np.zeros((2, 2, 1)), None, None, None, [1.0]
            )

    @pytest.mark.parametrize("alg", ["IMM", "GPB1", "GPB2"])
    def test_transition_matrix_required(self, alg):
        with pytest.raises(ValueError, match="transition_matrix"):
            multiple_model_update(
                alg, np.zeros((2, 1)), np.zeros((2, 2, 1)), None, None, None, [1.0]
            )

    def test_amm_needs_no_transition_matrix(self):
        res = multiple_model_update(
            "AMM", np.zeros((2, 1)), np.eye(2)[:, :, None], None, None, None, [1.0]
        )
        assert res.mu_post.tolist() == [1.0]

    def test_all_likelihoods_underflow_gives_uniform(self):
        """MATLAB resets non-finite probabilities to uniform."""

        def h(x, P, z, R):
            return x, P, np.array([1e3]), np.array([[1e-6]])

        x = np.zeros((1, 2))
        P = np.ones((1, 1, 2))
        for alg in ("IMM", "AMM", "GPB1"):
            res = multiple_model_update(
                alg, x, P, np.zeros(1), None, h, [0.7, 0.3], np.eye(2)
            )
            assert res.mu_post.tolist() == [0.5, 0.5], alg
        xg = np.zeros((1, 2, 2))
        Pg = np.ones((1, 1, 2, 2))
        res = multiple_model_update(
            "GPB2", xg, Pg, np.zeros(1), None, h, [0.7, 0.3], np.eye(2)
        )
        assert res.mu_post.tolist() == [0.5, 0.5]


@pytest.mark.independent_oracle
def test_imm_missed_detection_propagates_the_model_probabilities():
    """With no measurement the posterior model probabilities are the Markov
    prediction Lambda' mu, normalized; MATLAB's IMM branch returns mu (#256).

    Reference: exact rational Markov propagation (fractions); inputs: one
    missed detection from MU0 with the fixture's Lambda.
    """
    qs = [_q4(q) for q in (0.01, 0.1, 1.0)]
    trans = [_lin_pred(F4, q) for q in qs]
    x0, P0 = np.array([0, 0, 3, 0.0]), np.diag([1, 1, 0.5, 0.5])
    xp, Pp = multiple_model_pred(
        "IMM", np.stack([x0] * 3, axis=1), np.stack([P0] * 3, axis=2), trans
    )
    res = multiple_model_update("IMM", xp, Pp, None, R, _lin_update, MU0, LAMBDA)

    lam = [[Fraction(str(v)) for v in row] for row in LAMBDA]
    mu = [Fraction(str(v)) for v in MU0]
    c_bar = [sum(lam[i][j] * mu[i] for i in range(3)) for j in range(3)]
    expected = np.array([float(c / sum(c_bar)) for c in c_bar])
    # measured 1.8e-16 relative
    np.testing.assert_allclose(res.mu_post, expected, rtol=1e-15, atol=0)
    # MATLAB's answer, mu unchanged, is far outside that tolerance
    assert np.max(np.abs(MU0 - expected)) > 0.01
