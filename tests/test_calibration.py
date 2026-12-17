import numpy as np
import pytest
from scipy.linalg import block_diag

from accelmo.fitting.bpm_readout import readout_matrices
from accelmo.fitting.priors import ZERO_MEAN_SIGMA, Priors, mean_prior
from accelmo.poco.calibration import (
    CalibrationBlocks,
    add_series,
    apply_prior,
    back_substitute,
    calibration_priors,
    full_system,
    joint_covariance,
    prior_loss,
    reduce_blocks,
)

rng = np.random.default_rng(0)
N_OBS, N_BPM, N_Q, N_G = 2, 7, 5, 3
#: Some BPMs read one plane only: the other plane's weight is 0.
SINGLE_PLANE = {1: 1, 4: 0}


def make_series(n):
    out = []
    for k in range(n):
        weights = rng.uniform(0.5, 2.0, size=(N_OBS, N_BPM))
        for bpm, blind in SINGLE_PLANE.items():
            weights[blind, bpm] = 0.0
        out.append(
            {
                "model": rng.normal(size=(N_OBS, N_BPM)),
                "quad": rng.normal(
                    size=(N_OBS, N_BPM)
                ),  # second order in the kick: the orbit is nonlinear in it
                "jac": rng.normal(size=(N_OBS, N_BPM, N_Q)),
                "delta": 0.7 + 0.1 * k,
                "targets": rng.normal(size=(N_OBS, N_BPM)),
                "weights": weights,
                "corr": k % N_G,
            }
        )
    return out


SERIES = make_series(6)


def orbit(s, q, g):
    """Orbit change at the kick K = (1 + g) * delta: linear in q, nonlinear in K. Returns (orbit, d/dq, d/dg)."""
    kick = (1 + g[s["corr"]]) * s["delta"]
    base = s["model"] + s["jac"] @ q
    return (
        base * kick + s["quad"] * kick**2,
        s["jac"] * kick,
        s["delta"] * (base + 2 * s["quad"] * kick),
    )


#: Readout layouts by parameters per BPM: gains, gains + roll, + an x offset, + x and y offsets.
OFFSET_PLANES = {2: (), 3: (), 4: (0,), 5: (0, 1)}


def n_matrix(k):
    return 2 if k == 2 else 3


def readings(b, m):
    """``M m + o`` per BPM from the readout parameters ``b`` (BPM by BPM), written out by hand."""
    k = len(b) // N_BPM
    p = b.reshape(N_BPM, k)
    theta = p[:, 2] if k > 2 else np.zeros(N_BPM)
    c, s = np.cos(theta), np.sin(theta)
    out = np.array([(1 + p[:, 0]) * (c * m[0] + s * m[1]), (1 + p[:, 1]) * (-s * m[0] + c * m[1])])
    for i, plane in enumerate(OFFSET_PLANES[k]):
        out[plane] += p[:, 3 + i]
    return out


def residual_vector(q, g, b):
    res = []
    for s in SERIES:
        m, _, _ = orbit(s, q, g)
        res.append(np.sqrt(s["weights"]) * (readings(b, m) - s["targets"]))
    return np.concatenate([r.ravel() for r in res])


def blocks_at(q, g, b):
    k = len(b) // N_BPM
    blocks = CalibrationBlocks(N_Q, N_G, len(b), k)
    params = b.reshape(N_BPM, k)
    m, dm, _ = readout_matrices(params[:, : n_matrix(k)])
    offset = np.zeros((N_BPM, 2))
    for i, plane in enumerate(OFFSET_PLANES[k]):
        offset[:, plane] = params[:, 3 + i]
    for s in SERIES:
        orb, jac, d_gain = orbit(s, q, g)
        add_series(
            blocks,
            orb,
            jac,
            d_gain[..., None],
            s["targets"],
            s["weights"],
            [0, 1],
            (m, dm, offset, list(OFFSET_PLANES[k])),
            np.arange(N_BPM),
            [s["corr"]],
        )
    blocks.symmetrise()
    return blocks


def point(per_bpm):
    return (
        rng.normal(size=N_Q) * 0.1,
        rng.normal(size=N_G) * 0.1,
        rng.normal(size=per_bpm * N_BPM) * 0.1,
    )


def dense_bb(blocks):
    return block_diag(*blocks.hess_bb)


@pytest.mark.parametrize("per_bpm", [2, 3, 4, 5])
def test_blocks_match_finite_difference(per_bpm):
    q, g, b = point(per_bpm)
    blocks = blocks_at(q, g, b)
    p0 = np.concatenate([q, g, b])

    def loss(p):
        r = residual_vector(p[:N_Q], p[N_Q : N_Q + N_G], p[N_Q + N_G :])
        return float(r @ r)

    assert np.isclose(blocks.loss, loss(p0))
    grad = np.concatenate([blocks.grad_u, blocks.grad_b])
    fd = np.array([(loss(p0 + e) - loss(p0 - e)) / 2e-6 for e in np.eye(len(p0)) * 1e-6])
    assert np.allclose(grad, fd, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("per_bpm", [2, 3, 4, 5])
def test_gauss_newton_hessian_matches_jacobian(per_bpm):
    q, g, b = point(per_bpm)
    blocks = blocks_at(q, g, b)
    p0 = np.concatenate([q, g, b])
    jac = np.array(
        [
            (
                residual_vector(*np.split(p0 + e, [N_Q, N_Q + N_G]))
                - residual_vector(*np.split(p0 - e, [N_Q, N_Q + N_G]))
            )
            / 2e-6
            for e in np.eye(len(p0)) * 1e-6
        ]
    ).T
    hess = 2.0 * jac.T @ jac
    n_u = N_Q + N_G
    assert np.allclose(blocks.hess_uu, hess[:n_u, :n_u], rtol=1e-5, atol=1e-7)
    assert np.allclose(blocks.hess_ub, hess[:n_u, n_u:], rtol=1e-5, atol=1e-7)
    # One BPM's readout only touches its own readings: the b block is block diagonal.
    assert np.allclose(dense_bb(blocks), hess[n_u:, n_u:], rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("per_bpm", [2, 3, 4, 5])
def test_schur_step_equals_dense_step(per_bpm):
    q, g, b = point(per_bpm)
    blocks = blocks_at(q, g, b)
    # the g/b scale degeneracy needs the prior
    apply_prior(
        blocks, np.concatenate([q, g]), b, calibration_priors(N_Q, N_G, 0.01), np.full(len(b), 1e4)
    )
    n_u = N_Q + N_G
    hess = np.block([[blocks.hess_uu, blocks.hess_ub], [blocks.hess_ub.T, dense_bb(blocks)]])
    grad = np.concatenate([blocks.grad_u, blocks.grad_b])
    dense = np.linalg.solve(hess, -grad)
    g_r, h_r = reduce_blocks(blocks)
    du = np.linalg.solve(h_r, -g_r)
    db = back_substitute(blocks, du)
    assert np.allclose(du, dense[:n_u])
    assert np.allclose(db, dense[n_u:])


@pytest.mark.parametrize("sigma", [0.1, ZERO_MEAN_SIGMA], ids=["loose", "tight"])
@pytest.mark.parametrize("per_bpm", [2, 3])
@pytest.mark.parametrize("planes", [(1,), (0, 1), (2,), (1, 2)], ids=["y", "xy", "roll", "y-roll"])
def test_mean_prior_step_equals_dense_step(per_bpm, planes, sigma):
    """A mean prior on a gain (or roll) couples every BPM: the Schur step and covariance are the dense ones."""
    if max(planes) >= per_bpm:
        pytest.skip("rolls need per_bpm 3")
    q, g, b = point(per_bpm)
    blocks = blocks_at(q, g, b)
    n_u, n_b = N_Q + N_G, len(b)
    groups = [np.arange(plane, n_b, per_bpm) for plane in planes]
    b_priors = Priors([mean_prior("mean", group, n_b, sigma) for group in groups], n_b)
    apply_prior(
        blocks,
        np.concatenate([q, g]),
        b,
        calibration_priors(N_Q, N_G, 0.01),
        np.full(n_b, 1e4),
        b_priors=b_priors,
    )
    rows = np.zeros((len(groups), n_b))
    for row, group in zip(rows, groups, strict=True):
        row[group] = 1.0 / len(group)
    hess = np.block([[blocks.hess_uu, blocks.hess_ub], [blocks.hess_ub.T, dense_bb(blocks)]])
    hess[n_u:, n_u:] += 2.0 * rows.T @ rows / sigma**2
    # The prior's gradient and loss are already in the blocks.
    grad = np.concatenate([blocks.grad_u, blocks.grad_b])
    dense = np.linalg.solve(hess, -grad)
    g_r, h_r = reduce_blocks(blocks)
    du = np.linalg.solve(h_r, -g_r)
    db = back_substitute(blocks, du)
    np.testing.assert_allclose(du, dense[:n_u], rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(db, dense[n_u:], rtol=1e-8, atol=1e-12)
    _, joint = joint_covariance(blocks)
    cov = np.linalg.inv(hess / 2.0)
    np.testing.assert_allclose(joint, cov, rtol=1e-8, atol=1e-10 * np.abs(cov).max())
    full_grad, full_hess = full_system(blocks)
    np.testing.assert_allclose(full_grad, grad, rtol=1e-14)
    np.testing.assert_allclose(full_hess, hess, rtol=1e-12)


def test_mean_prior_adds_its_loss_and_gradient():
    q, g, b = point(2)
    base, with_prior = blocks_at(q, g, b), blocks_at(q, g, b)
    group = np.arange(0, len(b), 2)
    b_priors = Priors([mean_prior("mean", group, len(b), 0.1)], len(b))
    u, free = np.concatenate([q, g]), Priors([], N_Q + N_G)
    apply_prior(with_prior, u, b, free, np.zeros(len(b)), b_priors=b_priors)
    mean = b[group].mean()
    assert with_prior.loss - base.loss == pytest.approx((mean / 0.1) ** 2)
    expected = np.zeros(len(b))
    expected[group] = 2.0 * mean / 0.1**2 / len(group)
    np.testing.assert_allclose(with_prior.grad_b - base.grad_b, expected, atol=1e-12)


def test_quad_prior_matches_finite_difference_and_leaves_zero_sigma_free():
    q, g, b = point(2)
    sigma_q = np.array([0.5, 0.0, 2.0, 0.1, 0.0])
    base = blocks_at(q, g, b)
    with_prior = blocks_at(q, g, b)
    priors = calibration_priors(N_Q, N_G, 0.0, sigma_q)
    apply_prior(with_prior, np.concatenate([q, g]), b, priors, np.zeros(len(b)))
    free = sigma_q == 0
    expected = np.sum((q[~free] / sigma_q[~free]) ** 2)
    assert np.isclose(with_prior.loss - base.loss, expected)
    d_grad = (with_prior.grad_u - base.grad_u)[:N_Q]
    assert np.allclose(d_grad, 2 * np.where(free, 0.0, q / np.where(free, 1.0, sigma_q) ** 2))
    d_hess = (with_prior.hess_uu - base.hess_uu)[:N_Q, :N_Q]
    assert np.allclose(d_hess, np.diag(2 / np.where(free, np.inf, sigma_q) ** 2))


def test_prior_loss_matches_what_apply_prior_adds():
    """A loss-only trial evaluation adds exactly the loss the full evaluation adds."""
    rng = np.random.default_rng(3)
    n_q, n_g, n_b = 5, 3, 8
    u, b = rng.normal(size=n_q + n_g), rng.normal(size=n_b)
    ridge_b = np.full(n_b, 1 / 0.03**2)
    sigma_q = np.array([0.5, 0.0, 1.0, 2.0, 0.1])
    full = CalibrationBlocks(n_q, n_g, n_b)
    full.loss = 12.5
    priors = calibration_priors(n_q, n_g, 0.02, sigma_q, zero_mean=np.array([0, 2]))
    b_priors = Priors([mean_prior("mean", np.arange(0, n_b, 2), n_b, 0.1)], n_b)
    apply_prior(full, u, b, priors, ridge_b, b_priors=b_priors)
    added = prior_loss(u, b, priors, ridge_b, b_priors=b_priors)
    assert 12.5 + added == pytest.approx(full.loss, rel=1e-14)


def test_knob_sigma_array_resolves_names_then_terminal_attributes() -> None:
    from accelmo.fitting.priors import knob_sigma_array

    names = ["BR.QNO10.dk1l", "BR.QNO20.dk1l", "BR.BHZ11.dk0l", "BR.QNO10.dy"]
    sigmas = knob_sigma_array(names, {"dk1l": 0.1, "br.qno20.dk1l": 0.5, "DK0L": 2.0})
    assert np.array_equal(sigmas, [0.1, 0.5, 2.0, 0.0])


@pytest.mark.parametrize(
    ("sigmas", "message"),
    [({"dk1l": 0.0}, "must be > 0"), ({"dk1l": 1.0, "dx": 1.0}, "not optimised: \\['dx'\\]")],
)
def test_knob_sigma_array_rejects_bad_widths_and_unknown_knobs(sigmas, message) -> None:
    from accelmo.fitting.priors import knob_sigma_array

    with pytest.raises(ValueError, match=message):
        knob_sigma_array(["BR.QNO10.dk1l"], sigmas)


def test_zero_mean_roll_group_selects_the_rolls():
    from accelmo.fitting.bpm_readout import zero_mean_roll_group

    names = ["bpmgain.x.A", "bpmgain.y.A", "bpmroll.A", "bpmgain.x.B", "bpmgain.y.B", "bpmroll.B"]
    assert zero_mean_roll_group(names).tolist() == [2, 5]
    with pytest.raises(ValueError, match="no fitted BPM rolls"):
        zero_mean_roll_group(names[:2])
