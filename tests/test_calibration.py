import numpy as np
import pytest

from accelmo.fitting.bpm_readout import readout_matrices
from accelmo.poco import calibration
from accelmo.poco.calibration import add_calibrated, mirror_upper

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


def system_at(q, g, b):
    """``(chi², gradient, JᵀWJ)`` over ``(q, g, b)`` of every series."""
    k = len(b) // N_BPM
    params = b.reshape(N_BPM, k)
    m, dm, _ = readout_matrices(params[:, : n_matrix(k)])
    offset = np.zeros((N_BPM, 2))
    for i, plane in enumerate(OFFSET_PLANES[k]):
        offset[:, plane] = params[:, 3 + i]
    n = N_Q + N_G + len(b)
    loss, grad, normal = 0.0, np.zeros(n), np.zeros((n, n))
    for s in SERIES:
        orb, jac, d_gain = orbit(s, q, g)
        loss += add_calibrated(
            normal,
            grad,
            orb,
            jac,
            d_gain[..., None],
            s["targets"],
            s["weights"],
            [0, 1],
            (m, dm, offset, list(OFFSET_PLANES[k])),
            np.arange(N_BPM),
            [s["corr"]],
            N_G,
        )
    mirror_upper(normal)
    return loss, grad, normal


def point(per_bpm):
    return (
        rng.normal(size=N_Q) * 0.1,
        rng.normal(size=N_G) * 0.1,
        rng.normal(size=per_bpm * N_BPM) * 0.1,
    )


@pytest.mark.parametrize("per_bpm", [2, 3, 4, 5])
def test_gradient_matches_finite_difference(per_bpm):
    q, g, b = point(per_bpm)
    loss0, grad, _ = system_at(q, g, b)
    p0 = np.concatenate([q, g, b])

    def loss(p):
        r = residual_vector(p[:N_Q], p[N_Q : N_Q + N_G], p[N_Q + N_G :])
        return float(r @ r)

    assert np.isclose(loss0, loss(p0))
    fd = np.array([(loss(p0 + e) - loss(p0 - e)) / 2e-6 for e in np.eye(len(p0)) * 1e-6])
    assert np.allclose(grad, fd, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("mirror_rows", [3, 512])
@pytest.mark.parametrize("per_bpm", [2, 3, 4, 5])
def test_gauss_newton_matrix_matches_jacobian(per_bpm, mirror_rows, monkeypatch):
    """Every block of the dense matrix, mirrored in chunks of fewer rows than it has too."""
    monkeypatch.setattr(calibration, "MIRROR_ROWS", mirror_rows)
    q, g, b = point(per_bpm)
    _, _, normal = system_at(q, g, b)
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
    np.testing.assert_array_equal(normal, normal.T)
    assert np.allclose(normal, jac.T @ jac, rtol=1e-5, atol=1e-7)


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
