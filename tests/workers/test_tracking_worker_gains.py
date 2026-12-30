"""BPM gains and rolls in the tracking worker: readings, loss gradient, Jacobian and readout step."""

from __future__ import annotations

import multiprocessing as mp

import numpy as np

from accelmo.backend.protocol import TrackGeometry
from accelmo.config import TrackingDataConfig, TrackingParameters, WorkerRuntime
from accelmo.fitting.bpm_readout import ReadoutLayout
from accelmo.machine.accelerators import PSB
from accelmo.tracking.dispatch.setup import TrackingWorkerConfig
from accelmo.tracking.worker import PrecomputedTrackingWeights, TrackingData, TrackingWorker

BPMS = ("B1", "B2", "B3")
# Two turns of B1, B2 and a marker; B3 has a gain but is not observed here.
POINTS = ["B1", "B2", "MARKER"] * 2
N_PARTICLES, N_KNOBS = 4, 3


def _worker(
    tmp_path, optimise_momenta: bool, rolls: bool = False, kick_plane: str = "xy"
) -> TrackingWorker:
    seq_file = tmp_path / "psb.seq"
    seq_file.write_text("! placeholder sequence\n")
    rng = np.random.default_rng(0)
    shape = (N_PARTICLES, len(POINTS))
    data = TrackingData(
        position_comparisons=rng.normal(size=(*shape, 2)),
        momentum_comparisons=rng.normal(size=(*shape, 2)),
        position_variances=np.ones((*shape, 2)),
        momentum_variances=np.ones((*shape, 2)),
        init_coords=np.ones((N_PARTICLES, 6)),
        init_pts=np.zeros(N_PARTICLES),
        reading_ids=np.zeros(shape, dtype=np.int64),
        init_reading_ids=np.zeros(N_PARTICLES, dtype=np.int64),
        init_variances=np.ones((N_PARTICLES, 4)),
        start_turn_offsets=np.zeros(N_PARTICLES, dtype=np.int64),
        precomputed_weights=PrecomputedTrackingWeights(
            **{o: rng.uniform(0.5, 2.0, shape) for o in ("x", "y", "px", "py")}
        ),
        readout=ReadoutLayout(BPMS, rolls=rolls),
        point_readout_index=ReadoutLayout(BPMS).point_index(POINTS),
    )
    config = TrackingWorkerConfig(
        accelerator=PSB(ring=3, sequence_file=seq_file),
        magnet_range="$start/$end",
        geometry=TrackGeometry(start_bpm="BR3.BPM1L3", end_bpm="BR3.BPM3L3"),
        file_idx=0,
        bpm_names=["BR3.BPM1L3", "BR3.BPM2L3", "BR3.BPM3L3"],
        kick_plane=kick_plane,
    )
    tracking_data = TrackingDataConfig(num_batches=1, optimise_momenta=optimise_momenta)
    return TrackingWorker(
        mp.Pipe()[1], 0, data, config, WorkerRuntime(1), tracking_data, TrackingParameters()
    )


class _LinearModel:
    """A stand-in for MAD: every tracked observable is ``m = A k + c``, exactly linear in the knobs."""

    def __init__(self, observables):
        rng = np.random.default_rng(1)
        self.a = {o: rng.normal(size=(N_PARTICLES, N_KNOBS, len(POINTS))) for o in observables}
        self.c = {o: rng.normal(size=(N_PARTICLES, len(POINTS))) for o in observables}
        self.s = {o: rng.normal(size=(N_PARTICLES, 4, len(POINTS))) for o in observables}

    def results(self, knobs: np.ndarray) -> dict[str, np.ndarray]:
        out = {}
        for o in self.a:
            out[o] = np.einsum("pkn,k->pn", self.a[o], knobs) + self.c[o]
            out[f"d{o}_dk"] = self.a[o].copy()
            out[f"d{o}_dc0"] = self.s[o].copy()
        return out


def _readout_knobs(worker, values) -> dict[str, float]:
    return dict(zip(worker.readout.names, values, strict=True))


def _loss_and_grad(worker, model, params, *, readout_columns=True):
    knobs, readout = params[:N_KNOBS], params[N_KNOBS:]
    worker.readout.update(_readout_knobs(worker, readout))
    results = worker.readout.apply(model.results(knobs), columns=readout_columns)
    grad, loss = worker._compute_loss_and_gradients(results, 0)
    return loss, grad, results


def _loss(worker, model, params) -> float:
    return _loss_and_grad(worker, model, params)[0]


def _finite_differences(worker, model, params, step=1e-6):
    fd = np.empty(params.size)
    for i in range(params.size):
        up, down = params.copy(), params.copy()
        up[i] += step
        down[i] -= step
        fd[i] = (_loss(worker, model, up) - _loss(worker, model, down)) / (2 * step)
    return fd


def _params(worker, rng) -> np.ndarray:
    readout = rng.normal(0, 0.05, worker.readout.size)
    return np.concatenate([rng.normal(size=N_KNOBS), readout])


CASES = [
    {"optimise_momenta": False},
    {"optimise_momenta": True},
    {"optimise_momenta": False, "rolls": True},
    {"optimise_momenta": True, "rolls": True},
    # A horizontal-only worker: y is tracked for the roll and its reading discarded.
    {"optimise_momenta": False, "rolls": True, "kick_plane": "x"},
]


def test_readout_derivatives_match_finite_differences(tmp_path) -> None:
    for case in CASES:
        worker = _worker(tmp_path, **case)
        model = _LinearModel(worker.readout.tracked)
        params = _params(worker, np.random.default_rng(2))
        fd = _finite_differences(worker, model, params)

        # The uncertainty Jacobian carries the readout columns after the knobs.
        _, full, _ = _loss_and_grad(worker, model, params)
        np.testing.assert_allclose(full, fd, rtol=1e-6, atol=1e-8)

        # The optimiser's reply: the knob gradient alone, and the readout sums (Jᵀ W r).
        _, knob_grad, results = _loss_and_grad(worker, model, params, readout_columns=False)
        np.testing.assert_allclose(knob_grad, fd[:N_KNOBS], rtol=1e-6, atol=1e-8)
        sums = worker.readout.sums(results, *worker.read_residuals(results, 0))
        np.testing.assert_allclose(2 * sums[..., 0].ravel(), fd[N_KNOBS:], rtol=1e-6, atol=1e-8)
        # B3 is never observed: its sums are zero.
        assert not sums[2].any()


def _optimisation_loop(worker):
    from accelmo.tracking.optimisation.loop import OptimisationLoop

    loop = OptimisationLoop.__new__(OptimisationLoop)
    loop.gain_names = worker.readout.names
    return loop


def _readout_steps(worker, model, params, steps) -> np.ndarray:
    loop = _optimisation_loop(worker)
    for _ in range(steps):
        _, _, results = _loss_and_grad(worker, model, params, readout_columns=False)
        knobs = _readout_knobs(worker, params[N_KNOBS:])
        sums = worker.readout.sums(results, *worker.read_residuals(results, 0))
        stepped = loop._readout_step(knobs, sums)
        params[N_KNOBS:] = [stepped[name] for name in worker.readout.names]
    return params


def test_readout_step_gives_the_least_squares_gains(tmp_path) -> None:
    """The gains enter linearly: one step from zero lands on the least-squares gains."""
    worker = _worker(tmp_path, optimise_momenta=False)
    model = _LinearModel(worker.readout.tracked)
    params = _readout_steps(worker, model, np.zeros(N_KNOBS + worker.readout.size), 1)
    np.testing.assert_allclose(_finite_differences(worker, model, params)[N_KNOBS:], 0.0, atol=1e-8)


def test_readout_steps_recover_rolls_and_gains(tmp_path) -> None:
    """Noise-free readings through known gains and rolls: the steps recover them exactly.

    The horizontal-only worker sees each roll through ``sin θ y`` in its x reading alone.
    """
    true = {"B1": (0.02, -0.03, 0.05), "B2": (-0.01, 0.04, -0.08)}
    for kick_plane in ("xy", "x"):
        worker = _worker(tmp_path, optimise_momenta=False, rolls=True, kick_plane=kick_plane)
        model = _LinearModel(worker.readout.tracked)
        knobs = np.random.default_rng(4).normal(size=N_KNOBS)
        truth = np.zeros(worker.readout.size)
        for i, bpm in enumerate(BPMS[:2]):
            truth[3 * i : 3 * i + 3] = true[bpm]
        worker.readout.update(_readout_knobs(worker, truth))
        readings = worker.readout.apply(model.results(knobs))
        for o in worker.observables:
            worker.comparisons[o][0] = readings[o]
        params = _readout_steps(worker, model, np.concatenate([knobs, np.zeros(truth.size)]), 6)
        # B3 is unobserved and keeps its zeros; an x-only worker cannot see the y gains.
        if kick_plane == "x":
            truth[1::3] = 0.0
        np.testing.assert_allclose(params[N_KNOBS:], truth, rtol=0, atol=1e-12)


def test_readout_second_order_blocks_match_finite_differences(tmp_path) -> None:
    """``JᵀWJ`` plus the readout residual blocks is half the loss Hessian (the model is linear)."""
    from accelmo.backend.protocol import SecondOrderBlocks

    for case in CASES[2:]:
        worker = _worker(tmp_path, **case)
        worker.n_reply_knobs = N_KNOBS
        model = _LinearModel(worker.readout.tracked)
        params = _params(worker, np.random.default_rng(3))
        n = params.size
        step = 1e-5
        hessian = np.empty((n, n))
        for i in range(n):
            up, down = params.copy(), params.copy()
            up[i] += step
            down[i] -= step
            hessian[i] = (
                _loss_and_grad(worker, model, up)[1] - _loss_and_grad(worker, model, down)[1]
            ) / (2 * step)
        _, _, results = _loss_and_grad(worker, model, params)
        blocks = SecondOrderBlocks(
            np.zeros((N_KNOBS, N_KNOBS)),
            np.zeros((N_PARTICLES, N_KNOBS, 4)),
            np.zeros((N_PARTICLES, 4, 4)),
        )
        kk, _, _ = worker.readout.residual_blocks(
            blocks, results, worker.batch_weights(0), worker.residuals(results, 0), N_KNOBS, n
        )
        np.testing.assert_allclose(worker._gauss_newton(results, 0) + kk, hessian / 2, atol=1e-6)


def test_gains_scale_positions_only(tmp_path) -> None:
    worker = _worker(tmp_path, optimise_momenta=True)
    model = _LinearModel(worker.readout.tracked)
    knobs = np.ones(N_KNOBS)
    plain = model.results(knobs)
    worker.readout.update({"bpmgain.x.B2": 0.1, "bpmgain.y.B1": -0.2})
    gained = worker.readout.apply(model.results(knobs))
    np.testing.assert_allclose(gained["x"][:, [1, 4]], 1.1 * plain["x"][:, [1, 4]])
    np.testing.assert_allclose(gained["x"][:, [0, 2, 3, 5]], plain["x"][:, [0, 2, 3, 5]])
    np.testing.assert_allclose(gained["y"][:, [0, 3]], 0.8 * plain["y"][:, [0, 3]])
    np.testing.assert_allclose(gained["px"], plain["px"])


def test_rolled_bpm_reads_the_rotated_position(tmp_path) -> None:
    """MAD tilt convention: x_read = (1 + gx)(cos θ x + sin θ y), y_read = (1 + gy)(cos θ y − sin θ x)."""
    worker = _worker(tmp_path, optimise_momenta=False, rolls=True)
    model = _LinearModel(worker.readout.tracked)
    plain = model.results(np.ones(N_KNOBS))
    theta, gx, gy = 0.3, 0.1, -0.05
    worker.readout.update({"bpmroll.B2": theta, "bpmgain.x.B2": gx, "bpmgain.y.B2": gy})
    read = worker.readout.apply(model.results(np.ones(N_KNOBS)))
    x, y = plain["x"][:, [1, 4]], plain["y"][:, [1, 4]]
    c, s = np.cos(theta), np.sin(theta)
    np.testing.assert_allclose(read["x"][:, [1, 4]], (1 + gx) * (c * x + s * y), rtol=1e-14)
    np.testing.assert_allclose(read["y"][:, [1, 4]], (1 + gy) * (c * y - s * x), rtol=1e-14)
    np.testing.assert_allclose(read["x"][:, [0, 2, 3, 5]], plain["x"][:, [0, 2, 3, 5]])
