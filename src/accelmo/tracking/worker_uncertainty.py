"""A training tracking worker's part of the propagated uncertainty, computed when it stops.

The parts are combined in :mod:`accelmo.tracking.uncertainty`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from accelmo.fitting.protocol import UncertaintyProgress
from accelmo.tracking.uncertainty import BatchReading, UncertaintyBuilder

if TYPE_CHECKING:
    from accelmo.backend.protocol import SecondOrderBlocks
    from accelmo.tracking.uncertainty import UncertaintyPart
    from accelmo.tracking.worker import TrackingData, TrackingWorker

#: Last digit of a reading id: which number in a (file, turn, marker) grid cell was
#: read. The start coordinates x0, px0, y0, py0 are the readings of their cell.
READING_CODES: dict[str, int] = {"x": 0, "y": 1, "px": 2, "py": 3}
#: Reading codes in the order of the start coordinates, the rows of ``d{o}_dc0``.
START_CODES = np.array([READING_CODES[name] for name in ("x", "px", "y", "py")])


class WorkerUncertainty:
    """The reading identities and variances of one worker's batches, and its parts from them."""

    def __init__(self, worker: TrackingWorker, data: TrackingData) -> None:
        self.worker = worker
        n_init, num_batches = len(data.init_coords), worker.num_batches

        def split(values: np.ndarray) -> list[np.ndarray]:
            return np.array_split(values[:n_init], num_batches)

        by_observable = {
            "x": (data.position_variances, 0),
            "y": (data.position_variances, 1),
            "px": (data.momentum_variances, 0),
            "py": (data.momentum_variances, 1),
        }
        self.variances = {
            o: split(by_observable[o][0][:, :, by_observable[o][1]]) for o in worker.observables
        }
        self.reading_ids = split(data.reading_ids)
        self.init_reading_ids = split(data.init_reading_ids)
        self.init_variances = split(data.init_variances)

    def parts(self, hessians: tuple[str, ...]) -> dict[str, UncertaintyPart]:
        """The part for each of ``hessians``; one second-order pass serves all."""
        # Gauss-Newton first: the second-order pass switches the engine to order-2 maps for good.
        parts = {}
        if "gauss_newton" in hessians:
            parts["gauss_newton"] = self._part(None)
        if "true" in hessians:
            parts["true"] = self._part(self._second_order_blocks())
        return {hessian: parts[hessian] for hessian in hessians}

    def _second_order_blocks(self) -> list[SecondOrderBlocks]:
        """Per batch ``Σ w r ∂²m`` at the loaded knobs, from MAD-NG's second-order TPSA.

        ``r`` comes from a first-order track; the engine then switches to second order for good,
        and its ``track`` keeps returning the first derivatives. A reading is ``M m``, so the
        engine gets ``Mᵀ (w r)`` for every tracked plane.
        """
        worker = self.worker
        weighted = []
        for batch in range(worker.num_batches):
            results = worker.track_batch(batch, start_derivatives=False)
            weights, residuals = worker.batch_weights(batch), worker.residuals(results, batch)
            terms = {o: weights[o] * residuals[o] for o in worker.observables}
            terms.update(
                {o: np.zeros_like(results[o]) for o in worker.readout.tracked if o not in terms}
            )
            if worker.readout.fitted:
                worker.readout.back_project(terms, *worker.read_residuals(results, batch))
            weighted.append(terms)
        worker.engine.begin_second_order()
        blocks = []
        for batch in range(worker.num_batches):
            blocks.append(worker.second_order(batch, weighted[batch]))
            worker.send_reply(UncertaintyProgress(worker.worker_id))
        return blocks

    def _part(self, second_order: list[SecondOrderBlocks] | None) -> UncertaintyPart:
        """Track every batch at the loaded knobs and build this worker's part.

        ``second_order`` (the true Hessian's residual term) is ``None`` for Gauss-Newton.
        The propagation is :class:`~accelmo.tracking.uncertainty.UncertaintyBuilder`'s.
        """
        worker = self.worker
        builder = UncertaintyBuilder(
            worker.n_uncertainty_params, fit_starts=worker.parameters.fit_start_coords
        )
        for batch in range(worker.num_batches):
            results = worker.track_batch(batch, start_derivatives=True, readout_columns=True)
            weights = worker.batch_weights(batch)
            readings = [
                BatchReading(
                    jacobian=results[f"d{o}_dk"],
                    start_jacobian=results[f"d{o}_dc0"],
                    weight=weights[o],
                    reading_ids=self.reading_ids[batch] * 4 + READING_CODES[o],
                    variances=self.variances[o][batch],
                )
                for o in worker.observables
            ]
            residual_blocks = None
            if second_order is not None:
                residual_blocks = worker.readout.residual_blocks(
                    second_order[batch],
                    results,
                    weights,
                    worker.residuals(results, batch),
                    worker.n_reply_knobs,
                    worker.n_uncertainty_params,
                )
            builder.add_batch(
                readings,
                len(self.init_reading_ids[batch]),
                self.init_reading_ids[batch][:, None] * 4 + START_CODES,
                self.init_variances[batch],
                residual_blocks,
            )
        return builder.part()
