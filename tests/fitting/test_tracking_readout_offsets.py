"""BPM offsets of the tracking readout: the reading is M m + o."""

import numpy as np

from accelmo.fitting.bpm_readout import ReadoutLayout, bpm_offset_name, readout_sigmas
from accelmo.tracking.readout import TrackingReadout

BPMS = ("BPM.A", "BPM.B")


def test_offsets_are_recovered_from_readings_with_gains_and_rolls():
    rng = np.random.default_rng(1)
    layout = ReadoutLayout(BPMS, rolls=True, offset_planes=("x", "y"))
    truth = {f"bpmgain.x.{BPMS[0]}": 0.03, f"bpmroll.{BPMS[1]}": 4e-3}
    offsets = {bpm_offset_name(p, b): rng.normal(0, 3e-4) for p in "xy" for b in BPMS}
    orbit = {o: rng.normal(0, 1e-3, (50, len(BPMS))) for o in "xy"}

    def read(knobs):
        readout = TrackingReadout(layout, ("x", "y"), np.arange(len(BPMS)))
        readout.update(knobs)
        results = {o: orbit[o].copy() for o in "xy"}
        results |= {f"d{o}_dk": np.zeros((50, 0, len(BPMS))) for o in "xy"}
        return readout.apply(results, columns=True)

    measured = read(truth | offsets)
    model = read(truth)
    for plane in "xy":
        shift = measured[plane] - model[plane]
        expected = [offsets[bpm_offset_name(plane, b)] for b in BPMS]
        np.testing.assert_allclose(shift, np.broadcast_to(expected, shift.shape), atol=1e-15)

    # offsets are linear: one least-squares step from zero with the Jacobian recovers them
    jac = np.concatenate([model["dx_dk"], model["dy_dk"]], axis=2)
    res = np.concatenate([measured[o] - model[o] for o in "xy"], axis=1)
    columns = [layout.names.index(n) for n in offsets]
    a = jac[:, columns].transpose(0, 2, 1).reshape(-1, len(columns))
    solved = np.linalg.lstsq(a, res.reshape(-1), rcond=None)[0]
    np.testing.assert_allclose(solved, list(offsets.values()), atol=1e-12)


def test_offset_widths_are_per_plane():
    layout = ReadoutLayout(BPMS, rolls=True, offset_planes=("x", "y"))
    names = layout.names
    widths = dict(
        zip(names, readout_sigmas(names, 0.05, 5e-3, {"x": 1e-4, "y": 4e-4}), strict=True)
    )
    assert {bpm_offset_name(p, b): widths[bpm_offset_name(p, b)] for p in "xy" for b in BPMS} == {
        bpm_offset_name(p, b): w for p, w in (("x", 1e-4), ("y", 4e-4)) for b in BPMS
    }
    assert widths[f"bpmgain.x.{BPMS[0]}"] == 0.05
    assert widths[f"bpmroll.{BPMS[0]}"] == 5e-3
