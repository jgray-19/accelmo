"""Helpers for loading or generating MAD-NG tracking scripts."""

from __future__ import annotations

import logging
from pathlib import Path

mad_dir = Path(__file__).absolute().parent
MAD_SCRIPTS_DIR = mad_dir / "mad_scripts"

CLOSED_TWISS_INIT = MAD_SCRIPTS_DIR / "run_closed_twiss_init.mad"
PARTICLE_MAPS = MAD_SCRIPTS_DIR / "particle_maps.mad"
SECOND_ORDER_REBUILD = MAD_SCRIPTS_DIR / "second_order_rebuild.mad"
SECOND_ORDER = MAD_SCRIPTS_DIR / "second_order.mad"
TRACK_BATCH = MAD_SCRIPTS_DIR / "track_batch.mad"
SCALE_GLOBALS = MAD_SCRIPTS_DIR / "scale_globals.mad"

#: MAD-NG track ``method`` of the loss and the first derivatives.
FIT_TRACK_METHOD = 6
#: MAD-NG track ``method`` of the second derivatives (uncertainty Hessian).
HESSIAN_TRACK_METHOD = 4

#: Set knobs from ``set_names`` and one received vector; ``plain`` assigns numbers, not TPSA constants.
SET_KNOBS_PLAIN = (
    "local v = python:recv()\nfor i, name in ipairs(set_names) do loaded_sequence[name] = v[i] end"
)
SET_KNOBS_TPSA = (
    "local v = python:recv()\n"
    "for i, name in ipairs(set_names) do loaded_sequence[name]:set0(v[i]) end"
)

#: Knobs as plain numbers (the TPSA constant part), and back to TPSA parameters.
KNOBS_TO_PLAIN = (
    "for _, name in ipairs(knob_names) do loaded_sequence[name] = loaded_sequence[name]:get0() end"
)
KNOBS_TO_TPSA = (
    "for _, name in ipairs(knob_names) do "
    "loaded_sequence[name] = loaded_sequence[name] + da_x0_base[name] end"
)
#: A map without knob parameters: what validation and loss-only tracking propagate.
PLAIN_DAMAP = "damap{nv=6, np=0, mo=1, po=1}"
#: Parameter-free maps of batch ``batch`` at the current starts of its TPSA maps.
PLAIN_PARTICLES = """
da_plain_c = table.new(batch_size, 0)
for i=1,batch_size do
    local m = da_x0_c[batch][i]
    da_plain_c[i] = da_plain_base:copy()
    da_plain_c[i]:set0({m.x:get0(), m.px:get0(), m.y:get0(), m.py:get0(), m.t:get0(), m.pt:get0()})
end
"""

TRACKING_OBSERVABLES = ("x", "y", "px", "py")
LOGGER = logging.getLogger(__name__)
TAB = "\t"
PYTHON_IN_MAD = "python"
#: Send ``{n_lost, n_total}`` of the flow ``mflw`` just tracked.
_LOST_COUNT = f"""local n_lost = 0
for i=1,batch_size do
    if mflw[i] and mflw[i].status == 'lost' then n_lost = n_lost + 1 end
end
{PYTHON_IN_MAD}:send({{n_lost=n_lost, n_total=batch_size}}, true)"""


def dump_debug_script(
    script_name: str,
    text: str,
    *,
    debug: bool,
    mad_logfile: Path | None = None,
    worker_id: int | None = None,
) -> Path | None:
    """Write a generated MAD script to disk when debug mode is enabled."""
    if not debug:
        return None

    base_dir = (
        mad_logfile.parent / "generated_mad_scripts"
        if mad_logfile is not None
        else Path.cwd() / "generated_mad_scripts"
    )
    base_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_worker_{worker_id}" if worker_id is not None else ""
    output_path = base_dir / f"{script_name}{suffix}.mad"
    output_path.write_text(text)
    LOGGER.debug("Wrote generated MAD script to %s", output_path)
    return output_path


def _validate_observables(observables: tuple[str, ...]) -> tuple[str, ...]:
    invalid = set(observables) - set(TRACKING_OBSERVABLES)
    if invalid:
        raise ValueError(f"Unsupported tracking observables: {sorted(invalid)}")
    if not observables:
        raise ValueError("At least one observable is required")
    return observables


def _join_lines(lines: list[str]) -> str:
    """Join script lines while keeping the assembly logic easy to read."""
    return "\n".join(lines)


def _indent(level: int, text: str) -> str:
    """Indent one generated Lua line with tabs."""
    return f"{TAB * level}{text}"


def _per_observable(observables: tuple[str, ...], template: str, *, level: int = 0) -> list[str]:
    """Render ``template`` once per observable as indented Lua lines.

    ``template`` is a normal ``str.format`` template using ``{o}`` for the
    observable name, e.g. ``"{o}[i]:zeros()"``.
    """
    return [_indent(level, template.format(o=observable)) for observable in observables]


def _table_definitions(observables: tuple[str, ...], *, include_derivatives: bool = True) -> str:
    lines = _per_observable(observables, "{o} = table.new(batch_size, 0)")
    if include_derivatives:
        lines += _per_observable(observables, "d{o}_dk = table.new(batch_size, 0)")
        lines += _per_observable(observables, "d{o}_dc0 = table.new(batch_size, 0)")
    return _join_lines(lines)


def _allocation_block(observables: tuple[str, ...], *, include_derivatives: bool = True) -> str:
    lines = _per_observable(observables, "{o}[i] = vector(nbpms * n_run_turns)", level=1)
    if include_derivatives:
        lines += _per_observable(
            observables, "d{o}_dk[i] = matrix(nbpms * n_run_turns, matrix_size)", level=1
        )
        lines += _per_observable(
            observables, "d{o}_dc0[i] = matrix(4, nbpms * n_run_turns)", level=1
        )
    return _join_lines(lines)


def _save_scalar_block(observables: tuple[str, ...]) -> str:
    return _join_lines(
        _per_observable(observables, "{o}[i]:seti(observe_count, mflw[i].{o}:get0())", level=3)
    )


def _save_knob_derivative_block(observables: tuple[str, ...]) -> str:
    return _join_lines(
        _per_observable(
            observables,
            "_C.mad_tpsa_getv(mflw[i].{o}, 7, num_knobs, d{o}_dk[i]._dat + row)",
            level=4,
        )
    )


def _save_energy_derivative_block(observables: tuple[str, ...]) -> str:
    return _join_lines(
        _per_observable(
            observables,
            "d{o}_dk[i]._dat[row + num_knobs] = mflw[i].{o}:get(7)",
            level=4,
        )
    )


def _save_start_derivative_block(observables: tuple[str, ...]) -> str:
    """Store d(observable)/d(x0, px0, y0, py0), TPSA monomials 2 to 5."""
    lines = []
    for row in range(1, 5):
        lines += _per_observable(
            observables,
            f"d{{o}}_dc0[i]:set({row}, observe_count, mflw[i].{{o}}:get({row + 1}))",
            level=4,
        )
    return _join_lines(lines)


def _reset_block(observables: tuple[str, ...]) -> str:
    # derivative matrices are fully overwritten each track (preflight checks the count)
    return _join_lines(_per_observable(observables, "{o}[i]:zeros()", level=2))


def _send_block(
    observables: tuple[str, ...],
    *,
    include_derivatives: bool = True,
    include_start_derivatives: bool = False,
) -> str:
    lines = _per_observable(observables, f"{PYTHON_IN_MAD}:send({{o}}, true)")
    if include_derivatives:
        lines += _per_observable(observables, f"{PYTHON_IN_MAD}:send(d{{o}}_dk, true)")
    if include_start_derivatives:
        lines += _per_observable(observables, f"{PYTHON_IN_MAD}:send(d{{o}}_dc0, true)")
    return _join_lines(lines)


#: Copy every particle's map at the first pass of ``closure_marker`` (falsy: never).
_CLOSURE_CAPTURE = """
        if closure_marker and slc == -4 and not closure_early and elm.name == closure_marker then
            closure_early = table.new(batch_size, 0)
            for i=1,batch_size do closure_early[i] = mflw[i]:copy() end
        end"""

#: ``send_closure(mflw, derivatives)``: x, px, y, py at the captured pass and at the end of the
#: track, ``(particles, 8)``; with ``derivatives`` also their knob (and pt) and start derivatives,
#: ``(8 particles, knobs)`` and ``(8 particles, 4)``.
CLOSURE_SEND = f"""
local _C in MAD
function send_closure(mflw, derivatives)
    local width = num_knobs + (optimise_energy and 1 or 0)
    local vals = matrix(batch_size, 8)
    local dk = derivatives and matrix(8 * batch_size, width) or nil
    local dc0 = derivatives and matrix(8 * batch_size, 4) or nil
    for i=1,batch_size do
        for s, m in ipairs {{closure_early[i], mflw[i]}} do
            for c, o in ipairs {{'x', 'px', 'y', 'py'}} do
                local col = 4 * (s - 1) + c
                vals:set(i, col, m[o]:get0())
                if derivatives then
                    local row = 8 * (i - 1) + col
                    if num_knobs > 0 then
                        _C.mad_tpsa_getv(m[o], 7, num_knobs, dk._dat + (row - 1) * width)
                    end
                    if optimise_energy then dk._dat[(row - 1) * width + num_knobs] = m[o]:get(7) end
                    for d=1,4 do dc0:set(row, d, m[o]:get(d + 1)) end
                end
            end
        end
    end
    closure_early = nil
    {PYTHON_IN_MAD}:send(vals, true)
    if derivatives then
        {PYTHON_IN_MAD}:send(dk, true)
        {PYTHON_IN_MAD}:send(dc0, true)
    end
end
"""


def _observation_gate_definition() -> str:
    """Return the MAD predicate shared by every observation callback.

    An element is an observation point on its exit slice (``slc == -4``) when it is
    flagged observed. Defining it once keeps ``save_data``, the validation saver and
    the preflight counter on exactly the same gate, so the preflight count can never
    drift from what the real tracking callbacks store.
    """
    return "function is_observation_point(elm, slc)\nreturn slc == -4 and elm:is_observed()\nend"


def build_zero_field_removal_script() -> str:
    """Lua that removes thick zero-field magnets; the gaps are tracked as implicit drifts.

    Run after machine state and TPSA knobs are installed. An element carrying a knob is never
    removed (its strength is TPSA), nor is one whose strength is a deferred expression, which a
    machine-state variable can still change.
    """
    return """local KINDS = {quadrupole=true, sextupole=true, octupole=true, decapole=true, dodecapole=true}
local ATTR = {"k0", "k0s", "k1", "k1s", "k2", "k2s", "k3", "k3s", "k4", "k4s", "k5", "k5s",
              "kick", "hkick", "vkick", "ks", "ksi", "volt", "angle", "knl", "ksl", "dknl", "dksl",
              "dx", "dy", "dz", "dtheta", "dphi", "dpsi", "tilt"}
local function zero(v)
    local t = type(v)
    if t == "nil" or t == "boolean" then return not v end
    if t == "number" then return v == 0 end
    if t == "table" then
        for i = 1, #v do if not zero(v[i]) then return false end end
        return true
    end
    return false
end
local function is_off(e, i)
    if not (KINDS[e.kind] and e.is_thick and e.l > 0) or e.misalign or loaded_sequence:align(i) then
        return false
    end
    for _, a in ipairs(ATTR) do
        if type(rawget(e, a)) == "function" or not zero(e[a]) then return false end
    end
    return true
end
-- remove needs increasing indexes: drop the (by-name) cycle around it
local cycle_ref = loaded_sequence.__cycle
loaded_sequence:cycle(nil)
loaded_sequence:remove {select=is_off}
loaded_sequence:cycle(cycle_ref)
"""


def build_track_speedup_script(track_methods: dict[str, int]) -> str:
    """Remove zero-field magnets and set per-kind track methods."""
    methods = ", ".join(f"{kind}={method}" for kind, method in track_methods.items())
    return f"""-- Generated track speed-up script
{build_zero_field_removal_script()}local methods = {{{methods}}}
loaded_sequence:foreach(\\e -> do e.method = methods[e.kind] end, {{select=\\e -> methods[e.kind] ~= nil}})
"""


def build_tracking_init_script(
    observables: tuple[str, ...], *, start_on_first_turn: bool = False
) -> str:
    """Build the tracking initialisation script for the requested observables."""
    observables = _validate_observables(observables)
    initial_observe_count = "1" if start_on_first_turn else "nbpms + 1"

    return f"""-- Generated tracking init script
num_knobs = #knob_names
local matrix_size = optimise_energy and (num_knobs + 1) or num_knobs
local _C in MAD

{_table_definitions(observables)}

for i=1,batch_size do
{_allocation_block(observables)}
end

{_observation_gate_definition()}

observe_count = {initial_observe_count}
-- Only the uncertainty propagation needs the start-coordinate derivatives.
save_start_derivatives = false
function save_data(elm, mflw, _, slc){_CLOSURE_CAPTURE}
    if is_observation_point(elm, slc) then
        local row = (observe_count - 1) * matrix_size
        for i=1,batch_size do
{_save_scalar_block(observables)}

            if num_knobs > 0 then
{_save_knob_derivative_block(observables)}
            end

            if optimise_energy then
{_save_energy_derivative_block(observables)}
            end

            if save_start_derivatives then
{_save_start_derivative_block(observables)}
            end
        end
        observe_count = observe_count + 1
    end
end

function reset_before_tracking()
    observe_count = 1
    closure_early = nil
    for i=1,batch_size do
{_reset_block(observables)}
    end
end
"""


def build_tracking_script(
    observables: tuple[str, ...], *, include_start_derivatives: bool = False
) -> str:
    """Build the tracking script for the requested observables.

    ``include_start_derivatives`` also sends ``d{o}_dc0``; the caller must set
    ``save_start_derivatives = true`` in MAD first.
    """
    observables = _validate_observables(observables)
    return f"""-- Generated tracking script
reset_before_tracking()
local mflw = track_batch(save_data, da_x0_c[batch], {FIT_TRACK_METHOD})

{_LOST_COUNT}
{_send_block(observables, include_start_derivatives=include_start_derivatives)}
if closure_marker then send_closure(mflw, true) end
"""


def build_tracking_preflight_script() -> str:
    """Build the single-particle preflight script.

    Tracks one particle through the configured range/turns with a counting
    ``atexit`` and reports how many BPM points were observed. The worker compares
    this against the allocated result-vector size (``nbpms * n_run_turns``) once,
    before the optimisation loop, so an observe/range misconfiguration fails with a
    clear message here instead of as an opaque ``seti`` index-out-of-bounds deep in
    a tracking run. Observable-independent: only the observation geometry matters.
    """
    return f"""-- Generated tracking preflight script
local observed = 0
local function preflight_counter(elm, mflw, _, slc)
    if is_observation_point(elm, slc) then observed = observed + 1 end
end
local mflw = track_batch(preflight_counter, da_x0_c[1][1], {FIT_TRACK_METHOD})
{PYTHON_IN_MAD}:send({{
    observed=observed,
    expected=nbpms * n_run_turns,
    lost=(mflw[1] and mflw[1].status == 'lost') or false,
}}, true)
"""


def build_validation_init_script(observables: tuple[str, ...]) -> str:
    """Build the validation initialisation script without derivative storage."""
    observables = _validate_observables(observables)

    return f"""-- Generated validation init script
{_table_definitions(observables, include_derivatives=False)}

for i=1,batch_size do
{_allocation_block(observables, include_derivatives=False)}
end

{_observation_gate_definition()}

observe_count = nbpms + 1
function save_val_data(elm, mflw, _, slc){_CLOSURE_CAPTURE}
    if is_observation_point(elm, slc) then
        for i=1,batch_size do
{_save_scalar_block(observables)}
        end
        observe_count = observe_count + 1
    end
end

function reset_before_validation()
    observe_count = 1
    closure_early = nil
    for i=1,batch_size do
{_reset_block(observables)}
    end
end
"""


def build_plain_init_script(observables: tuple[str, ...]) -> str:
    """Build the loss-only initialisation: the validation tables and the parameter-free base map."""
    return f"{build_validation_init_script(observables)}\nda_plain_base = {PLAIN_DAMAP}\n"


def build_plain_track_script(observables: tuple[str, ...]) -> str:
    """Build the loss-only tracking script: plain maps (``PLAIN_PARTICLES``), the lost count, no derivatives."""
    observables = _validate_observables(observables)
    return f"""-- Generated plain tracking script
{PLAIN_PARTICLES}
reset_before_validation()
local mflw = track_batch(save_val_data, da_plain_c, {FIT_TRACK_METHOD})

{_LOST_COUNT}
{_send_block(observables, include_derivatives=False)}
if closure_marker then send_closure(mflw, false) end
"""


def build_validation_script(observables: tuple[str, ...]) -> str:
    """Build the validation tracking script without derivative returns."""
    observables = _validate_observables(observables)
    return f"""-- Generated validation script
reset_before_validation()
track_batch(save_val_data, da_x0_c[batch], {FIT_TRACK_METHOD})

{_send_block(observables, include_derivatives=False)}
"""
