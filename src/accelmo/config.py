"""Settings of the gradient-descent optimiser, the worker processes and the tracking fit."""

from __future__ import annotations

import logging
import os
import resource
from dataclasses import dataclass, field

from accelmo.fitting.priors import ZERO_MEAN_SIGMA

#: Optimisers :class:`OptimiserConfig` can name.
OPTIMISER_TYPES = ("adam", "lbfgs")

#: Hessians :class:`TrackingParameters` can use for the uncertainty.
UNCERTAINTY_HESSIANS = ("true", "gauss_newton")

LOGGER = logging.getLogger(__name__)

#: pymadng waits on each MAD process with ``select()``, which rejects fd numbers >= 1024.
FD_SETSIZE = 1024
#: Descriptors a forked worker leaves open in every later worker (pipe pair, both ends).
FDS_PER_WORKER = 4
#: Descriptors the main process and each MAD-NG process need before any worker exists.
FD_RESERVE = 64


def open_file_worker_limit() -> int:
    """Most worker processes that can be alive at once before MAD-NG pipes pass ``FD_SETSIZE``."""
    soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    fd_room = min(FD_SETSIZE, soft if soft != resource.RLIM_INFINITY else FD_SETSIZE)
    return max(1, (fd_room - FD_RESERVE) // FDS_PER_WORKER)


def machine_worker_limit() -> tuple[int, str]:
    """Most MAD-NG workers this machine can run at once, and what limits it.

    CPU count is the working limit; the open-file bound only matters on a host with
    more cores than ``FD_SETSIZE`` allows workers.
    """
    cpus = len(os.sched_getaffinity(0))
    open_files = open_file_worker_limit()
    return (cpus, "cpus") if cpus <= open_files else (open_files, "open files")


@dataclass(frozen=True)
class OptimiserConfig:
    """Configuration for gradient descent optimiser algorithms.

    Controls learning rates, convergence criteria, and optimiser type
    for the gradient descent training process.
    """

    max_epochs: int
    warmup_epochs: int
    warmup_lr_start: float
    max_lr: float
    min_lr: float
    optimiser_type: str = field(default="adam")  # one of OPTIMISER_TYPES

    # Smoothing factor of the moving average of the relative loss change the stopping rule uses.
    loss_change_alpha: float = field(default=0.2)
    # Stop once the smoothed relative loss change falls below this, after at least
    # loss_change_min_epoch_fraction * max_epochs epochs. 0 disables the rule.
    loss_change_tolerance: float = field(default=1e-6)
    loss_change_min_epoch_fraction: float = field(default=0.2)

    # Fit in stages of this many epochs (``max_epochs`` is then their total): the
    # learning-rate schedule (warmup, then decay over the rest of the stage) restarts at
    # each stage and the best loss and stopping averages reset. The stopping rules are
    # off, so a stage always runs its epochs and the next starts at a multiple of this.
    stage_epochs: int | None = field(default=None)

    # L-BFGS-specific parameters (ignored for adam)
    lbfgs_history_size: int = field(default=10)
    lbfgs_max_step_norm: float | None = field(default=1.0)
    lbfgs_powell_damping: float = field(default=0.2)

    # Adam-specific parameters (ignored for lbfgs)
    adam_weight_decay: float = field(default=0.0)
    # None keeps each optimiser's own default. Lower it when the gradients are far
    # below the default, or eps rather than the gradient scale sets the step size.
    adam_eps: float | None = field(default=None)

    def __post_init__(self):
        if self.optimiser_type not in OPTIMISER_TYPES:
            raise ValueError(
                f"Unknown optimiser type {self.optimiser_type!r}; choose from {OPTIMISER_TYPES}"
            )

    @property
    def decay_epochs(self) -> int:
        """Epochs of learning-rate decay after the warmup, per stage."""
        return (self.stage_epochs or self.max_epochs) - self.warmup_epochs


@dataclass(frozen=True)
class WorkerRuntime:
    """How the worker processes run: how many, their log level and BLAS threads."""

    # Most workers computing at once; None (default) is the machine limit.
    num_workers: int | None = None

    # Level of each worker's own log file; WARNING and above also reach the main process.
    logging_level: int = field(default=logging.INFO)

    # BLAS/LAPACK threads per worker process. Every worker does dense linear algebra
    # (e.g. the Gauss-Newton Hessian) while the other workers do the same, so the
    # library default (one thread per core, per worker) oversubscribes the machine:
    # 16 closed-orbit workers took 3.4x longer per Hessian and pushed the load
    # average to ~290 on a 64-core host. 1 (default) keeps one thread per worker;
    # None leaves the library default.
    blas_threads: int | None = field(default=1)

    def __post_init__(self):
        if self.num_workers is not None and self.num_workers < 1:
            raise ValueError(f"WorkerRuntime.num_workers must be >= 1, got {self.num_workers}")

    @property
    def worker_limit(self) -> int:
        """``num_workers`` clipped to the machine limit."""
        limit, limited_by = machine_worker_limit()
        if self.num_workers is None:
            return limit
        if self.num_workers > limit:
            LOGGER.warning(
                "num_workers=%d exceeds the machine limit %d (%s)",
                self.num_workers,
                limit,
                limited_by,
            )
        return min(self.num_workers, limit)


@dataclass(frozen=True)
class TrackingDataConfig:
    """Which tracking data the fit uses and how its turns are batched."""

    # Fewest batches each worker's turns are split into; memory may need more. None (default)
    # takes the fewest that fit. Adam steps once per batch, so it needs a number. Kicker and
    # ACD multi-turn fits use 1 whatever is set here: each worker holds a single track.
    num_batches: int | None = None

    # Fraction of each file's turns to use, drawn at random. Must be in (0, 1].
    data_fraction: float = field(default=1.0)

    # Fraction of the files (shots) of each machine setting held out for the validation loss.
    # A setting with one file has none. Must be in [0, 1); 0.0 disables validation.
    validation_fraction: float = field(default=0.1)

    # Whether to include momenta (px, py) in loss function
    # When False, only positions (x, y) are used for optimisation
    optimise_momenta: bool = field(default=False)

    def __post_init__(self):
        if self.num_batches is not None and self.num_batches < 1:
            raise ValueError(f"TrackingDataConfig.num_batches must be >= 1, got {self.num_batches}")
        if not 0.0 < self.data_fraction <= 1.0:
            raise ValueError(
                f"TrackingDataConfig.data_fraction must be in (0, 1], got {self.data_fraction}"
            )
        if not 0.0 <= self.validation_fraction < 1.0:
            raise ValueError(
                "TrackingDataConfig.validation_fraction must be in [0, 1), "
                f"got {self.validation_fraction}"
            )


@dataclass(frozen=True)
class TrackingParameters:
    """What a tracking fit fits besides the magnet knobs, and every prior width."""

    # Fit one gain per BPM and plane on the positions, reading = (1 + g) * position, with a
    # Gaussian prior of this width. None fits no gains.
    bpm_gain_sigma: float | None = field(default=None)

    # Also fit one roll per BPM (MAD tilt convention), reading = (1 + g) R(θ) (x, y), with a
    # Gaussian prior of this width in rad. None fits no rolls; rolls need bpm_gain_sigma.
    bpm_roll_sigma: float | None = field(default=None)

    # Also fit one offset per BPM and plane, reading = M (x, y) + o, with a Gaussian prior of this
    # width per plane ("x", "y") in m. None fits no offsets; offsets need bpm_gain_sigma and absolute orbits.
    bpm_offset_sigma: dict[str, float] | None = field(default=None)

    # Zero-centred Gaussian prior widths, as POCO's knob_sigmas: keyed by knob
    # name or terminal attribute (e.g. dk1l); a BPM gain named here overrides bpm_gain_sigma.
    knob_sigmas: dict[str, float] | None = field(default=None)

    # LM only: also fit every particle's start x, px, y, py.
    fit_start_coords: bool = field(default=False)

    # LM only: solve every start from its first ``start_bpms`` BPMs, one step per point, so the
    # starts follow the fit (docs/start_chain_rule.md). Needs tracks from both AC-dipole markers.
    start_bpms: int | None = field(default=None)

    # Drive tunes (x, y) of each file, for the kick between the AC-dipole markers.
    start_drive_tunes: tuple[tuple[float, float], ...] | None = field(default=None)

    # AC-kick files driven at one setting, as groups of file indices (the ``volt_f<i>`` knobs):
    # each group has one amplitude per plane and every file its own drive phase. Needs LM.
    kick_groups: list[list[int]] | None = field(default=None)

    # Fitted parameters (by name) held at their start values with these absolute Gaussian
    # widths; the other parameters stay free. Used to score held-out files at frozen optics.
    held_knobs: dict[str, float] | None = field(default=None)

    # Measured fractional natural tunes (x, y): a Gaussian prior on the fitted lattice's. LM only.
    natural_tunes: tuple[float, float] | None = field(default=None)

    # Width of that tune prior.
    natural_tune_sigma: float = field(default=1e-5)

    # Planes ("x", "y") whose mean BPM gain is held at 0 (ZERO_MEAN_SIGMA prior); needs fitted gains.
    zero_mean_gain_planes: tuple[str, ...] = field(default=())

    # Regex of magnet knobs whose mean error over their magnets is held at 0.
    zero_mean_knob_pattern: str | None = field(default=None)

    # Width of that zero-mean gain prior (gain units).
    zero_mean_gain_sigma: float = field(default=ZERO_MEAN_SIGMA)

    # Uncertainty only: "true" is the full chi-square Hessian, Σ w (J Jᵀ + r ∂²m), from order-2 TPSA;
    # "gauss_newton" drops the residual term r ∂²m. The LM fit itself always uses Gauss-Newton.
    uncertainty_hessian: str = field(default="true")

    @property
    def start_derivatives(self) -> bool:
        """Whether the workers return the start-coordinate derivative blocks."""
        return self.fit_start_coords or self.start_bpms is not None

    def __post_init__(self):
        if self.uncertainty_hessian not in UNCERTAINTY_HESSIANS:
            raise ValueError(
                f"uncertainty_hessian must be one of {UNCERTAINTY_HESSIANS}, "
                f"got {self.uncertainty_hessian!r}"
            )
        if self.start_drive_tunes is not None and self.start_bpms is None:
            raise ValueError("start_drive_tunes needs start_bpms")
        if self.bpm_roll_sigma is not None and self.bpm_gain_sigma is None:
            raise ValueError("bpm_roll_sigma needs fitted gains (bpm_gain_sigma)")
        if self.kick_groups is not None:
            files = [file for group in self.kick_groups for file in group]
            if not self.kick_groups or not all(self.kick_groups) or len(files) != len(set(files)):
                raise ValueError("kick_groups must be non-empty groups of distinct file indices")
        if self.zero_mean_gain_planes and self.bpm_gain_sigma is None:
            raise ValueError("zero_mean_gain_planes needs fitted gains (bpm_gain_sigma)")
        if self.natural_tune_sigma <= 0:
            raise ValueError(f"natural_tune_sigma must be > 0, got {self.natural_tune_sigma}")
        if self.zero_mean_gain_sigma <= 0:
            raise ValueError(f"zero_mean_gain_sigma must be > 0, got {self.zero_mean_gain_sigma}")


# Global schema constant for data files (this is appropriate as a global)
FILE_COLUMNS: tuple[str, ...] = (
    "name",
    "turn",
    "bunch_number",
    "x",
    "px",
    "y",
    "py",
    "var_x",
    "var_y",
    "var_px",
    "var_py",
)
