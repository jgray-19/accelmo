# Starts solved from the near BPMs

`TrackingParameters.start_bpms` and `start_drive_tunes` (LM fit only), for tracks that start at the
AC-dipole markers. Code: `accelmo/tracking/start_solve.py`, `TrackingLMProblem`.

## Start solve

For particle $p$ take the readings at the first `start_bpms` BPMs of its track, with residuals $r$,
weights $W$, start derivative $A = \partial r / \partial s_p$ and parameter derivative
$J = \partial r / \partial p$ (magnets and BPM readout), all from the particle's own track.

The particles starting just before ($b$) and just after ($a$) the AC dipole on one turn share $x$
and $y$, and their momenta differ by the kick of their file:

$$
s_a = s_b + D_n \theta, \qquad
D_n \theta = c + \alpha \sin 2 \pi Q n + \beta \cos 2 \pi Q n \quad (p_x, p_y).
$$

One Gauss-Newton step of the near readings under this constraint gives the starts; the same matrix
applied to $-A^\top W J$ gives $S = \partial s / \partial p$. A particle without a partner (and a file
with fewer than 3 pairs) is solved alone. The term of $S$ proportional to $r$ is dropped.

The starts are solved again at every accepted point until they move by less than `START_ATOL`.
Trials move them linearly, $s + S \Delta p$. Held-out particles are solved from their own readings.

## Chain rule

With $\nabla_s L$ and the blocks $H_{ps}$, $H_{ss}$ of the whole track from the workers,

$$
\nabla \tilde L = \nabla_p L + S^\top \nabla_s L, \qquad
\tilde H = H + H_{ps} S + S^\top H_{sp} + S^\top H_{ss} S .
$$

## Not included

- The uncertainty stage (sandwich estimate) treats the start readings as before the solve.
- Kick groups, fitted starts and an initial-conditions callback are refused.

At a kicker the launch `x, y` are known, so only `px, py` are solved, each file on its own;
no drive tunes are needed.
