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

## Iteration

The starts begin at the reconstructed (measured) ones. Each evaluated point takes one solve at the
starts $s$ it was tracked from, giving the step $\delta$ to the solved starts and $S$. An accepted
point then applies $\delta$, and the loss there is the one later trials are compared with, so a
step is judged by its parameters alone. A trial tracks $s + \delta + S \Delta p$. Held-out particles
are solved from their own readings.

The reference loss can be higher than the loss the point was accepted with: the near readings
under the kick constraint and the whole tracks need not have the same best starts.

## Convergence

The chi-square by which $\delta$ moves the predicted readings,
$\sum_p \delta_p^\top A_p^\top W A_p \delta_p$ over the whole training tracks, must be within the
loss tolerance at the best point for the fit to converge. If the fit would stop while it is not,
the best point is evaluated again, at the starts it now has, which gives a new $\delta$.

## Chain rule

With $\nabla_s L$ and the blocks $H_{ps}$, $H_{ss}$ of the whole track from the workers,

$$
\nabla \tilde L = \nabla_p L + H_{ps} \delta + S^\top (\nabla_s L + H_{ss} \delta), \qquad
\tilde H = H + H_{ps} S + S^\top H_{sp} + S^\top H_{ss} S .
$$

The gradient is that of the model at $s + \delta$, the point trials are compared with.

## Not included

- The uncertainty stage (sandwich estimate) treats the start readings as before the solve.
- Kick groups, fitted starts and an initial-conditions callback are refused.

At a kicker the launch `x, y` are known, so only `px, py` are solved, each file on its own;
no drive tunes are needed.
