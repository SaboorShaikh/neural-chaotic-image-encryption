"""Section 2.2 of Zhou et al.: hyperchaotic Lorenz (Eq. 1) and Chen (Eq. 2) in float64.

The original uses MATLAB's ``ode45``; we use SciPy's LSODA through ``odeint``.
"""
import numpy as np
from scipy.integrate import odeint

A, B, C, R = 10.0, 8.0 / 3.0, 28.0, -1.0      # Lorenz (r in [-1.52, -0.06] is hyperchaotic)
A2, B2, C2 = 35.0, 3.0, 28.0                  # Chen


def _lorenz(s, _t):
    x, y, z, w = s
    return (A * (y - x) + w, C * x - y - x * z, x * y - B * z, -y * z + R * w)


def _chen(s, _t):
    x, y, z = s
    return (A2 * (y - x), (C2 - A2) * x - x * z + C2 * y, x * y - B2 * z)


def trajectories(key7, n, dt=0.01, discard=1000):
    """Return an (n, 7) array: x, y, z, w (Lorenz) and x', y', z' (Chen).

    ``key7`` holds the seven initial values, which are the secret key of the original scheme.
    """
    t = np.arange(n + discard) * dt
    lor = odeint(_lorenz, key7[:4], t, rtol=1e-9, atol=1e-9, mxstep=10000)
    che = odeint(_chen, key7[4:], t, rtol=1e-9, atol=1e-9, mxstep=10000)
    return np.hstack([lor, che])[discard:]
