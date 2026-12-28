"""Toy illustration on synthetic data: where rounding happens in a decaying
linear recurrence (a Mamba-2 style scalar-decay state).

Inspired by Liou et al., ReplaySSM: Cache SSM Inputs, Not State
(arXiv:2610.13778). Every choice here (sizes, quantizer, decay values) belongs
to this toy only. Nothing here is the paper's method or code.

Recurrence per head:
    S_t = a * S_{t-1} + v_t k_t^T        (state, shape dv x dk)
    o_t = S_t q_t                         (output, shape dv)

Two placements of the same quantizer Q are compared against an exact
float64 run:
    carried:   S_t = Q(a * S_{t-1} + v_t k_t^T), output read from S_t.
               Rounding error re-enters every later update.
    read copy: S_t stays exact. The output is read from Q(S_t).
               Each step sees exactly one rounding.
"""

import numpy as np


def quantize(x, bits):
    """Symmetric uniform round-to-nearest with a per-row absmax scale.

    Rows run along the last axis. A row of zeros is left unchanged.
    This is a simple toy quantizer, not any specific hardware format.
    """
    qmax = 2 ** (bits - 1) - 1
    scale = np.max(np.abs(x), axis=-1, keepdims=True) / qmax
    scale = np.where(scale == 0.0, 1.0, scale)
    return np.round(x / scale) * scale


def make_inputs(rng, steps, heads, dk, dv):
    """Synthetic keys, values and queries.

    Keys and queries are unit-norm Gaussian directions. Values are standard
    Gaussian. Returned shapes are (steps, heads, d).
    """
    k = rng.standard_normal((steps, heads, dk))
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    v = rng.standard_normal((steps, heads, dv))
    q = rng.standard_normal((steps, heads, dk))
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    return k, v, q


def read_output(state, q_t):
    """Compute o = S q for every head. state is (H, dv, dk), q_t is (H, dk)."""
    return (state @ q_t[:, :, None])[:, :, 0]


def run_recurrence(alpha, bits, k, v, q):
    """Run exact, carried-rounding and read-copy-rounding versions together.

    Returns two arrays of length steps: the relative output error per step
    (norm over all heads) for the carried placement and for the read-copy
    placement, both measured against the exact float64 recurrence.
    """
    steps, heads, dk = k.shape
    dv = v.shape[2]
    s_exact = np.zeros((heads, dv, dk))
    s_carried = np.zeros((heads, dv, dk))
    err_carried = np.empty(steps)
    err_read = np.empty(steps)

    for t in range(steps):
        # Rank-1 update per head, the same for all three versions.
        upd = v[t][:, :, None] * k[t][:, None, :]

        # Exact reference state.
        s_exact = alpha * s_exact + upd

        # Carried placement: the rounded state feeds the next step.
        s_carried = quantize(alpha * s_carried + upd, bits)

        o_exact = read_output(s_exact, q[t])
        o_carried = read_output(s_carried, q[t])
        # Read-copy placement: round a throwaway copy of the exact state.
        o_read = read_output(quantize(s_exact, bits), q[t])

        denom = np.linalg.norm(o_exact)
        err_carried[t] = np.linalg.norm(o_carried - o_exact) / denom
        err_read[t] = np.linalg.norm(o_read - o_exact) / denom

    return err_carried, err_read


def reference_ratio(alpha):
    """Independent-error reference for the carried / read-copy error ratio.

    If each step added an independent rounding error of the same size, the
    carried error would follow E_t = a E_{t-1} + e_t, with steady-state
    standard deviation sigma / sqrt(1 - a^2), while the read copy has one
    rounding of size sigma. Round to nearest is not independent noise (for
    example, a decay step smaller than half a quantization step is rounded
    away), so measured ratios can differ from this curve.
    """
    return 1.0 / np.sqrt(1.0 - alpha ** 2)
