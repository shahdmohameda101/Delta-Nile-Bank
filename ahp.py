"""AHP (Analytic Hierarchy Process) - derives criteria weights from pairwise comparisons.

Saaty 1-9 scale: for a pair (i, j), a value above 1 means criterion i is more
important than j; a value below 1 (e.g. 1/3) means j is more important than i.

  1. Build the reciprocal pairwise comparison matrix.
  2. Weights = principal eigenvector (normalized to sum 1).
  3. Consistency: CI = (lambda_max - n) / (n - 1), CR = CI / RI.
     CR < 0.10 is considered acceptable.

The weights it returns can be passed straight to run_decision_matrix / run_topsis.
"""

import numpy as np
import pandas as pd

# Random Index (Saaty) for matrix sizes 1..10
RI = {1: 0, 2: 0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}


def build_matrix(n, upper):
    """upper: dict {(i, j): value} for i < j. Returns the full reciprocal matrix."""
    m = np.ones((n, n))
    for (i, j), v in upper.items():
        m[i, j] = v
        m[j, i] = 1 / v
    return m


def run_ahp(criteria, matrix):
    """Returns a dict with matrix, weights, lambda_max, CI, CR and consistent flag."""
    m = np.array(matrix, dtype=float)
    n = len(criteria)
    if n < 2:
        raise ValueError("AHP needs at least two criteria.")
    if n > 10:
        raise ValueError("AHP supports up to 10 criteria.")
    if m.shape != (n, n):
        raise ValueError("Pairwise matrix must be square and match the criteria.")
    if not np.isfinite(m).all() or (m <= 0).any():
        raise ValueError("All comparisons must be positive numbers.")

    # Principal eigenvector -> weights
    vals, vecs = np.linalg.eig(m)
    k = int(np.argmax(vals.real))
    w = np.abs(vecs[:, k].real)
    w = w / w.sum()
    lam = float(vals[k].real)

    # Consistency
    ci = (lam - n) / (n - 1)
    cr = ci / RI[n] if RI[n] > 0 else 0.0
    cr = max(cr, 0.0)  # tiny negative values from floating point

    return {
        "matrix": pd.DataFrame(m, index=criteria, columns=criteria),
        "weights": pd.Series(w, index=criteria),
        "lambda_max": lam,
        "CI": ci,
        "CR": cr,
        "consistent": cr < 0.10,
    }