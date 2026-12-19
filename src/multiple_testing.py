"""Phase 6: multiple-testing corrections, written out step by step (checked against statsmodels).

Holm (1979): controls the FAMILY-WISE ERROR RATE, the chance of even one false positive.
    Sort p ascending: p(1) <= ... <= p(m). Adjusted p(i) = max over j <= i of min(1, (m - j + 1) * p(j)).
    Equivalent to: compare p(1) with alpha/m, p(2) with alpha/(m-1), ... and stop at the first failure.

Benjamini-Hochberg (1995): controls the FALSE DISCOVERY RATE, the expected share of false
positives among the results called significant.
    Adjusted p(i) = min over j >= i of min(1, m/j * p(j)).
    Equivalent to: reject the k smallest, where k is the largest i with p(i) <= (i/m) * alpha.
"""

from __future__ import annotations

import numpy as np


def holm(p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj_sorted = np.maximum.accumulate(np.minimum(1.0, (m - np.arange(m)) * p[order]))
    out = np.empty(m)
    out[order] = adj_sorted
    return out


def benjamini_hochberg(p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    m = p.size
    order = np.argsort(p)
    scaled = np.minimum(1.0, m / np.arange(1, m + 1) * p[order])
    adj_sorted = np.minimum.accumulate(scaled[::-1])[::-1]
    out = np.empty(m)
    out[order] = adj_sorted
    return out
