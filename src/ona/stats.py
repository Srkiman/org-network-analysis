"""Permutation tests for network data and multiple-testing correction.

Classic p-values assume independent observations. Ties in a network are not
independent (one popular person appears in many dyads), so network studies
use permutation tests instead: shuffle the data many times in a way that
keeps the network structure intact, and ask how often a result at least as
strong as the observed one appears by chance.
"""

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class TestResult:
    statistic: float
    p_value: float
    null_distribution: np.ndarray


def _two_sided_p(observed: float, null: np.ndarray) -> float:
    # +1 in numerator and denominator: the observed arrangement is itself one
    # of the possible permutations, so p can never be exactly zero.
    extreme = np.sum(np.abs(null) >= abs(observed) - 1e-12)
    return (extreme + 1) / (len(null) + 1)


def spearman_permutation_test(
    x, y, n_permutations: int = 10_000, seed: int | None = 0
) -> TestResult:
    """Spearman correlation with a node-level permutation p-value.

    The attribute vector ``y`` is shuffled across nodes while the network
    measure ``x`` stays fixed, so the null hypothesis is "attributes are
    assigned to network positions at random".
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError("x and y must have the same length")
    rng = np.random.default_rng(seed)
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    observed = np.corrcoef(rx, ry)[0, 1]
    null = np.array(
        [np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(n_permutations)]
    )
    return TestResult(observed, _two_sided_p(observed, null), null)


def _off_diagonal(matrix: np.ndarray) -> np.ndarray:
    mask = ~np.eye(matrix.shape[0], dtype=bool)
    return matrix[mask]


def qap_correlation(
    a: np.ndarray, b: np.ndarray, n_permutations: int = 10_000, seed: int | None = 0
) -> TestResult:
    """Quadratic Assignment Procedure (QAP) test of two networks on the same nodes.

    Correlates the off-diagonal cells of two adjacency matrices, then builds
    the null distribution by relabelling the nodes of ``b`` (permuting its
    rows and columns together). This keeps each network's structure - degree
    distribution, reciprocity, clustering - and only breaks the link between
    the two networks (Krackhardt, 1988).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.shape[0] != a.shape[1]:
        raise ValueError("a and b must be square matrices of the same size")
    rng = np.random.default_rng(seed)
    va = _off_diagonal(a)
    observed = np.corrcoef(va, _off_diagonal(b))[0, 1]
    null = np.empty(n_permutations)
    for k in range(n_permutations):
        order = rng.permutation(a.shape[0])
        null[k] = np.corrcoef(va, _off_diagonal(b[np.ix_(order, order)]))[0, 1]
    return TestResult(observed, _two_sided_p(observed, null), null)


def naive_dyad_correlation(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Pearson correlation of two matrices treating every dyad as independent.

    Shown only for comparison with QAP - this p-value is too optimistic.
    """
    r, p = stats.pearsonr(_off_diagonal(np.asarray(a)), _off_diagonal(np.asarray(b)))
    return float(r), float(p)


def holm_adjust(p_values) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (controls the family-wise error rate).

    Uniformly more powerful than plain Bonferroni. Compare each adjusted
    p-value with the usual 0.05.
    """
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted_sorted = np.maximum.accumulate((m - np.arange(m)) * p[order])
    adjusted = np.empty(m)
    adjusted[order] = np.minimum(adjusted_sorted, 1.0)
    return adjusted
