import numpy as np
import pytest
from scipy import stats

import ona


def test_holm_matches_hand_calculation():
    # Sorted p-values 0.01, 0.02, 0.03, 0.04 with m = 4:
    # 4*0.01 = 0.04, 3*0.02 = 0.06, 2*0.03 = 0.06, 1*0.04 = 0.04 -> 0.06 (monotone)
    adjusted = ona.holm_adjust([0.03, 0.01, 0.04, 0.02])
    assert adjusted == pytest.approx([0.06, 0.04, 0.06, 0.06])


def test_holm_caps_at_one():
    assert ona.holm_adjust([0.5, 0.9]).max() == 1.0


def test_spearman_permutation_close_to_classic_test():
    rng = np.random.default_rng(1)
    x = rng.normal(size=30)
    y = 0.5 * x + rng.normal(size=30)
    result = ona.spearman_permutation_test(x, y, n_permutations=5000, seed=1)
    rho, p = stats.spearmanr(x, y)
    assert result.statistic == pytest.approx(rho)
    assert result.p_value == pytest.approx(p, abs=0.02)


def test_permutation_p_value_is_never_zero():
    x = np.arange(20)
    result = ona.spearman_permutation_test(x, x, n_permutations=500, seed=0)
    assert result.statistic == pytest.approx(1.0)
    assert result.p_value == pytest.approx(1 / 501)


def test_qap_detects_identical_networks():
    rng = np.random.default_rng(3)
    a = (rng.random((15, 15)) < 0.3).astype(int)
    np.fill_diagonal(a, 0)
    result = ona.qap_correlation(a, a, n_permutations=500, seed=0)
    assert result.statistic == pytest.approx(1.0)
    assert result.p_value < 0.01


def test_qap_does_not_flag_unrelated_networks():
    rng = np.random.default_rng(4)
    a = (rng.random((15, 15)) < 0.3).astype(int)
    b = (rng.random((15, 15)) < 0.3).astype(int)
    np.fill_diagonal(a, 0)
    np.fill_diagonal(b, 0)
    result = ona.qap_correlation(a, b, n_permutations=1000, seed=0)
    assert result.p_value > 0.05


def test_qap_is_relabelling_invariant():
    # Relabelling the nodes of both networks the same way must not change r.
    rng = np.random.default_rng(5)
    a = (rng.random((12, 12)) < 0.4).astype(int)
    b = (rng.random((12, 12)) < 0.4).astype(int)
    order = rng.permutation(12)
    r1 = ona.qap_correlation(a, b, n_permutations=10).statistic
    r2 = ona.qap_correlation(a[np.ix_(order, order)], b[np.ix_(order, order)],
                             n_permutations=10).statistic
    assert r1 == pytest.approx(r2)


def test_node_level_tests_table():
    ties = ona.load_ties()
    attrs = ona.load_attributes()
    nodes = list(attrs.index)
    graphs = {rel: ona.to_graph(ties, rel, nodes) for rel in ("advice", "friendship")}
    table = ona.node_level_tests(graphs, attrs, n_permutations=200)
    assert len(table) == 2 * len(ona.MEASURES) * len(ona.ATTRIBUTES)
    assert (table["p_holm"] >= table["p_perm"]).all()
    assert table["rho"].between(-1, 1).all()
