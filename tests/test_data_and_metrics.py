import networkx as nx
import numpy as np
import pytest

import ona


@pytest.fixture(scope="module")
def data():
    ties = ona.load_ties()
    attrs = ona.load_attributes()
    return ties, attrs, list(attrs.index)


def test_dataset_shape(data):
    ties, attrs, nodes = data
    assert len(nodes) == 21
    assert len(ties) == 21 * 20  # every ordered pair, no self-pairs
    assert ties[["advice", "friendship", "reports_to"]].sum().to_dict() == {
        "advice": 190,
        "friendship": 102,
        "reports_to": 20,
    }


def test_everyone_but_the_ceo_reports_to_exactly_one_person(data):
    ties, attrs, nodes = data
    reports = ties.groupby("ego")["reports_to"].sum()
    ceo = attrs.index[attrs["level"] == 1][0]
    assert reports[ceo] == 0
    assert (reports.drop(ceo) == 1).all()


def test_rank_reverses_level(data):
    _, attrs, _ = data
    assert attrs.loc[attrs["level"] == 1, "rank"].eq(3).all()
    assert attrs.loc[attrs["level"] == 3, "rank"].eq(1).all()


def test_matrix_and_graph_agree(data):
    ties, _, nodes = data
    matrix = ona.to_matrix(ties, "advice", nodes)
    graph = ona.to_graph(ties, "advice", nodes)
    assert matrix.sum() == graph.number_of_edges()
    assert np.array_equal(matrix, nx.to_numpy_array(graph, nodelist=nodes, dtype=int))


def test_centrality_on_a_star():
    # Everyone points to node 0: node 0 has full in-degree, the rest none.
    star = nx.DiGraph([(i, 0) for i in range(1, 5)])
    c = ona.node_centrality(star)
    assert c.loc[0, "in_degree"] == 1.0
    assert (c.loc[1:, "in_degree"] == 0).all()
    assert (c.loc[1:, "out_degree"] == 0.25).all()
    assert c.loc[0, "closeness"] == 1.0
    assert ona.degree_centralization(star, "in") == pytest.approx(1.0)


def test_closeness_handles_unreachable_nodes():
    # Node 2 cannot be reached by anyone: classic closeness would be undefined.
    graph = nx.DiGraph([(2, 1), (1, 0)])
    c = ona.node_centrality(graph)
    assert c.loc[2, "closeness"] == 0
    assert c.loc[0, "closeness"] == pytest.approx((1 + 0.5) / 2)


def test_centralization_is_zero_for_a_cycle():
    cycle = nx.DiGraph([(0, 1), (1, 2), (2, 3), (3, 0)])
    assert ona.degree_centralization(cycle, "in") == 0
