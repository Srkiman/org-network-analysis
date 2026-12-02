"""Node-level and network-level measures (Wasserman & Faust, 1994)."""

import networkx as nx
import pandas as pd


def node_centrality(graph: nx.DiGraph) -> pd.DataFrame:
    """Centrality measures for every node, normalised to the 0-1 range.

    in_degree    share of colleagues who send a tie to the node
                 (advice: how many people come to you for advice)
    out_degree   share of colleagues the node sends a tie to
                 (advice: how many people you go to for advice)
    closeness    harmonic in-closeness: mean of 1/distance from every other
                 node to this one. Unlike classic closeness it stays defined
                 when some colleagues cannot reach the node at all.
    betweenness  share of shortest paths that pass through the node
                 (brokerage)
    """
    n = graph.number_of_nodes()
    harmonic = nx.harmonic_centrality(graph)  # uses incoming distances
    frame = pd.DataFrame(
        {
            "in_degree": dict(graph.in_degree()),
            "out_degree": dict(graph.out_degree()),
            "closeness": {node: value / (n - 1) for node, value in harmonic.items()},
            "betweenness": nx.betweenness_centrality(graph, normalized=True),
        }
    )
    frame[["in_degree", "out_degree"]] = frame[["in_degree", "out_degree"]] / (n - 1)
    return frame.sort_index()


def degree_centralization(graph: nx.DiGraph, direction: str = "in") -> float:
    """Freeman's degree centralization for a directed graph.

    1 = a star (one node receives every tie), 0 = all nodes equally central.
    The maximum possible sum of differences in a directed graph is (n - 1)^2.
    """
    degrees = dict(graph.in_degree() if direction == "in" else graph.out_degree())
    n = len(degrees)
    top = max(degrees.values())
    return sum(top - d for d in degrees.values()) / (n - 1) ** 2


def network_summary(graph: nx.DiGraph) -> dict:
    """Whole-network descriptives."""
    return {
        "nodes": graph.number_of_nodes(),
        "ties": graph.number_of_edges(),
        "density": nx.density(graph),
        "reciprocity": nx.reciprocity(graph),
        "in_degree_centralization": degree_centralization(graph, "in"),
        "out_degree_centralization": degree_centralization(graph, "out"),
    }
