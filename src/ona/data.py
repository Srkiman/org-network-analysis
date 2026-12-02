"""Loading the Krackhardt high-tech managers data."""

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RELATIONS = ("advice", "friendship", "reports_to")
LEVEL_NAMES = {1: "CEO", 2: "Vice president", 3: "Manager"}


def load_ties(path: Path | str = DATA_DIR / "krackhardt_ties.csv") -> pd.DataFrame:
    """One row per ordered pair (ego, alter) with a 0/1 column per relation.

    A 1 in ``advice`` means *ego goes to alter for advice*,
    in ``friendship`` *ego names alter as a friend* and
    in ``reports_to`` *ego reports to alter*.
    """
    ties = pd.read_csv(path)
    missing = set(RELATIONS) - set(ties.columns)
    if missing:
        raise ValueError(f"Missing relation columns: {sorted(missing)}")
    if (ties["ego"] == ties["alter"]).any():
        raise ValueError("Self-ties are not allowed")
    return ties


def load_attributes(
    path: Path | str = DATA_DIR / "krackhardt_attributes.csv",
) -> pd.DataFrame:
    """Manager attributes indexed by id.

    ``rank`` is added so that a higher number means a more senior position
    (CEO = 3, vice president = 2, manager = 1), which makes correlations
    easier to read than the original ``level`` coding (1 = CEO).
    """
    attrs = pd.read_csv(path).set_index("id").sort_index()
    attrs["rank"] = 4 - attrs["level"]
    attrs["level_name"] = attrs["level"].map(LEVEL_NAMES)
    return attrs


def to_matrix(ties: pd.DataFrame, relation: str, nodes: list[int]) -> np.ndarray:
    """Adjacency matrix X where X[i, j] = 1 if node i sends a tie to node j."""
    index = {node: k for k, node in enumerate(nodes)}
    n = len(nodes)
    matrix = np.zeros((n, n), dtype=int)
    present = ties[ties[relation] == 1]
    for ego, alter in zip(present["ego"], present["alter"]):
        matrix[index[ego], index[alter]] = 1
    return matrix


def to_graph(ties: pd.DataFrame, relation: str, nodes: list[int]) -> nx.DiGraph:
    """Directed graph for one relation, including isolated nodes."""
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    present = ties[ties[relation] == 1]
    graph.add_edges_from(zip(present["ego"], present["alter"]))
    return graph
