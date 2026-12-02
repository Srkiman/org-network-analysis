"""The full set of node-level tests, as one tidy table."""

import pandas as pd

from .metrics import node_centrality
from .stats import holm_adjust, spearman_permutation_test

MEASURES = ("in_degree", "out_degree", "closeness", "betweenness")
ATTRIBUTES = ("tenure", "age", "rank")


def node_level_tests(
    graphs: dict,
    attrs: pd.DataFrame,
    measures=MEASURES,
    attributes=ATTRIBUTES,
    n_permutations: int = 10_000,
    seed: int = 2012,
) -> pd.DataFrame:
    """Spearman correlation of every centrality measure with every attribute.

    p_perm  node-level permutation p-value (two-sided)
    p_holm  Holm-adjusted across *all* tests in the table, because running
            many tests at the 0.05 level guarantees some false positives
    """
    rows = []
    for k, (network, graph) in enumerate(graphs.items()):
        centrality = node_centrality(graph).loc[attrs.index]
        for m, measure in enumerate(measures):
            for a, attribute in enumerate(attributes):
                result = spearman_permutation_test(
                    centrality[measure], attrs[attribute], n_permutations,
                    seed=seed + 100 * k + 10 * m + a,
                )
                rows.append(
                    {
                        "network": network,
                        "measure": measure,
                        "attribute": attribute,
                        "rho": result.statistic,
                        "p_perm": result.p_value,
                    }
                )
    table = pd.DataFrame(rows)
    table["p_holm"] = holm_adjust(table["p_perm"])
    table["significant"] = table["p_holm"] < 0.05
    return table
