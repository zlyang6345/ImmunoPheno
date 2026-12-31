"""The anchor scores of STvEA on random neighbors."""
import contextlib
import io

import numpy as np
import pandas as pd

from immunopheno.stvea_mapping import Mapping

N_REFERENCE, N_QUERY, K = 60, 40, 10


def test_anchor_scores_are_the_shared_neighbors():
    """score_anchors() computes the anchors only; the scores must be those of the product for all pairs of cells."""
    generator = np.random.default_rng(0)

    def neighbors_among(n_from: int, n_to: int) -> pd.DataFrame:
        """(n_from, K), K different random neighbors of each cell"""
        return pd.DataFrame([generator.choice(n_to, K, replace=False) for _ in range(n_from)])

    sizes = {"r": N_REFERENCE, "q": N_QUERY}
    neighbors = {f"nn_{a}{b}": {"nn_idx": neighbors_among(sizes[a], sizes[b])} for a in "rq" for b in "rq"}
    pairs = generator.choice(N_REFERENCE * N_QUERY, 200, replace=False)
    anchors = pd.DataFrame({"cellr": pairs // N_QUERY, "cellq": pairs % N_QUERY, "score": 1}).astype("uint32")

    # Which cells are neighbors, (n_cells, n_cells), reference cells first; shared neighbors of every pair of cells
    is_neighbor = np.zeros((N_REFERENCE + N_QUERY,) * 2)
    for a, first_row in (("r", 0), ("q", N_REFERENCE)):
        for b, first_column in (("r", 0), ("q", N_REFERENCE)):
            for cell, of_cell in enumerate(neighbors[f"nn_{a}{b}"]["nn_idx"].to_numpy()):
                is_neighbor[first_row + cell, first_column + of_cell] = 1
    shared = (is_neighbor @ is_neighbor.T)[anchors["cellr"], anchors["cellq"] + N_REFERENCE]
    expected = anchors.assign(score=shared).query("score > 0").sort_values(["cellr", "cellq"])
    high, low = expected["score"].quantile((0.9, 0.01))

    with contextlib.redirect_stdout(io.StringIO()):
        scored = Mapping.score_anchors(neighbors, anchors.copy(), N_REFERENCE, N_QUERY, k_score=K)
    assert (scored[["cellr", "cellq"]].to_numpy() == expected[["cellr", "cellq"]].to_numpy()).all()
    np.testing.assert_allclose(scored["score"], ((expected["score"] - low) / (high - low)).clip(0, 1))
