import math
import random
import sys
from pathlib import Path

import networkx as nx
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import link_prediction as lp


@pytest.fixture(scope="module")
def graph():
    return nx.connected_watts_strogatz_graph(120, 6, 0.2, seed=1)


def test_split_keeps_the_training_graph_connected(graph):
    train_graph, train_edges, test_edges = lp.split_edges(graph)
    assert len(test_edges) == int(graph.number_of_edges() * lp.TEST_RATIO)
    assert nx.is_connected(train_graph)
    assert not any(train_graph.has_edge(*edge) for edge in test_edges)
    assert len(train_edges) + len(test_edges) == graph.number_of_edges()


def test_negative_pairs_are_never_real_edges(graph):
    _, train_edges, test_edges = lp.split_edges(graph)
    train_neg, test_neg = lp.sample_negative_edges(graph, train_edges, test_edges)
    assert (len(train_neg), len(test_neg)) == (len(train_edges), len(test_edges))
    assert not any(graph.has_edge(*edge) for edge in train_neg + test_neg)
    assert not set(train_neg) & set(test_neg)


def test_too_many_negative_pairs_is_an_error():
    with pytest.raises(ValueError):
        lp._sample_non_edges(3, 3, {(0, 1)}, random.Random(0))


def test_heuristics_match_networkx(graph):
    pairs = random.Random(0).sample(list(nx.non_edges(graph)), 200)
    for ours, theirs in (
        (lp.jaccard_score, nx.jaccard_coefficient),
        (lp.adamic_adar_score, nx.adamic_adar_index),
        (lp.resource_allocation_score, nx.resource_allocation_index),
    ):
        for u, v, expected in theirs(graph, pairs):
            assert math.isclose(ours(graph, u, v), expected, abs_tol=1e-12)


def test_symmetric_pagerank_ignores_the_order(graph):
    assert math.isclose(
        lp.symmetric_rooted_page_rank_score(graph, 3, 50),
        lp.symmetric_rooted_page_rank_score(graph, 50, 3),
    )


def test_perfect_and_reversed_scores():
    assert lp.evaluate_metrics([0.9, 0.8], [0.2, 0.1])["auc"] == 1.0
    assert lp.evaluate_metrics([0.2, 0.1], [0.9, 0.8])["auc"] == 0.0


def test_edge_embeddings_and_dot_predictor_are_symmetric():
    z = torch.randn(10, 8, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(lp.create_edge_embeddings(z, [(1, 2)]), lp.create_edge_embeddings(z, [(2, 1)]))
    predictor = lp.DotPredictor()
    assert torch.allclose(predictor(z, [1], [2]), predictor(z, [2], [1]))
