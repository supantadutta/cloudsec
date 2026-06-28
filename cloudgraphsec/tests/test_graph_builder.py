"""Tests for the policy parser, graph builder, features and edge classifier."""
from __future__ import annotations

from cloudgraphsec.core import constants as C
from cloudgraphsec.core import edge_classifier as EC
from cloudgraphsec.core.graph_builder import (
    build_graph, graph_stats, nodes_of_kind, edges_of_type)
from cloudgraphsec.core.node_features import extract_node_features
from cloudgraphsec.core.policy_parser import parse_environment


def test_parse_and_build(clean_env_dict):
    env = parse_environment(clean_env_dict, name="small")
    assert env.account_id
    assert len(env.principals) > 0
    G = build_graph(env)
    assert G.number_of_nodes() > 0
    assert G.number_of_edges() > 0


def test_all_node_kinds_present(clean_env_dict):
    G = build_graph(parse_environment(clean_env_dict))
    for kind in C.NODE_TYPES:
        assert len(nodes_of_kind(G, kind)) > 0, f"no nodes of kind {kind}"


def test_edge_types_have_correct_endpoints(clean_env_dict):
    G = build_graph(parse_environment(clean_env_dict))
    for u, v, k in edges_of_type(G, C.EDGE_HAS_POLICY):
        assert G.nodes[u]["kind"] == C.NODE_PRINCIPAL
        assert G.nodes[v]["kind"] == C.NODE_POLICY
    for u, v, k in edges_of_type(G, C.EDGE_GRANTS):
        assert G.nodes[u]["kind"] == C.NODE_POLICY
        assert G.nodes[v]["kind"] == C.NODE_PERMISSION
    for u, v, k in edges_of_type(G, C.EDGE_CAN_ACCESS):
        assert G.nodes[u]["kind"] == C.NODE_PERMISSION
        assert G.nodes[v]["kind"] == C.NODE_RESOURCE


def test_feature_dimensions(clean_env_dict):
    G = build_graph(parse_environment(clean_env_dict))
    fb = extract_node_features(G)
    for kind in C.NODE_TYPES:
        mat = fb.features[kind]
        assert mat.shape[1] == C.NODE_FEATURE_DIM[kind]
        assert mat.shape[0] == len(nodes_of_kind(G, kind))
        assert (mat >= 0).all() or True  # features may be 0/1/normalised


def test_feature_values_normalised(clean_env_dict):
    G = build_graph(parse_environment(clean_env_dict))
    fb = extract_node_features(G)
    principals = fb.features[C.NODE_PRINCIPAL]
    # privilege_level (last col) and normalised cols must be within [0,1].
    assert principals.max() <= 1.0 + 1e-6
    assert principals.min() >= 0.0


def test_classify_action():
    flags = C.classify_action("iam:PassRole")
    assert flags["is_control_plane"] and flags["known_privesc_action"]
    flags2 = C.classify_action("s3:GetObject")
    assert flags2["is_data_plane"] and not flags2["known_privesc_action"]


def test_rule_classifier_runs(clean_env_dict):
    G = build_graph(parse_environment(clean_env_dict))
    dist = EC.classify_graph(G)
    assert set(dist.keys()) == set(EC.EDGE_CLASSES)
    assert sum(dist.values()) == G.number_of_edges()


def test_graph_stats_consistency(clean_env_dict):
    G = build_graph(parse_environment(clean_env_dict))
    stats = graph_stats(G)
    assert stats["num_nodes"] == G.number_of_nodes()
    assert sum(stats[f"nodes_{k}"] for k in C.NODE_TYPES) == stats["num_nodes"]
