"""Tests for env generation, attack injection and ground-truth labelling."""
from __future__ import annotations

from cloudgraphsec.core import edge_classifier as EC
from cloudgraphsec.core.graph_builder import build_graph
from cloudgraphsec.core.policy_parser import (
    looks_like_live_environment, parse_environment)
from cloudgraphsec.evaluation.baseline_traversal import RuleBaseline
from cloudgraphsec.simulator.env_generator import EnvConfig, generate_environment
from cloudgraphsec.simulator.ground_truth_labeler import label_summary


def test_generated_env_has_expected_shape():
    env = generate_environment(EnvConfig.small())
    assert "UserDetailList" in env and "RoleDetailList" in env
    assert "Policies" in env and "_CloudGraphSec" in env
    assert env["_CloudGraphSec"]["Synthetic"] is True
    assert len(env["UserDetailList"]) == EnvConfig.small().num_users


def test_generated_env_is_clean():
    """A freshly generated env has no injected attacks recorded."""
    env = generate_environment(EnvConfig.small())
    assert env["_CloudGraphSec"].get("InjectedAttacks", []) == []


def test_synthetic_marker_disables_live_guard():
    env = generate_environment(EnvConfig.small())
    assert looks_like_live_environment(env) is False
    # Remove the marker -> looks live.
    env["_CloudGraphSec"]["Synthetic"] = False
    assert looks_like_live_environment(env) is True


def test_injection_adds_attacks(injected_env):
    env, attacks = injected_env
    assert len(attacks) >= 3
    assert env["_CloudGraphSec"]["InjectedAttacks"]
    for a in attacks:
        assert a.source_principal.startswith("arn:aws:iam::")
        assert a.actions


def test_labels_mark_positive_edges(labelled_graph):
    G, attacks, paths, edges_df = labelled_graph
    summary = label_summary(edges_df)
    assert summary["positive_edges"] > 0
    assert summary["positive_ratio"] < 0.2  # rare positive class
    # Every attack resolves to >= 1 graph edge.
    for aid, edge_list in paths.items():
        assert len(edge_list) >= 1


def test_rule_baseline_recall_is_high(labelled_graph):
    """The rule baseline should catch (almost) every injected edge."""
    G, attacks, paths, edges_df = labelled_graph
    preds = RuleBaseline().predict_edges(G)
    pos = [(u, v, d.get("etype", k))
           for u, v, k, d in G.edges(keys=True, data=True) if d.get("label") == 1]
    caught = sum(1 for e in pos if preds.get(e, 0.0) >= 0.5)
    assert caught / max(len(pos), 1) >= 0.9


def test_difficulty_controls_hops():
    env = generate_environment(EnvConfig(name="hard", num_users=40, num_roles=15,
                                         num_resources=20, difficulty="HARD",
                                         seed=7))
    from cloudgraphsec.simulator.attack_injector import inject_attacks
    _, attacks = inject_attacks(env, seed=7)
    assert any(a.hops >= 3 for a in attacks)
