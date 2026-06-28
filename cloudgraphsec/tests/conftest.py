"""Shared pytest fixtures for the CloudGraphSec test-suite."""
from __future__ import annotations

import pytest

from cloudgraphsec.core.graph_builder import build_graph
from cloudgraphsec.core.policy_parser import parse_environment
from cloudgraphsec.simulator.attack_injector import inject_attacks
from cloudgraphsec.simulator.env_generator import EnvConfig, generate_environment
from cloudgraphsec.simulator.ground_truth_labeler import label_graph


@pytest.fixture(scope="session")
def clean_env_dict():
    return generate_environment(EnvConfig.small())


@pytest.fixture(scope="session")
def injected_env():
    """A small environment with injected attacks: (dict, attacks)."""
    env = generate_environment(EnvConfig(name="t", num_users=30, num_roles=10,
                                         num_resources=20, difficulty="MEDIUM",
                                         seed=123))
    env, attacks = inject_attacks(env, seed=99)
    return env, attacks


@pytest.fixture(scope="session")
def labelled_graph(injected_env):
    """A built, ground-truth-labelled graph plus its attack paths."""
    env, attacks = injected_env
    G = build_graph(parse_environment(env, name="t"))
    edges_df, paths = label_graph(G, attacks)
    return G, attacks, paths, edges_df
