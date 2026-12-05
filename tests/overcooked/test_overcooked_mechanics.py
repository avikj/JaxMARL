"""
Deterministic mechanics, collision, and soup-delivery unit tests for Overcooked
(addresses the TODO in test_overcooked_rand_acts.py).
"""

import jax
import jax.numpy as jnp
from flax.core.frozen_dict import FrozenDict

from jaxmarl.environments.overcooked import Overcooked, OvercookedActions, layouts


def test_all_five_canonical_layouts_reset_and_step():
    rng = jax.random.PRNGKey(0)
    for name in (
        "cramped_room",
        "asymm_advantages",
        "coord_ring",
        "forced_coord",
        "counter_circuit",
    ):
        env = Overcooked(layout=FrozenDict(layouts[name]), random_reset=False)
        obs, state = env.reset(rng)
        assert set(obs.keys()) == {"agent_0", "agent_1"}
        assert state.agent_pos.shape == (2, 2)
        assert not bool(jnp.array_equal(state.agent_pos[0], state.agent_pos[1]))
        obs, state2, rewards, dones, _ = env.step(
            rng,
            state,
            {"agent_0": OvercookedActions.stay, "agent_1": OvercookedActions.stay},
        )
        assert rewards["agent_0"] == 0
        assert not bool(dones["__all__"])
        assert int(state2.step) == 1


def test_vertex_and_edge_swap_collisions_prevent_overlap():
    rng = jax.random.PRNGKey(42)
    env = Overcooked(layout=FrozenDict(layouts["cramped_room"]), random_reset=False)
    _, state = env.reset(rng)
    # In cramped_room, agent_0 starts at (1, 1) and agent_1 starts at (3, 1); cell (2, 1) is between them.
    # Both moving toward (2, 1) simultaneously must not superimpose agents.
    _, s_vertex, _, _, _ = env.step(
        rng,
        state,
        {"agent_0": OvercookedActions.right, "agent_1": OvercookedActions.left},
    )
    assert not bool(jnp.array_equal(s_vertex.agent_pos[0], s_vertex.agent_pos[1]))

    # Move agent_0 to (2, 1) while agent_1 stays at (3, 1), then attempt an edge-swap (right + left).
    _, s_adj, _, _, _ = env.step(
        rng,
        state,
        {"agent_0": OvercookedActions.right, "agent_1": OvercookedActions.stay},
    )
    _, s_swap, _, _, _ = env.step(
        rng,
        s_adj,
        {"agent_0": OvercookedActions.right, "agent_1": OvercookedActions.left},
    )
    assert bool(jnp.array_equal(s_swap.agent_pos, s_adj.agent_pos))


def test_full_soup_cook_and_delivery_reward_cramped_room():
    rng = jax.random.PRNGKey(7)
    env = Overcooked(layout=FrozenDict(layouts["cramped_room"]), random_reset=False)
    _, state = env.reset(rng)

    # Deterministic 1-agent sequence on cramped_room:
    # agent_0 at (1, 1): face left (0, 1) onion pile -> interact -> move right to (2, 1) -> face up (2, 0) pot -> interact (x3)
    load_one = [
        OvercookedActions.left,
        OvercookedActions.interact,
        OvercookedActions.right,
        OvercookedActions.up,
        OvercookedActions.interact,
        OvercookedActions.left,
    ]
    plan = (
        load_one * 3
        + [OvercookedActions.stay] * 20
        + [
            # Pick up plate at (1, 3): from (1, 1) move down to (1, 2), face down, interact
            OvercookedActions.down,
            OvercookedActions.interact,
            # Move to (2, 1) facing pot (2, 0), pick up cooked soup
            OvercookedActions.up,
            OvercookedActions.right,
            OvercookedActions.up,
            OvercookedActions.interact,
            # Deliver to serving goal at (3, 3): move right to (3, 1) -> down to (3, 2) -> interact
            OvercookedActions.right,
            OvercookedActions.down,
            OvercookedActions.interact,
        ]
    )

    total_reward = 0.0
    for act0 in plan:
        _, state, rewards, _, _ = env.step(
            rng,
            state,
            {"agent_0": int(act0), "agent_1": int(OvercookedActions.stay)},
        )
        total_reward += float(rewards["agent_0"])

    assert total_reward == 20.0
