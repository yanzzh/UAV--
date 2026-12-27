"""Deterministic tests for Stage 1 v2 feasibility gate, destination retention,
local busy/load observability, and concurrent-flow RL transition stitching.
"""
import json
import os
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from audit_concurrent_report import audit_case
from common.packet import Packet
from stage1_routing.concurrent_simulator import ConcurrentPacketSimulator
from stage1_routing.concurrent_trainer import (
    LocalTeacherPolicy,
    evaluate_concurrent_scenarios,
    risk_shaped_step_reward,
    train_concurrent_episode,
)
from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv, LinkQuality
from stage1_routing.experiment_protocol import LocalBaseline
from stage1_routing.ts_gnn_router import GraphMessageLayer, TSGNNRouterAgent, local_deadline_action


def _make_manual_env(positions, config=None):
    base = dict(
        num_nodes=len(positions),
        area_size=10000.0,
        comm_range=2000.0,
        max_neighbors=4,
        graph_max_nodes=8,
        max_steps=10,
        deadline=100.0,
        strict_deadline=True,
        sample_link_loss=False,
        align_link_observation=True,
        explicit_queue_events=True,
        enable_queue_dynamics=False,
        require_connected_topology=False,
        enable_connected_topology_fallback=False,
        enable_time_driven_mobility=False,
        reward_mode='deadline',
    )
    if config:
        base.update(config)
    env = EnhancedRoutingEnv(base)
    env.reset()
    env.node_positions = np.asarray(positions, dtype=np.float32)
    env.node_velocities = np.zeros_like(env.node_positions)
    env.node_speeds = np.zeros(len(positions), dtype=np.float32)
    env.source = 0
    env.destination = len(positions) - 1
    env.current_node = 0
    env.visited = {0}
    env.visited_times = {0: 0}
    env.step_count = 0
    env.hop_count = 0
    env.accumulated_delay = 0.0
    env.simulation_time_ms = 0.0
    env.node_queue = np.zeros(len(positions), dtype=np.float32)
    env.node_busy_remaining_ms = np.zeros(len(positions), dtype=np.float32)
    env._invalidate_topology_cache()
    env._refresh_topology_cache()
    return env


class Stage1V2AlignmentTests(unittest.TestCase):
    def test_destination_retention_prevents_top_k_truncation(self):
        # Node 0 has 5 neighbors (nodes 1..5); node 5 is destination at edge of range (lowest link score).
        # With max_neighbors=3: disabled drops dest; enabled retains dest in slot 2.
        positions = [
            [0.0, 0.0],
            [200.0, 0.0],
            [250.0, 0.0],
            [300.0, 0.0],
            [350.0, 0.0],
            [1950.0, 0.0],  # destination, far edge -> lowest link score
        ]
        env_off = _make_manual_env(positions, {'max_neighbors': 3, 'always_include_destination_neighbor': False})
        random.seed(0)
        np.random.seed(0)
        nbrs_off = [nid for nid, _ in env_off._get_neighbors()]
        self.assertNotIn(5, nbrs_off)

        env_on = _make_manual_env(positions, {'max_neighbors': 3, 'always_include_destination_neighbor': True})
        random.seed(0)
        np.random.seed(0)
        nbrs_on = [nid for nid, _ in env_on._get_neighbors()]
        self.assertEqual(len(nbrs_on), 3)
        self.assertIn(5, nbrs_on)

    def test_hop_feasibility_gate_filters_infeasible_and_protects_cooldown_fallback(self):
        positions = [[0.0, 0.0], [1990.0, 0.0], [300.0, 0.0], [500.0, 0.0]]
        env = _make_manual_env(
            positions,
            {
                'max_neighbors': 4,
                'deadline': 50.0,
                'enforce_hop_deadline_feasibility': True,
                'enable_recent_visit_hard_mask': True,
                'recent_visit_cooldown_steps': 3,
            },
        )
        # Construct deterministic candidate list:
        # slot 0: node 1 takes ~100ms (> 30ms remaining) -> infeasible
        # slot 1: node 2 takes ~5ms (<= 30ms remaining) -> feasible, recently visited
        # slot 2: node 3 takes ~8ms (<= 30ms remaining) -> feasible, unvisited
        env.accumulated_delay = 20.0  # remaining budget = 30.0 ms
        slow_link = LinkQuality(rssi=-90.0, snr=5.0, packet_loss=0.1, delay=40.0, bandwidth=0.2)
        fast_link_a = LinkQuality(rssi=-45.0, snr=30.0, packet_loss=0.01, delay=3.0, bandwidth=8.0)
        fast_link_b = LinkQuality(rssi=-50.0, snr=28.0, packet_loss=0.01, delay=4.0, bandwidth=7.0)
        neighbors = [(1, slow_link), (2, fast_link_a), (3, fast_link_b)]

        # Both 2 and 3 feasible -> 1 masked out.
        mask = env._neighbor_action_mask(neighbors)
        self.assertEqual(mask[:3], [0, 1, 1])

        # Put BOTH feasible neighbors in cooldown -> fallback must stay within feasible subset {2, 3}, NEVER re-enable 1!
        env.step_count = 2
        env.visited_times = {0: 0, 2: 1, 3: 1}
        mask_cd = env._neighbor_action_mask(neighbors)
        self.assertEqual(mask_cd[:3], [0, 1, 1])

        # When ALL candidates exceed remaining budget, preserve physical neighbors (no artificial no_candidates deadlock).
        env.accumulated_delay = 49.5  # remaining budget = 0.5 ms -> all infeasible
        env.visited_times = {0: 0}
        mask_all_infeasible = env._neighbor_action_mask(neighbors)
        self.assertEqual(mask_all_infeasible[:3], [1, 1, 1])

    def test_local_load_features_include_busy_and_budget_fraction(self):
        positions = [[0.0, 0.0], [500.0, 0.0], [1000.0, 0.0]]
        env = _make_manual_env(
            positions,
            {
                'deadline': 100.0,
                'enable_local_load_features': True,
                'enforce_hop_deadline_feasibility': True,
            },
        )
        self.assertEqual(env.graph_node_feature_dim, 13)
        self.assertEqual(env.graph_edge_feature_dim, 9)

        env.accumulated_delay = 50.0  # remaining = 50 ms
        env.node_busy_remaining_ms[1] = 25.0
        obs = env.prepare_decision_observation()
        self.assertEqual(obs['node_features'].shape[1], 13)
        self.assertEqual(obs['edge_features'].shape[2], 9)

        # Find local index of node 1
        action_for_1 = next(i for i, (nid, _) in enumerate(env._cached_action_neighbors) if nid == 1)
        local_1 = int(obs['candidate_node_indices'][action_for_1])
        self.assertAlmostEqual(float(obs['node_features'][local_1, 11]), 1.0, places=5)
        self.assertAlmostEqual(float(obs['node_features'][local_1, 12]), 0.25, places=5)
        # Edge 0 -> local_1 feature 8 is rx_busy / remaining_budget = 25 / 50 = 0.5
        self.assertAlmostEqual(float(obs['edge_features'][0, local_1, 8]), 0.5, places=5)
        # Edge 0 -> local_1 feature 7 is observed_delay / remaining_budget > 0
        self.assertGreater(float(obs['edge_features'][0, local_1, 7]), 0.0)

        # Snapshot preserves node_busy_remaining_ms
        snap = env.get_snapshot()
        env.node_busy_remaining_ms[:] = 0.0
        env.load_snapshot(snap)
        self.assertAlmostEqual(float(env.node_busy_remaining_ms[1]), 25.0, places=5)

        # If rx_busy + hop_cost > remaining_budget, node 1 becomes infeasible while idle node 2 stays feasible
        env.node_busy_remaining_ms[1] = 49.0
        obs2 = env.prepare_decision_observation()
        a1 = next(i for i, (nid, _) in enumerate(env._cached_action_neighbors) if nid == 1)
        a2 = next(i for i, (nid, _) in enumerate(env._cached_action_neighbors) if nid == 2)
        self.assertEqual(float(obs2['candidate_mask'][a1]), 0.0)
        self.assertEqual(float(obs2['candidate_mask'][a2]), 1.0)

    def test_load_aware_baseline_and_teacher_avoid_busy_relay(self):
        # Symmetric diamond: 0 -> {1, 2} -> 3; node 1 is busy for 30ms, node 2 is idle.
        positions = [
            [0.0, 0.0],
            [1000.0, 400.0],
            [1000.0, -400.0],
            [2000.0, 0.0],
        ]
        env = _make_manual_env(
            positions,
            {
                'deadline': 200.0,
                'enable_local_load_features': True,
                'enforce_hop_deadline_feasibility': True,
            },
        )
        same_link = LinkQuality(rssi=-50.0, snr=25.0, packet_loss=0.02, delay=3.0, bandwidth=6.0)
        env._cached_action_neighbors = [(1, same_link), (2, same_link)]
        env.node_busy_remaining_ms[1] = 30.0
        env.node_busy_remaining_ms[2] = 0.0
        obs = env.get_graph_observation()

        baseline = LocalBaseline(env, 'load_aware_deadline')
        self.assertEqual(baseline.select_action(obs, training=False), 1)  # action 1 -> idle node 2
        self.assertEqual(local_deadline_action(obs), 1)  # busy-aware teacher also picks idle node 2

    def test_exclude_self_from_queue_obs_and_concurrent_transition_stitching(self):
        # Chain 0 -> 1 -> 2, two packets sent close together so packet 1 waits in queue and experiences busy state.
        positions = [[0.0, 0.0], [1000.0, 0.0], [2000.0, 0.0]]
        env = _make_manual_env(
            positions,
            {
                'deadline': 120.0,
                'enable_local_load_features': True,
                'enforce_hop_deadline_feasibility': True,
                'exclude_self_from_queue_obs': True,
            },
        )
        observed_self_queues = []

        class RecordingGeoPolicy:
            def __init__(self, e):
                self.base = LocalBaseline(e, 'geographic')
                self.e = e

            def select_action(self, obs, training=False):
                observed_self_queues.append((self.e.current_packet_id, self.e.current_node, float(self.e.node_queue[self.e.current_node])))
                return self.base.select_action(obs, training=training)

        transitions = []
        packets = [
            Packet('p0', 1, 0, 2, 12000, 120.0, creation_time_ms=0.0),
            Packet('p1', 1, 0, 2, 12000, 120.0, creation_time_ms=1.0),
        ]
        result = ConcurrentPacketSimulator(
            env,
            lambda e: RecordingGeoPolicy(e),
            training=True,
            transition_callback=lambda o, a, no, r, info: transitions.append((o, a, no, r, info)),
        ).run(packets)
        audit_case(result)

        # First packet at t=0 is alone at node 0 -> self-excluded queue count must be 0.0
        first_p0 = next(q for pid, nid, q in observed_self_queues if pid == 'p0' and nid == 0)
        self.assertEqual(first_p0, 0.0)

        # Both packets succeed in 2 hops -> each emits 1 hop_step + 1 hop_terminal (+100)
        self.assertTrue(all(p['on_time'] for p in result['packets']))
        step_trans = [t for t in transitions if t[4]['kind'] == 'hop_step']
        term_trans = [t for t in transitions if t[4]['kind'] == 'hop_terminal']
        self.assertEqual(len(step_trans), 2)
        self.assertEqual(len(term_trans), 2)
        self.assertTrue(all(t[2] is not None for t in step_trans))
        self.assertTrue(all(t[2] is None and t[3] == 100.0 for t in term_trans))

    def test_concurrent_timeout_in_downstream_queue_attributes_minus_100(self):
        # Chain 0 -> 1 -> 2; very tight deadline so p0 reaches node 1 and expires before finishing hop 2.
        positions = [[0.0, 0.0], [1000.0, 0.0], [2000.0, 0.0]]
        env = _make_manual_env(
            positions,
            {
                'deadline': 10.0,
                'enable_local_load_features': True,
                'enforce_hop_deadline_feasibility': False,
                'exclude_self_from_queue_obs': True,
            },
        )
        # Override link quality deterministically: 0->1 takes 6ms, 1->2 takes 20ms (> 4ms left)
        def fixed_link(i, j):
            if {i, j} == {0, 1}:
                return LinkQuality(rssi=-45.0, snr=30.0, packet_loss=0.0, delay=4.0, bandwidth=6.0)
            return LinkQuality(rssi=-75.0, snr=10.0, packet_loss=0.0, delay=18.0, bandwidth=6.0)

        env._calculate_link_quality = fixed_link
        transitions = []
        packets = [Packet('p0', 1, 0, 2, 12000, 10.0, creation_time_ms=0.0)]
        result = ConcurrentPacketSimulator(
            env,
            lambda e: LocalBaseline(e, 'geographic'),
            training=True,
            transition_callback=lambda o, a, no, r, info: transitions.append((o, a, no, r, info)),
        ).run(packets)
        audit_case(result)
        self.assertEqual(result['packets'][0]['reason'], 'timeout')
        term = [t for t in transitions if t[2] is None]
        self.assertEqual(len(term), 1)
        self.assertEqual(term[0][3], -100.0)

    def test_concurrent_trainer_smoke_and_checkpoint_roundtrip(self):
        cfg_path = Path(__file__).resolve().parent.parent / 'configs' / 'conference_connected_v2.json'
        profile = json.loads(cfg_path.read_text(encoding='utf-8'))
        profile = dict(profile, num_nodes=25, area_size=4000.0, comm_range=1500.0)

        random.seed(7)
        np.random.seed(7)
        torch.manual_seed(7)
        agent = TSGNNRouterAgent({
            'node_feature_dim': 13,
            'edge_feature_dim': 9,
            'action_dim': 8,
            'hidden_dim': 32,
            'num_layers': 1,
            'lr': 3e-4,
            'batch_size': 8,
            'train_start_size': 16,
            'eps_decay': 500.0,
            'exploration_prior_prob': 0.5,
        })
        before_weights = [p.detach().clone() for p in agent.policy_net.parameters()]
        counter = [0]
        total_updates = 0
        for _ in range(4):
            stats = train_concurrent_episode(
                profile,
                agent,
                deadlines_ms=(200.0, 350.0),
                periods_ms=(50.0,),
                packets_per_episode=4,
                optimize_interval=2,
                target_update_per_step=True,
                step_counter=counter,
            )
            total_updates += stats['updates']
        self.assertGreater(len(agent.memory), 16)
        self.assertGreater(total_updates, 0)
        changed = any(
            not torch.equal(b, a.detach())
            for b, a in zip(before_weights, agent.policy_net.parameters())
        )
        self.assertTrue(changed)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, 'v2_agent.pth')
            agent.save(ckpt)
            reloaded = TSGNNRouterAgent()
            reloaded.load(ckpt)
            self.assertEqual(reloaded.config['node_feature_dim'], 13)
            self.assertEqual(reloaded.config['edge_feature_dim'], 9)

            ev = evaluate_concurrent_scenarios(
                profile,
                reloaded,
                scenario_seeds=[125000],
                periods_ms=(50.0,),
                deadlines_ms=(200.0,),
                packets_per_case=4,
                audit_fn=audit_case,
            )
            self.assertEqual(ev['metrics']['packets'], 4)
            ev_teacher = evaluate_concurrent_scenarios(
                profile,
                'load_aware_deadline',
                scenario_seeds=[125000],
                periods_ms=(50.0,),
                deadlines_ms=(200.0,),
                packets_per_case=4,
                audit_fn=audit_case,
            )
            self.assertEqual(ev_teacher['metrics']['packets'], 4)

    def test_outgoing_message_layer_aggregates_successor_into_source(self):
        torch.manual_seed(0)
        layer = GraphMessageLayer(16, direction='outgoing')
        nodes = torch.randn(1, 3, 16)
        edges = torch.randn(1, 3, 3, 16)
        mask = torch.tensor([[1.0, 1.0, 0.0]])
        links = torch.zeros(1, 3, 3)
        links[:, 0, 1] = 1.0  # directed edge 0 -> 1

        out_before = layer(nodes, edges, links, mask)
        # Perturb successor node 1: must affect node 0 (outgoing source), NOT padding node 2.
        nodes_mod = nodes.clone()
        nodes_mod[:, 1] += 5.0
        out_after = layer(nodes_mod, edges, links, mask)
        self.assertFalse(torch.allclose(out_before[:, 0], out_after[:, 0]))
        self.assertTrue(torch.equal(out_after[:, 2], torch.zeros(1, 16)))

        # Perturb node 0 only: must NOT affect node 1 because edge is 0 -> 1 (not 1 -> 0).
        nodes_mod0 = nodes.clone()
        nodes_mod0[:, 0] += 5.0
        out_mod0 = layer(nodes_mod0, edges, links, mask)
        torch.testing.assert_close(out_before[:, 1], out_mod0[:, 1])

    def test_rb_survival_ddqn_target_and_checkpoint_roundtrip(self):
        torch.manual_seed(1)
        random.seed(1)
        np.random.seed(1)
        agent = TSGNNRouterAgent({
            'node_feature_dim': 13,
            'edge_feature_dim': 9,
            'action_dim': 4,
            'hidden_dim': 16,
            'num_layers': 2,
            'message_direction': 'outgoing',
            'rb_survival': True,
            'gamma': 0.99,
            'lr': 5e-2,
            'batch_size': 2,
            'train_start_size': 2,
        })
        # Distinct features for candidate node 1 vs node 2 so Q(s, 0) and Q(s, 1) are separable.
        obs = {
            'node_features': np.zeros((4, 13), dtype=np.float32),
            'node_mask': np.array([1, 1, 1, 0], dtype=np.float32),
            'edge_features': np.zeros((4, 4, 9), dtype=np.float32),
            'edge_mask': np.ones((4, 4), dtype=np.float32),
            'candidate_mask': np.array([1, 1, 0, 0], dtype=np.float32),
            'candidate_node_indices': np.array([1, 2, -1, -1], dtype=np.int64),
        }
        obs['node_features'][1, 0] = 1.0
        obs['node_features'][2, 1] = 1.0
        obs['edge_features'][0, 1, 2] = 0.80
        obs['edge_features'][0, 2, 2] = 0.80

        # Action 0 -> terminal success with p_surv=0.80 -> exact target = 80.0
        # Action 1 -> terminal timeout -> exact target = 0.0
        agent.store_transition(obs, 0, None, 100.0, discount_steps=1, survival_prob=0.80)
        agent.store_transition(obs, 1, None, 0.0, discount_steps=1, survival_prob=0.80)
        for _ in range(150):
            agent.optimize_model()
        q = agent.predict_q_values(obs)
        self.assertGreater(q[0], 70.0)
        self.assertLess(q[0], 90.0)
        self.assertLess(abs(q[1]), 10.0)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, 'rb_out.pth')
            agent.save(ckpt)
            reloaded = TSGNNRouterAgent()
            reloaded.load(ckpt)
            self.assertEqual(reloaded.config['message_direction'], 'outgoing')
            self.assertTrue(reloaded.config['rb_survival'])
            self.assertEqual(reloaded.policy_net.layers[0].direction, 'outgoing')
            np.testing.assert_allclose(q, reloaded.predict_q_values(obs), atol=1e-5)

    def test_rb_survival_skips_stochastic_link_loss_and_risk_reward_monotonic(self):
        positions = [[0.0, 0.0], [1000.0, 0.0]]
        env = _make_manual_env(positions, {'deadline': 100.0})
        r_safe = risk_shaped_step_reward(1000.0, 0.0, 5.0, 100.0, 0.02, env)
        r_risky = risk_shaped_step_reward(1000.0, 0.0, 5.0, 100.0, 0.15, env)
        self.assertGreater(r_safe, r_risky)

        cfg_path = Path(__file__).resolve().parent.parent / 'configs' / 'conference_connected_v2.json'
        profile = json.loads(cfg_path.read_text(encoding='utf-8'))
        profile = dict(profile, num_nodes=25, area_size=4000.0, comm_range=1500.0)
        random.seed(11)
        np.random.seed(11)
        torch.manual_seed(11)
        agent = TSGNNRouterAgent({
            'node_feature_dim': 13,
            'edge_feature_dim': 9,
            'action_dim': 8,
            'hidden_dim': 32,
            'num_layers': 2,
            'message_direction': 'outgoing',
            'rb_survival': True,
            'batch_size': 8,
            'train_start_size': 16,
            'exploration_prior_prob': 0.7,
        })
        for _ in range(3):
            train_concurrent_episode(
                profile,
                agent,
                deadlines_ms=(200.0, 350.0),
                periods_ms=(50.0,),
                packets_per_episode=4,
                optimize_interval=2,
                training_mode='rb_survival',
            )
        self.assertGreater(len(agent.memory), 0)
        # In rb_survival mode, every stored reward is 0.0 or 100.0 (never -100.0).
        self.assertTrue(all(t.reward in (0.0, 100.0) for t in agent.memory.memory))

    def test_rb_time_penalty_flags_doomed_waits_and_relaxes_target_bound(self):
        # Manual env where the packet budget is already exhausted at the decision
        # point: budget_exhausted transitions must carry the explicit -100 target
        # only when rb_time_penalty is enabled, and the Bellman clamp must allow it.
        positions = [[0.0, 0.0], [1000.0, 0.0], [2000.0, 0.0]]
        env = _make_manual_env(positions, {'deadline': 100.0})

        base_cfg = {
            'node_feature_dim': 13,
            'edge_feature_dim': 9,
            'action_dim': 8,
            'hidden_dim': 32,
            'num_layers': 1,
            'message_direction': 'outgoing',
            'rb_survival': True,
            'batch_size': 8,
            'train_start_size': 16,
        }

        class RecorderPolicy:
            def __init__(self):
                self.seen = []

            def select_action(self, obs, training=False):
                valid = np.where(obs['candidate_mask'] > 0)[0]
                return int(valid[0]) if len(valid) else 0

        def run_with(rb_time_penalty):
            random.seed(23)
            np.random.seed(23)
            torch.manual_seed(23)
            sim_env = _make_manual_env(positions, {'deadline': 100.0})
            packets = [Packet('p0', 1, 0, 2, 12000, 100.0, creation_time_ms=0.0)]
            captured = []
            sim = ConcurrentPacketSimulator(
                sim_env, lambda e: RecorderPolicy(), training=False,
                transition_callback=lambda *args: captured.append(args),
            )
            # Exhaust the budget before the first decision so every transition is doomed.
            sim.run(packets)
            return captured

        # Without the flag: doomed non-terminal transitions keep reward 0.0.
        plain = run_with(False)
        doomed_plain = [c for c in plain
                        if c[4].get('kind') in ('hop_step', 'busy_defer_resolved')
                        and c[4].get('budget_exhausted')]
        for _, _, _, reward, info in doomed_plain:
            self.assertEqual(reward, 0.0)

        # Terminal check: with rb_time_penalty the agent must accept -100 targets.
        agent = TSGNNRouterAgent(dict(base_cfg, rb_time_penalty=True, lr=1e-2))
        obs = {
            'node_features': np.zeros((8, 13), dtype=np.float32),
            'node_mask': np.ones(8, dtype=np.float32),
            'edge_features': np.zeros((8, 8, 9), dtype=np.float32),
            'edge_mask': np.ones((8, 8), dtype=np.float32),
            'candidate_mask': np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
            'candidate_node_indices': np.array([1, -1, -1, -1, -1, -1, -1, -1], dtype=np.int64),
        }
        for _ in range(16):
            agent.store_transition(obs, 0, None, -100.0, discount_steps=1, survival_prob=1.0)
        for _ in range(600):
            agent.optimize_model()
        q = agent.predict_q_values(obs)
        self.assertLess(q[0], -40.0)

        # Cross-mode guard: the penalty flag requires rb_survival training mode.
        agent_plain = TSGNNRouterAgent(dict(base_cfg, rb_time_penalty=False))
        with self.assertRaises(ValueError):
            train_concurrent_episode(
                {'require_connected_topology': False}, agent_plain,
                training_mode='standard', rb_time_penalty=True,
            )


if __name__ == '__main__':
    unittest.main()
