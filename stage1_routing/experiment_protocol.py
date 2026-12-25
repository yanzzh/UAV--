"""Paired initial scenarios and explicit metrics for stage-1 experiments."""
import random

import networkx as nx
import numpy as np

from common.packet import Packet
from stage1_routing.packet_route_simulator import PacketRouteSimulator
from stage1_routing.budget_policies import choose_budget_action


SPLIT_RANGES = {'train': (0, 100000), 'validation': (100000, 200000),
                'test': (200000, 300000)}


def selection_key(metrics):
    """Reward-independent checkpoint selection, shared by training entries."""
    return (metrics['on_time_rate'], metrics['success_rate'],
            -metrics['avg_delay'], -metrics['avg_hops'])


class LocalBaseline:
    """Baselines share the model's candidate list and recent-visit mask."""
    def __init__(self, env, method):
        self.env, self.method = env, method
        self.last_decision = None

    def select_action(self, obs, training=False):
        self.last_decision = None
        valid = np.flatnonzero(obs['candidate_mask'])
        if not len(valid):
            return 0
        neighbors = self.env._cached_action_neighbors
        if self.method in ('speed_max', 'deadline_speed', 'twohop_budget', 'load_aware_deadline'):
            self.last_decision = {}
            return choose_budget_action(self.env, obs, self.method, self.last_decision)
        if self.method == 'random':
            return int(random.choice(valid.tolist()))
        if self.method == 'link_quality':
            return int(max(valid, key=lambda a: neighbors[a][1].get_score()))
        if self.method == 'min_delay':
            return int(min(valid, key=lambda a: neighbors[a][1].delay + self.env._transmission_delay_ms(neighbors[a][1])))
        if self.method == 'geographic':
            return int(min(valid, key=lambda a: self.env._get_distance(neighbors[a][0], self.env.destination)))
        if self.method == 'deadline_risk':
            costs = {int(a): neighbors[a][1].delay + self.env._transmission_delay_ms(neighbors[a][1]) for a in valid}
            per_hop = float(np.median(list(costs.values())))
            budget = max(self.env.deadline - self.env.accumulated_delay, 1e-6)
            predictions, risks = {}, {}
            for a in valid:
                node, link = neighbors[a]
                hops = np.ceil(self.env._get_distance(node, self.env.destination) / max(.65 * self.env.comm_range, 1e-6))
                predictions[int(a)] = costs[int(a)] + hops * per_hop
                risks[int(a)] = -np.log(max(1. - link.packet_loss, 1e-6)) * (hops + 1.)
            feasible = [int(a) for a in valid if predictions[int(a)] <= budget]
            if feasible:
                return min(feasible, key=lambda a: (risks[a] + .05 * predictions[a] / budget, predictions[a], a))
            return int(min(valid, key=lambda a: (predictions[int(a)], int(a))))
        raise ValueError(self.method)


def evaluate_paired(env, agent, count=50, split='validation', connected=False):
    """Share snapshots/RNG at episode start, not route-dependent future events.

    Connected is a conditional diagnostic. The main evaluation keeps all
    random topologies, including disconnected source/destination pairs.
    """
    low, high = SPLIT_RANGES[split]
    if not 1 <= count <= high - low:
        raise ValueError('Invalid scenario count')
    env.config['require_connected_topology'] = connected
    env.config['enable_connected_topology_fallback'] = False
    env.require_connected_topology = connected
    env.enable_connected_topology_fallback = False
    methods = {'ts_gnn_ddqn': agent}
    methods.update({name: LocalBaseline(env, name)
                    for name in ('random', 'geographic', 'link_quality')})
    rows = {name: [] for name in methods}
    for seed in range(low, low + count):
        random.seed(seed)
        np.random.seed(seed)
        env.reset()
        snapshot = env.get_snapshot()
        graph = nx.from_numpy_array(env._connectivity_mask)
        reachable = bool(nx.has_path(graph, env.source, env.destination))
        min_hops = nx.shortest_path_length(graph, env.source, env.destination) if reachable else None
        positions = env.node_positions.tolist()
        for name, policy in methods.items():
            env.load_snapshot(snapshot)
            packet = Packet(f'scenario-{seed}', seed, env.source, env.destination,
                            env.default_packet_size_bits, env.deadline)
            result = PacketRouteSimulator(env, policy).route_packet(packet)
            rows[name].append(dict(seed=seed, initially_reachable=reachable,
                                   initial_min_hops=min_hops, initial_positions=positions,
                                   **result.to_dict()))
    return {name: dict(summary=summarize(items), episodes=items) for name, items in rows.items()}


def summarize(rows):
    delivered = [r for r in rows if r['on_time']]
    counts = {}
    for row in rows:
        counts[row['reason']] = counts.get(row['reason'], 0) + 1
    return dict(count=len(rows), success_rate=float(np.mean([r['success'] for r in rows])),
                on_time_rate=float(np.mean([r['on_time'] for r in rows])),
                initially_reachable_rate=float(np.mean([r['initially_reachable'] for r in rows])),
                delivered_on_time_delay_ms=float(np.mean([r['total_delay_ms'] for r in delivered])) if delivered else None,
                attempt_delay_ms=float(np.mean([r['total_delay_ms'] for r in rows])),
                avg_hops=float(np.mean([r['hop_count'] for r in rows])), reason_counts=counts)
