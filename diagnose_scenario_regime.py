"""Inspect scenario feasibility before choosing a paper regime; no policy selection.

Full-graph calculations are static diagnostic references, not implementable
local-routing baselines or dynamic feasibility guarantees. No connectivity
rejection, packet losses, queues or learned-policy wins enter regime selection.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import uuid

import networkx as nx
import numpy as np

from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv

ROOT = Path(__file__).resolve().parent
REGIMES = {
    'historical_sparse': (40, 10000., 2000.),
    'more_nodes': (60, 10000., 2000.),
    'compact_2km': (40, 6000., 2000.),
    'compact_1p5km': (40, 6000., 1500.),
    'small_team': (30, 4000., 1200.),
}


def quantiles(values):
    return None if not values else np.quantile(values, [.1, .5, .9]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenarios', type=int, default=24)
    parser.add_argument('--seed-base', type=int, default=115000)
    args = parser.parse_args()
    if not 1 <= args.scenarios <= 100 or args.seed_base < 100000 or args.seed_base+args.scenarios > 200000:
        parser.error('Development seeds only; 1..100 scenarios')
    profile = json.loads((ROOT/'configs/research_v4.json').read_text(encoding='utf-8'))
    output = ROOT/'runs/scenario_regime_v1'/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid.uuid4().hex[:10])
    output.mkdir(parents=True)
    rows, summary = [], []
    for name, (count, area, radius) in REGIMES.items():
        config = dict(profile, num_nodes=count, area_size=area, comm_range=radius,
                      require_connected_topology=False, enable_connected_topology_fallback=False,
                      enable_queue_dynamics=False, explicit_queue_events=True)
        group = []
        for seed in range(args.seed_base, args.seed_base+args.scenarios):
            random.seed(seed)
            np.random.seed(seed)
            env = EnhancedRoutingEnv(config)
            env.reset()
            graph = nx.from_numpy_array(env._connectivity_mask)
            for u, v in graph.edges:
                q = env._estimate_link_quality_deterministic(u, v)
                graph[u][v].update(delay=q.delay+env._transmission_delay_ms(q, 12000),
                                   risk=-np.log(max(1-q.packet_loss, 1e-9)))
            reachable = nx.has_path(graph, env.source, env.destination)
            row = dict(regime=name, seed=seed, config=config, reachable=reachable,
                       mean_degree=float(np.mean([d for _, d in graph.degree()])),
                       endpoint_separation_m=env._get_distance(env.source, env.destination),
                       max_single_packet_motion_m=float(max(env.config['node_speed_range']))*.350)
            if reachable:
                fast = nx.shortest_path(graph, env.source, env.destination, weight='delay')
                safe = nx.shortest_path(graph, env.source, env.destination, weight='risk')
                def metrics(path):
                    return dict(hops=len(path)-1, delay_ms=sum(graph[u][v]['delay'] for u, v in zip(path, path[1:])),
                                survival=float(np.exp(-sum(graph[u][v]['risk'] for u, v in zip(path, path[1:])))))
                disjoint = list(nx.node_disjoint_paths(graph, env.source, env.destination, cutoff=2))
                row.update(shortest_hops=nx.shortest_path_length(graph, env.source, env.destination),
                           fastest=metrics(fast), safest=metrics(safe), two_node_disjoint_paths=len(disjoint)>=2,
                           distinct_fast_and_safe=fast != safe)
            group.append(row)
        rows.extend(group)
        connected = [r for r in group if r['reachable']]
        item = dict(regime=name, scenarios=len(group), reachable_rate=len(connected)/len(group),
                    mean_degree=float(np.mean([r['mean_degree'] for r in group])),
                    fastest_delay_p10_p50_p90_ms=quantiles([r['fastest']['delay_ms'] for r in connected]),
                    shortest_hops_p10_p50_p90=quantiles([r['shortest_hops'] for r in connected]),
                    fastest_survival_p10_p50_p90=quantiles([r['fastest']['survival'] for r in connected]),
                    two_node_disjoint_rate_all=sum(r.get('two_node_disjoint_paths', False) for r in group)/len(group),
                    different_fast_safe_rate_connected=None if not connected else float(np.mean([r['distinct_fast_and_safe'] for r in connected])),
                    static_delay_feasible_rate_all={str(d): sum(r['reachable'] and r['fastest']['delay_ms'] <= d for r in group)/len(group) for d in (50, 100, 200, 350)})
        summary.append(item)
        print(json.dumps(item), flush=True)
    hashes = {f: hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in
              ('diagnose_scenario_regime.py', 'stage1_routing/enhanced_routing_env.py', 'configs/research_v4.json')}
    (output/'report.json').write_text(json.dumps(dict(summary=summary, scenarios=rows,
        source_sha256=hashes, validation_only=True, policy_outcomes_used=False,
        note='Static full-graph diagnostics; no queue or mobility feasibility guarantee'), indent=2), encoding='utf-8')
    print('COMPLETE:', output)


if __name__ == '__main__':
    main()
