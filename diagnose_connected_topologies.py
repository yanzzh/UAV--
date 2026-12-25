"""Connected-conditioned topology comparison with density as the only variable."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import shutil
import uuid

import networkx as nx
import numpy as np

from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv
from stage1_routing.topology_diagnostics import path_structure

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenarios', type=int, default=100)
    parser.add_argument('--seed-base', type=int, default=116000)
    parser.add_argument('--max-attempts', type=int, default=100)
    args = parser.parse_args()
    if not 1 <= args.scenarios <= 500 or not 100000 <= args.seed_base < args.seed_base+args.scenarios <= 200000 or not 1 <= args.max_attempts <= 300:
        parser.error('Use development seeds, 1..500 scenarios and 1..300 attempts')
    profile = json.loads((ROOT/'configs/research_v4.json').read_text(encoding='utf-8'))
    output = ROOT/'runs/connected_structure_v1'/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid.uuid4().hex[:10])
    output.mkdir(parents=True)
    hashes = {}
    for file in ('diagnose_connected_topologies.py', 'stage1_routing/topology_diagnostics.py',
                 'stage1_routing/enhanced_routing_env.py', 'configs/research_v4.json'):
        target = output/'source_snapshot'/file
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/file, target)
        hashes[file] = hashlib.sha256(target.read_bytes()).hexdigest()
    manifest = dict(scenarios_per_density=args.scenarios, seed_base=args.seed_base,
                    max_attempts=args.max_attempts, node_counts=[40, 50, 60, 80],
                    area_size_m=10000, comm_range_m=2000, source_sha256=hashes,
                    condition='initial source-destination connectivity only',
                    fallback=False, policy_outcomes_used=False, validation_only=True,
                    candidate_definition='simple paths with hops <= shortest_hops+2; capped at 50, truncation explicit')
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    rows, summaries = [], []
    print('OUTPUT:', output, flush=True)
    for count in manifest['node_counts']:
        config = dict(profile, num_nodes=count, require_connected_topology=True,
                      max_topology_init_attempts=args.max_attempts, enable_connected_topology_fallback=False,
                      enable_queue_dynamics=False, explicit_queue_events=True)
        group = []
        for seed in range(args.seed_base, args.seed_base+args.scenarios):
            random.seed(seed)
            np.random.seed(seed)
            env = EnhancedRoutingEnv(config)
            env.reset()
            graph = nx.from_numpy_array(env._connectivity_mask)
            row = dict(seed=seed, num_nodes=count, attempts=int(env.last_topology_init_info['attempts']),
                       accepted=nx.has_path(graph, env.source, env.destination))
            if row['accepted']:
                row.update(path_structure(graph, env.source, env.destination))
                # Archive accepted physical topology, not just graph metrics.
                row.update(source=int(env.source), destination=int(env.destination),
                           positions=env.node_positions.tolist(), velocities=env.node_velocities.tolist(),
                           edges=[[int(u), int(v)] for u, v in graph.edges],
                           mean_degree=float(np.mean([d for _, d in graph.degree()])))
            group.append(row)
        rows.extend(group)
        accepted = [r for r in group if r['accepted']]
        def mean(values):
            return None if not values else float(np.mean(values))
        def quant(field):
            return None if not accepted else np.quantile([r[field] for r in accepted], [.1, .5, .9]).tolist()
        summary = dict(num_nodes=count, requested=len(group), accepted=len(accepted),
            exhausted=sum(not r['accepted'] for r in group), mean_attempts=mean([r['attempts'] for r in group]),
            max_attempts_observed=max(r['attempts'] for r in group),
            mean_degree_connected=mean([r['mean_degree'] for r in accepted]),
            shortest_hops_p10_p50_p90=quant('shortest_hops'),
            node_disjoint_p10_p50_p90=quant('node_disjoint_paths'),
            two_node_disjoint_rate_connected=mean([r['node_disjoint_paths']>=2 for r in accepted]),
            mandatory_relay_rate_connected=mean([bool(r['mandatory_relay_nodes']) for r in accepted]),
            mean_mandatory_relays_connected=mean([len(r['mandatory_relay_nodes']) for r in accepted]),
            mandatory_edge_rate_connected=mean([bool(r['mandatory_edges']) for r in accepted]),
            candidate_count_capped_p10_p50_p90=quant('bounded_candidate_count'),
            candidate_count_truncated_rate=mean([r['candidate_count_truncated'] for r in accepted]))
        summaries.append(summary)
        (output/'report.json').write_text(json.dumps(dict(manifest=manifest, configs={str(n):dict(config, num_nodes=n) for n in manifest['node_counts']},
             summary=summaries, scenarios=rows), indent=2), encoding='utf-8')
        print(json.dumps(summary), flush=True)
    print('COMPLETE:', output, flush=True)


if __name__ == '__main__':
    main()
