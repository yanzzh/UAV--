"""Join exact replay diagnostics with explicitly static feasibility references."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import networkx as nx
import numpy as np

from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv

ROOT = Path(__file__).resolve().parent


def reference_graph(positions, radius):
    distance = np.linalg.norm(positions[:,None,:]-positions[None,:,:],axis=-1)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(positions)))
    for u,v in zip(*np.where(np.triu((distance<=radius),1))):
        d = float(distance[u,v])
        loss = .1*(d/radius)**2
        optimistic_bw = max(10*(1-d/radius)*(1-loss),1e-6)
        nominal_bw = max(10*(1-d/radius)*(1-loss-.025),1e-6)
        graph.add_edge(int(u),int(v),optimistic=1+d/300000+12/optimistic_bw,
                       nominal=3+d/300000+12/nominal_bw)
    return graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('full',type=Path)
    parser.add_argument('subset',type=Path)
    args = parser.parse_args()
    full = json.loads((args.full/'report.json').read_text(encoding='utf-8'))
    subset = json.loads((args.subset/'report.json').read_text(encoding='utf-8'))
    diagnostic_manifest = json.loads((args.full/'manifest.json').read_text(encoding='utf-8'))
    reference_dir = ROOT/diagnostic_manifest['reference']
    manifest = json.loads((reference_dir/'manifest.json').read_text(encoding='utf-8'))
    profile = manifest['profile']
    initial = {}
    static = []
    for seed in sorted({c['seed'] for c in full['cases']}):
        random.seed(seed)
        np.random.seed(seed)
        env = EnhancedRoutingEnv(profile)
        env.reset()
        initial[seed] = (env.node_positions.copy(),env.node_velocities.copy(),env.destination)
        graph = reference_graph(env.node_positions,env.comm_range)
        static.append(dict(seed=seed,
            optimistic_ms=nx.shortest_path_length(graph,env.source,env.destination,weight='optimistic'),
            nominal_ms=nx.shortest_path_length(graph,env.source,env.destination,weight='nominal')))
    augmented = []
    for base in full['summary']:
        cases = [c for c in full['cases'] if c['method']==base['method']]
        services = [s for c in cases for s in c['services']]
        duration = [s['end_ms']-s['start_ms'] for s in services]
        waiting = {k:v/base['packets'] for k,v in base['wait_breakdown_total_ms'].items()}
        augmented.append(dict(**base,actual_service_mean_ms=float(np.mean(duration)),
            actual_service_p50_p90_ms=np.quantile(duration,[.5,.9]).tolist(),
            truncated_services=sum(s['failure_details']['truncated'] for s in services),
            wait_breakdown_per_packet_ms=waiting,
            mean_progress_m=float(np.mean([s['decision']['selected_progress_m'] for s in services]))))
    examples = []
    for case in subset['cases']:
        for service in case['services']:
            d = service['decision']
            if not d['selected_infeasible_with_feasible_alternative']:
                continue
            pos,velocity,destination = initial[case['seed']]
            phase = np.mod(pos+velocity*(d['time_ms']/1000),2*profile['area_size'])
            positions = np.minimum(phase,2*profile['area_size']-phase)
            graph = reference_graph(positions,profile['comm_range'])
            optimistic = nx.shortest_path_length(graph,d['node'],destination,weight='optimistic')
            nominal = nx.shortest_path_length(graph,d['node'],destination,weight='nominal')
            tail = graph.copy()
            tail.remove_node(d['node'])
            distances = nx.single_source_dijkstra_path_length(tail,destination,weight='optimistic')
            alternatives = [dict(**a,optimistic_total_ms=a['service_ms']+distances.get(a['node'],float('inf')))
                            for a in d['action_details'] if a['time_feasible']]
            selected = next(a for a in d['action_details'] if a['node']==d['selected'])
            examples.append(dict(seed=case['seed'],period_ms=case['period_ms'],deadline_ms=case['deadline_ms'],
                method=case['method'],packet_id=service['packet_id'],node=d['node'],time_ms=d['time_ms'],
                remaining_ms=d['remaining_ms'],selected=selected,alternatives=alternatives,
                static_optimistic_remaining_ms=optimistic,static_nominal_remaining_ms=nominal,
                alternative_fits_static_optimistic_tail=any(a['optimistic_total_ms']<=d['remaining_ms'] for a in alternatives)))
    # JSON null instead of Infinity for disconnected diagnostic continuations.
    for example in examples:
        for alternative in example['alternatives']:
            if not np.isfinite(alternative['optimistic_total_ms']):
                alternative['optimistic_total_ms'] = None
    result = dict(methods=augmented,initial_static_feasibility=static, targeted_examples=examples,
        targeted_counts={m:dict(infeasible_with_alternative=sum(e['method']==m for e in examples),
            alternative_fits_optimistic_tail=sum(e['method']==m and e['alternative_fits_static_optimistic_tail'] for e in examples))
            for m in sorted({c['method'] for c in subset['cases']})},
        limitation='Global static no-queue/no-loss feasibility references are diagnostic only; not a guarantee under mobility, queues, loss or future masks.',
        inputs_sha256={str(p):hashlib.sha256((p/'report.json').read_bytes()).hexdigest() for p in (args.full,args.subset)})
    (args.full/'failure_evidence.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print('STATIC:',json.dumps(static))
    print('TARGETED:',json.dumps(result['targeted_counts']))
    for row in augmented:
        print(row['method'],json.dumps(row['wait_breakdown_per_packet_ms']),row['truncated_services'])
    for example in examples:
        if example['method'].startswith('guided') and example['alternative_fits_static_optimistic_tail']:
            print('EXAMPLE:',json.dumps(example))
            break


if __name__ == '__main__':
    main()
