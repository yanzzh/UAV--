"""Bounded development pilot for shared-resource packet service and node outages."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import uuid

import networkx as nx
import numpy as np

from common.packet import Packet
from stage1_routing.concurrent_simulator import ConcurrentPacketSimulator
from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv
from stage1_routing.experiment_protocol import LocalBaseline
from stage1_routing.scenario_diagnostics import diagnose_scenario

ROOT = Path(__file__).resolve().parent
METHODS = ('geographic', 'min_delay', 'deadline_risk', 'speed_max', 'deadline_speed', 'twohop_budget')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenarios', type=int, default=3)
    parser.add_argument('--packets', type=int, default=6)
    parser.add_argument('--scenario-seed-base', type=int, default=102000)
    args = parser.parse_args()
    if not 1 <= args.scenarios <= 100 or not 1 <= args.packets <= 100:
        parser.error('Counts must be in [1,100]')
    if args.scenario_seed_base < 100000 or args.scenario_seed_base + args.scenarios > 200000:
        parser.error('Scenarios must remain in validation range')
    config = json.loads((ROOT / 'configs/research_v3.json').read_text(encoding='utf-8'))
    config.update(require_connected_topology=True, enable_connected_topology_fallback=False,
                  enable_queue_dynamics=False, explicit_queue_events=True)
    output = ROOT / 'runs' / 'concurrent_v1' / (datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_' + uuid.uuid4().hex[:10])
    output.mkdir(parents=True)
    files = ['stage1_routing/concurrent_simulator.py', 'stage1_routing/enhanced_routing_env.py',
             'stage1_routing/experiment_protocol.py', 'stage1_routing/scenario_diagnostics.py',
             'common/packet.py', 'run_research_concurrent.py', 'configs/research_v3.json']
    files.append('stage1_routing/budget_policies.py')
    (output / 'manifest.json').write_text(json.dumps(dict(args=vars(args), config=config,
        scenario_seed_base=args.scenario_seed_base, validation_only=True, connected_diagnostic=True,
        python=__import__('sys').version, numpy=np.__version__,
        periods_ms=[50., 200.], deadline_ms=350., outage_interval_ms=[100., 400.],
        outage_node_rule='middle relay of initial shortest-hop path; scenario generation only',
        sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in files}), indent=2), encoding='utf-8')
    print('OUTPUT:', output, flush=True)
    rows = []
    for seed in range(args.scenario_seed_base, args.scenario_seed_base + args.scenarios):
        random.seed(seed)
        np.random.seed(seed)
        initial = EnhancedRoutingEnv(config)
        initial.reset()
        snapshot = initial.get_snapshot()
        diag = diagnose_scenario(initial, 350.)
        graph = nx.from_numpy_array(initial._connectivity_mask)
        path = nx.shortest_path(graph, initial.source, initial.destination) if nx.has_path(graph, initial.source, initial.destination) else []
        failure_nodes = {path[len(path) // 2]} if len(path) > 2 else {initial.source}
        for period in (50., 200.):
            for fault in (False, True):
                windows = [(100., 400., failure_nodes)] if fault else []
                for method in METHODS:
                    env = EnhancedRoutingEnv(config)
                    env.load_snapshot(snapshot)
                    packets = [Packet(f'packet-{k}', 1, env.source, env.destination, 12000, 350.,
                                      creation_time_ms=k * period) for k in range(args.packets)]
                    result = ConcurrentPacketSimulator(env, lambda e: LocalBaseline(e, method), windows).run(packets)
                    rows.append(dict(scenario_seed=seed, period_ms=period, fault=fault,
                                     outage_nodes=sorted(failure_nodes) if fault else [], method=method,
                                     diagnostic=diag, **result))
        print('completed seed', seed, flush=True)
    cells = []
    for period in (50., 200.):
        for fault in (False, True):
            for method in METHODS:
                cases = [r for r in rows if r['period_ms'] == period and r['fault'] == fault and r['method'] == method]
                packets = [p for r in cases for p in r['packets']]
                cell = dict(period_ms=period, fault=fault, method=method, count=len(packets),
                            on_time_rate=float(np.mean([p['on_time'] for p in packets])),
                            mean_waiting_ms=float(np.mean([p['waiting_ms'] for p in packets])),
                            attempts_per_packet=float(np.mean([p['transmission_attempts'] for p in packets])),
                            reason_counts=dict(Counter(p['reason'] for p in packets)))
                cells.append(cell)
                print(cell, flush=True)
    (output / 'report.json').write_text(json.dumps(dict(summary=cells, cases=rows), indent=2), encoding='utf-8')
    print('COMPLETE:', output, flush=True)


if __name__ == '__main__':
    main()
