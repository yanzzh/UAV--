"""Replay frozen load experiments, recording structure only after policy choice.

Global reachability here is an offline diagnostic and is never passed into the
policy. Every packet path, outcome and timing is verified against the original
experiment. Waiting labels are mutually exclusive engine blocking categories.
"""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import shutil
import uuid

import networkx as nx
import numpy as np
import torch

from audit_concurrent_report import audit_case
from common.packet import Packet
from run_routing_optimization import Teacher
from stage1_routing.concurrent_simulator import ConcurrentPacketSimulator
from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv
from stage1_routing.experiment_protocol import LocalBaseline
from stage1_routing.ts_gnn_router import TSGNNRouterAgent

ROOT = Path(__file__).resolve().parent


class Observer:
    def __init__(self, env, policy):
        self.env, self.policy = env, policy
        self.calls = []

    def select_action(self, obs, training=False):
        action = self.policy.select_action(obs, training=False)
        env = self.env
        valid = [int(a) for a in np.flatnonzero(obs['candidate_mask'])]
        graph = nx.from_numpy_array(env._connectivity_mask)
        # Examine simple continuation without revisiting ANY prior node,
        # including the current node after a proposed outgoing hop.
        future = graph.copy()
        future.remove_nodes_from(set(env.visited)-{env.destination})
        connected_to_goal = nx.node_connected_component(future, env.destination) if env.destination in future else set()
        physical = list(graph.neighbors(env.current_node))
        cached = [int(n) for n, _ in env._cached_action_neighbors]
        valid_nodes = [cached[a] for a in valid]
        chosen, quality = env._cached_action_neighbors[action]
        distance = env._get_distance(env.current_node, env.destination)
        progress = distance-env._get_distance(chosen, env.destination)
        good_full = [n for n in physical if n in connected_to_goal]
        good_cached = [n for n in cached if n in connected_to_goal]
        good_valid = [n for n in valid_nodes if n in connected_to_goal]
        row = dict(packet_id=env.current_packet_id, time_ms=float(env.simulation_time_ms),
            node=int(env.current_node), selected=int(chosen), hop_count=int(env.hop_count),
            physical_neighbors=len(physical), cached_neighbors=len(cached), valid_neighbors=len(valid),
            positive_progress_candidates=sum(env._get_distance(n,env.destination)<distance for n in valid_nodes),
            selected_progress_m=float(progress), selected_repeat=chosen in env.visited,
            selected_degree=int(graph.degree(chosen)), selected_loss_probability=float(quality.packet_loss),
            selected_service_ms=float(quality.delay+env._transmission_delay_ms(quality)),
            remaining_ms=float(env.deadline-env.accumulated_delay),
            globally_reachable=nx.has_path(graph,env.current_node,env.destination),
            selected_simple_continuation=chosen in connected_to_goal,
            simple_good_full=len(good_full), simple_good_cached=len(good_cached), simple_good_valid=len(good_valid),
            cap_removes_all_simple_options=bool(good_full and not good_cached),
            mask_removes_all_simple_options=bool(good_cached and not good_valid),
            chose_bad_branch_with_good_alternative=bool(chosen not in connected_to_goal and good_valid),
            destination_physical=env.destination in physical, destination_cached=env.destination in cached,
            graph_nodes=int(obs['node_mask'].sum()))
        remaining = env.deadline-env.accumulated_delay
        q_values = self.policy.predict_q_values(obs) if hasattr(self.policy,'predict_q_values') else None
        alternatives = []
        for index in valid:
            node, link = env._cached_action_neighbors[index]
            cost = float(link.delay+env._transmission_delay_ms(link))
            alternatives.append(dict(action=index,node=int(node),service_ms=cost,
                time_feasible=cost<=remaining+1e-8,
                progress_m=float(distance-env._get_distance(node,env.destination)),
                loss=float(link.packet_loss),q=None if q_values is None else float(q_values[index])))
        row['action_details'] = alternatives
        row['time_feasible_candidates'] = sum(a['time_feasible'] for a in alternatives)
        row['selected_infeasible_with_feasible_alternative'] = bool(row['selected_service_ms']>remaining+1e-8 and row['time_feasible_candidates']>0)
        self.last_decision = row
        self.calls.append(row)
        return action


def aggregate(cases, method):
    selected = [c for c in cases if c['method']==method]
    packets = [p for c in selected for p in c['packets']]
    attempts = [s for c in selected for s in c['services']]
    decisions = [s['decision'] for s in attempts]
    waiting = Counter()
    for p in packets:
        waiting.update(p['wait_breakdown_ms'])
    timeouts = [p for p in packets if p['reason']=='timeout']
    simple_dead = [d for d in decisions if not d['selected_simple_continuation'] and not d['selected_repeat']]
    return dict(method=method,packets=len(packets),reasons=dict(Counter(p['reason'] for p in packets)),
        repeated_packet_count=sum(len(p['path'])>len(set(p['path'])) for p in packets),
        timeout_repeated_count=sum(len(p['path'])>len(set(p['path'])) for p in timeouts),
        mean_wait_ms=float(np.mean([p['waiting_ms'] for p in packets])),wait_breakdown_total_ms=dict(waiting),
        services=len(attempts),sampled_losses=sum(s['result']=='link_loss' and s['failure_details']['sampled_loss'] for s in attempts),
        mobility_breaks=sum(s['result']=='link_loss' and s['failure_details']['link_broken'] for s in attempts),
        globally_disconnected_services=sum(not d['globally_reachable'] for d in decisions),
        chose_bad_branch_with_good_alternative=sum(d['chose_bad_branch_with_good_alternative'] for d in decisions),
        entered_nonrepeat_branch_needing_backtrack=len(simple_dead),
        cap_removes_all_simple_options=sum(d['cap_removes_all_simple_options'] for d in decisions),
        mask_removes_all_simple_options=sum(d['mask_removes_all_simple_options'] for d in decisions),
        destination_lost_by_cap=sum(d['destination_physical'] and not d['destination_cached'] for d in decisions),
        selected_degree_one=sum(d['selected_degree']==1 for d in decisions),
        nonpositive_progress_services=sum(d['selected_progress_m']<=0 for d in decisions),
        selected_repeat_services=sum(d['selected_repeat'] for d in decisions),
        selected_infeasible_with_feasible_alternative=sum(d.get('selected_infeasible_with_feasible_alternative',False) for d in decisions),
        mean_selected_loss=float(np.mean([d['selected_loss_probability'] for d in decisions])),
        mean_selected_service_ms=float(np.mean([d['selected_service_ms'] for d in decisions])),
        calls_without_service=sum(len(c['policy_calls'])-len(c['services']) for c in selected),
        note='Counts of decisions/services may repeat within a packet. No-simple-continuation means backtracking needed, not global disconnection.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--seeds',nargs='+',type=int,help='Explicit subset for targeted case diagnosis')
    args = parser.parse_args()
    manifest = json.loads((args.directory/'manifest.json').read_text(encoding='utf-8'))
    original = json.loads((args.directory/'report.json').read_text(encoding='utf-8'))
    profile = manifest['profile']
    selected_seeds = args.seeds or sorted({c['seed'] for c in original['cases']})
    if any(s not in {c['seed'] for c in original['cases']} for s in selected_seeds):
        parser.error('Diagnostic seeds must be in the frozen reference report')
    agents = {}
    for method, digest in manifest['checkpoint_sha256'].items():
        checkpoint = ROOT/manifest['training_directory']/method/'checkpoints/best_model.pth'
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=digest:
            raise AssertionError('Frozen checkpoint changed')
        agent = TSGNNRouterAgent()
        agent.load(str(checkpoint))
        agents[method] = agent
    torch.set_num_threads(2)
    output = ROOT/'runs/routing_failure_diagnostics'/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid.uuid4().hex[:10])
    output.mkdir(parents=True)
    source_files = ['diagnose_routing_failures.py','stage1_routing/concurrent_simulator.py']
    for file in source_files:
        target = output/'source_snapshot'/file
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/file,target)
    (output/'manifest.json').write_text(json.dumps(dict(reference=str(args.directory),
        report_sha256=hashlib.sha256((args.directory/'report.json').read_bytes()).hexdigest(),
        source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in source_files},
        checkpoint_sha256=manifest['checkpoint_sha256'], diagnostic_only=True,
        selected_seeds=selected_seeds,
        global_graph_never_given_to_policy=True),indent=2),encoding='utf-8')
    print('OUTPUT:',output,flush=True)
    cases = []
    indexed = {(c['seed'],c['period_ms'],c['deadline_ms'],c['method']):c for c in original['cases']}
    for seed in selected_seeds:
        random.seed(seed)
        np.random.seed(seed)
        initial = EnhancedRoutingEnv(profile)
        initial.reset()
        snapshot = initial.get_snapshot()
        for period in manifest['periods_ms']:
            for deadline in manifest['deadlines_ms']:
                for method in sorted({c['method'] for c in original['cases']}):
                    env = EnhancedRoutingEnv(profile)
                    env.load_snapshot(snapshot)
                    policy = agents.get(method) or (Teacher() if method=='local_teacher' else LocalBaseline(env,method))
                    observer = Observer(env,policy)
                    packets = [Packet(str(k),1,env.source,env.destination,12000,deadline,
                                      creation_time_ms=k*period) for k in range(manifest['packets_per_case'])]
                    result = ConcurrentPacketSimulator(env,lambda e:observer,collect_diagnostics=True).run(packets)
                    reference = indexed[seed,period,deadline,method]
                    for actual, old in zip(result['packets'],reference['packets']):
                        for field in ('packet_id','reason','path','hop_count','transmission_attempts','on_time'):
                            if actual[field]!=old[field]:
                                raise AssertionError(f'Diagnostic changed {seed} {method} {field}')
                        for field in ('waiting_ms','total_delay_ms'):
                            if abs(actual[field]-old[field])>1e-8:
                                raise AssertionError('Diagnostic changed timing')
                        if abs(sum(actual['wait_breakdown_ms'].values())-actual['waiting_ms'])>1e-7:
                            raise AssertionError('Waiting breakdown does not sum to total')
                    audit_case(result)
                    cases.append(dict(seed=seed,period_ms=period,deadline_ms=deadline,method=method,
                                      policy_calls=observer.calls,**result))
        print('completed seed',seed,flush=True)
        (output/'cases.json').write_text(json.dumps(cases),encoding='utf-8')
    summary = [aggregate(cases,m) for m in sorted({c['method'] for c in cases})]
    (output/'report.json').write_text(json.dumps(dict(summary=summary,cases=cases,
        replay_verified=True,audit_passed=True),indent=2),encoding='utf-8')
    for row in summary:
        print(json.dumps(row),flush=True)
    print('COMPLETE:',output,flush=True)


if __name__ == '__main__':
    main()
