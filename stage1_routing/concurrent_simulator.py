"""Discrete-event packet service with node half-duplex contention.

Orthogonal links without shared endpoints may overlap. This is an explicit
resource abstraction, not a full interference/MAC simulator. Optional bounded
link retries have explicit time/resource cost. No background Poisson queues or proxy queue-delay term is used. Packet arrivals
provide the offered load. Node-outage windows are common-cause failures.
"""
from collections import deque
import copy
import heapq
import itertools

import numpy as np


class ConcurrentPacketSimulator:
    def __init__(self, env, policy_factory, outage_windows=(), collect_diagnostics=False,
                 training=False, transition_callback=None, step_reward_fn=None):
        if not env.config['strict_deadline']:
            raise ValueError('Concurrent simulation requires strict_deadline')
        self.env = env
        self.policy_factory = policy_factory
        self.collect_diagnostics = collect_diagnostics
        self.training = bool(training)
        self.transition_callback = transition_callback
        self.step_reward_fn = step_reward_fn
        self.scheduler = env.config.get('scheduler', 'fifo')
        if self.scheduler not in ('fifo', 'edf', 'aging', 'paced', 'guard', 'fair', 'reserve', 'soft', 'quota', 'pressure', 'switch'):
            raise ValueError('Unknown queue scheduler')
        self.max_link_attempts = env.config.get('max_link_attempts', 1)
        self.retry_backoff_ms = float(env.config.get('retry_backoff_ms', 1.0))
        if not isinstance(self.max_link_attempts, (int, np.integer)) or not 1 <= self.max_link_attempts <= 10 or not np.isfinite(self.retry_backoff_ms) or self.retry_backoff_ms < 0:
            raise ValueError('Invalid bounded retry configuration')
        self.outages = [(float(a), float(b), set(nodes)) for a, b, nodes in outage_windows]
        if any(not np.isfinite(a) or not np.isfinite(b) or b <= a or
               any(not isinstance(node, (int, np.integer)) or not 0 <= node < env.num_nodes for node in nodes)
               for a, b, nodes in self.outages):
            raise ValueError('Invalid outage interval or node')

    def run(self, packets):
        env = self.env
        # Common random numbers indexed by packet and attempt. Routing a
        # different packet first cannot change the loss draw of this one.
        channel = env.config.get('channel_seed')
        draws = {} if channel is not None else None
        packets = copy.deepcopy(list(packets))
        if len({p.packet_id for p in packets}) != len(packets):
            raise ValueError('Packet IDs must be unique')
        if any(not np.isfinite(p.deadline_ms) or not np.isfinite(p.creation_time_ms) or
               p.deadline_ms <= 0 or p.creation_time_ms < env.simulation_time_ms or
               not 0 <= p.source < env.num_nodes or not 0 <= p.destination < env.num_nodes for p in packets):
            raise ValueError('Invalid deadline, arrival time or endpoint')
        if draws is not None:
            draws = {p.packet_id:np.random.default_rng([channel,i]) for i,p in enumerate(packets)}
        if not packets:
            return dict(packets=[], services=[], final_time_ms=env.simulation_time_ms)
        # The environment supplies mobility/link samples; this engine owns all
        # service queues. Each run uses a dedicated environment.
        env.enable_queue_dynamics = False
        env.config.update(enable_queue_dynamics=False, explicit_queue_events=True)
        pinned_source, pinned_destination = env.source, env.destination
        policy = self.policy_factory(env)
        queues = [deque() for _ in range(env.num_nodes)]
        arrivals, rejected = {}, {}
        self.modes = {}
        delay_avg = np.zeros(env.num_nodes)
        last_service = np.full(env.num_nodes,-np.inf)
        busy = {}
        busy_until = {}
        counter = itertools.count()
        events, services = [], []
        wake_at = None
        states = {p.packet_id: dict(packet=p, status='pending', node=p.source, hops=0,
                                    attempts=0, path=[p.source], visits={p.source: 0},
                                    hop_attempts=0, retries=0, retry_target=None, ready_ms=p.creation_time_ms,
                                    route_decision=None, wait_cause='dispatch_defer', wait_breakdown={},
                                    queue_enter=p.creation_time_ms, waiting_ms=0., trace=[],
                                    pending_hop=None, busy_defer=None) for p in packets}

        def emit_transition(obs, action, next_obs, reward, info):
            if self.transition_callback is not None:
                self.transition_callback(obs, int(action), next_obs, float(reward), info)

        def step_reward(src_dist, dst_dist, elapsed_ms, deadline_ms, link_loss=0.0):
            if self.step_reward_fn is not None:
                return float(self.step_reward_fn(src_dist, dst_dist, elapsed_ms, deadline_ms, link_loss, env))
            progress = float(np.clip((src_dist - dst_dist) / max(env.comm_range, 1e-6), -1.0, 1.0))
            return float(10.0 * progress - 1.0 - 5.0 * elapsed_ms / max(deadline_ms, 1e-6))

        def push(time, priority, kind, pid=None, payload=None):
            heapq.heappush(events, (float(time), priority, next(counter), kind, pid, payload))

        def finish(s, reason, now):
            if s['status'] in ('success', 'timeout', 'link_loss', 'correlated_fault', 'max_hops', 'guard_drop'):
                return
            if s['status'] == 'queued':
                s['waiting_ms'] += now - s['queue_enter']
            s['status'] = reason
            s['end_time_ms'] = now
            s['packet'].current_time_ms = now
            if reason == 'success':
                s['packet'].mark_delivered(now)
            else:
                s['packet'].mark_dropped(reason)
            if self.transition_callback is not None:
                terminal_reward = 100.0 if reason == 'success' else -100.0
                if s['busy_defer'] is not None:
                    defer = s['busy_defer']
                    s['busy_defer'] = None
                    emit_transition(defer['obs'], defer['action'], None, terminal_reward,
                                    dict(packet_id=s['packet'].packet_id, reason=reason,
                                         kind='busy_defer_terminal', link_loss=0.0, survival_prob=1.0))
                elif s['pending_hop'] is not None:
                    hop = s['pending_hop']
                    s['pending_hop'] = None
                    surv = float(np.clip(1.0 - hop['link_loss'], 0.0, 1.0))
                    emit_transition(hop['obs'], hop['action'], None, terminal_reward,
                                    dict(packet_id=s['packet'].packet_id, reason=reason,
                                         kind='hop_terminal', link_loss=hop['link_loss'], survival_prob=surv))

        def active_outages(now):
            return set().union(*(nodes for a, b, nodes in self.outages if a <= now < b))

        def pump(now):
            nonlocal wake_at
            if self.collect_diagnostics:
                for s in states.values():
                    if s['status'] == 'queued':
                        s['wait_cause'] = 'fifo_predecessor'
            for node, queue in enumerate(queues):
                discipline = self.scheduler
                if discipline == 'switch':
                    if not queue:
                        continue
                    # Only local measurements. Forget old congestion after idle gaps.
                    if now-last_service[node]>100:
                        delay_avg[node]=0.
                    ages=[now-states[i]['queue_enter'] for i in queue if states[i]['status']=='queued']
                    discipline=choose_mode(ages,delay_avg[node])
                    if discipline=='fifo' and len(queue)>1:
                        ordered=sorted(queue,key=lambda i:states[i]['queue_enter'])
                        queue.clear()
                        queue.extend(ordered)
                if discipline == 'pressure':
                    # Local trigger: backlog is real and a packet has waited at least
                    # 12 ms here. Do not change ordering when service is keeping up.
                    waiting = [states[i]['queue_enter'] for i in queue if states[i]['status']=='queued']
                    discipline = 'quota' if len(waiting)>=2 and now-min(waiting)>=12. else 'fifo'
                if discipline in ('edf', 'aging', 'reserve', 'soft', 'quota') and len(queue) > 1:
                    # Stable local ordering only. No preemption of active services.
                    def order(pid):
                        state = states[pid]
                        pkt = state['packet']
                        if discipline == 'edf':
                            return pkt.creation_time_ms + pkt.deadline_ms
                        if discipline in ('soft','quota'):
                            slack = pkt.creation_time_ms + pkt.deadline_ms - now
                            slack -= np.linalg.norm(env.node_positions[node]-env.node_positions[pkt.destination])/150.
                            # Defer unlikely completions briefly. Age still wins over new traffic.
                            penalty = 15. if slack < -5. else 0.
                            urgency = 9. if pkt.priority and -5. <= slack < 60. else 0.
                            return state['queue_enter'] + penalty - urgency
                        if discipline == 'reserve':
                            # Cap the preference for critical packets; ordinary traffic
                            # waiting 12 ms at this node has priority over new arrivals.
                            age = now - state['queue_enter']
                            if pkt.priority == 0 and age >= 12.:
                                return state['queue_enter'] - 20.
                            return state['queue_enter'] - 8.*int(pkt.priority > 0)
                        # Ordinary traffic overtakes later critical arrivals after 15 ms.
                        return state['queue_enter'] - 15.0 * int(pkt.priority > 0)
                    ordered = sorted(queue, key=order)
                    queue.clear()
                    queue.extend(ordered)
                while queue and states[queue[0]]['status'] != 'queued':
                    queue.popleft()
                if discipline in ('guard','fair','reserve','quota'):
                    # A local forecast, not a physical impossibility bound.
                    # Count rejected packets as failures with their actual spent cost.
                    while queue:
                        head = states[queue[0]]
                        if head['status'] != 'queued':
                            queue.popleft()
                            continue
                        packet = head['packet']
                        distance = np.linalg.norm(env.node_positions[node] - env.node_positions[packet.destination])
                        remaining = packet.creation_time_ms + packet.deadline_ms - now
                        rate = 160.
                        if discipline != 'guard':
                            # Spend less on implausible continuations under contention.
                            # Keep a larger margin for ordinary packets and the final hop.
                            rate = 135. if packet.priority else 175.
                            if distance <= env.comm_range or len(queue) == 1:
                                rate = max(rate,185.)
                        if remaining <= 0 or distance <= rate * remaining:
                            break
                        if discipline == 'quota':
                            fid = packet.flow_id
                            # Shared per-flow token accounting, no future arrivals counted.
                            if (10*(rejected.get(fid,0)+1)>arrivals.get(fid,0)
                                    or distance <= env.comm_range or distance < 200.*remaining
                                    or not any(states[p]['status']=='queued' for p in list(queue)[1:])):
                                break
                            rejected[fid] = rejected.get(fid,0)+1
                        queue.popleft()
                        finish(head, 'guard_drop', now)
                while queue and states[queue[0]]['hops'] >= env.max_steps:
                    finish(states[queue.popleft()], 'max_hops', now)
                    while queue and states[queue[0]]['status'] != 'queued':
                        queue.popleft()
                if not queue:
                    continue
                s = states[queue[0]]
                if node in busy:
                    s['wait_cause'] = 'sender_busy'
                    continue
                s['wait_cause'] = 'dispatch_defer'
                p = s['packet']
                if now < s['ready_ms']:
                    s['wait_cause'] = 'retry_backoff'
                    continue
                if now >= p.creation_time_ms + p.deadline_ms:
                    finish(s, 'timeout', now)
                    continue
                if node == p.destination:
                    queue.popleft()
                    finish(s, 'success', now)
                    continue
                if s['hops'] >= env.max_steps:
                    queue.popleft()
                    finish(s, 'max_hops', now)
                    continue
                env.source, env.destination, env.current_node = p.source, p.destination, node
                env.deadline = p.deadline_ms
                env.accumulated_delay = now - p.creation_time_ms
                env.current_packet_size_bits = p.size_bits
                env.current_packet, env.current_packet_id = p, p.packet_id
                p.current_time_ms = now
                env.visited_times, env.visited = dict(s['visits']), set(s['path'])
                env.step_count = s['hops']
                env.hop_count = s['hops']
                queue_counts = [sum(states[pid]['status'] == 'queued' for pid in q) for q in queues]
                if env.config.get('exclude_self_from_queue_obs', False) and queue_counts[node] > 0:
                    queue_counts[node] -= 1
                env.node_queue = np.asarray(queue_counts, dtype=np.float32)
                env.node_busy_remaining_ms = np.asarray(
                    [max(0.0, busy_until.get(i, now) - now) for i in range(env.num_nodes)],
                    dtype=np.float32,
                )
                env._cached_action_neighbors = None
                env._invalidate_topology_cache()
                env._refresh_topology_cache()
                for failed_node in active_outages(now):
                    env._connectivity_mask[failed_node, :] = False
                    env._connectivity_mask[:, failed_node] = False
                obs = env.prepare_decision_observation()
                if self.transition_callback is not None and s['retry_target'] is None and s['pending_hop'] is not None:
                    hop = s['pending_hop']
                    s['pending_hop'] = None
                    elapsed_ms = max(0.0, now - hop['start_ms'])
                    r = step_reward(hop['src_dist'], hop['dst_dist'], elapsed_ms, p.deadline_ms, hop['link_loss'])
                    surv = float(np.clip(1.0 - hop['link_loss'], 0.0, 1.0))
                    budget_exhausted = now >= p.creation_time_ms + p.deadline_ms
                    emit_transition(hop['obs'], hop['action'], obs, r,
                                    dict(packet_id=p.packet_id, elapsed_ms=elapsed_ms, kind='hop_step',
                                         link_loss=hop['link_loss'], survival_prob=surv,
                                         budget_exhausted=budget_exhausted))
                if s['retry_target'] is not None:
                    target = s['retry_target']
                    if not env._connectivity_mask[node, target]:
                        s['wait_cause'] = 'retry_link_unavailable'
                        continue
                    quality = env._calculate_link_quality(node, target)
                else:
                    if not obs['candidate_mask'].any():
                        s['wait_cause'] = 'no_candidates'
                        continue
                    action = policy.select_action(obs, training=self.training)
                    if not isinstance(action, (int, np.integer)) or not 0 <= action < len(obs['candidate_mask']) or not obs['candidate_mask'][action]:
                        raise ValueError('Policy returned masked/invalid action')
                    action = int(action)
                    target, quality = env._cached_action_neighbors[action]
                if target in busy:
                    s['wait_cause'] = 'selected_receiver_busy'
                    if self.transition_callback is not None and s['retry_target'] is None and s['busy_defer'] is None:
                        s['busy_defer'] = dict(obs=obs, action=action, start_ms=now)
                    continue
                if self.transition_callback is not None and s['retry_target'] is None:
                    if s['busy_defer'] is not None:
                        defer = s['busy_defer']
                        s['busy_defer'] = None
                        wait_ms = max(0.0, now - defer['start_ms'])
                        wait_r = float(-0.5 - 5.0 * wait_ms / max(p.deadline_ms, 1e-6))
                        emit_transition(defer['obs'], defer['action'], obs, wait_r,
                                        dict(packet_id=p.packet_id, wait_ms=wait_ms,
                                             kind='busy_defer_resolved', link_loss=0.0, survival_prob=1.0,
                                             budget_exhausted=now >= p.creation_time_ms + p.deadline_ms))
                    s['pending_hop'] = dict(
                        obs=obs,
                        action=action,
                        start_ms=now,
                        src_dist=float(env._get_distance(node, p.destination)),
                        dst_dist=float(env._get_distance(target, p.destination)),
                        link_loss=float(quality.packet_loss),
                    )
                if s['retry_target'] is None:
                    s['route_decision'] = copy.deepcopy(getattr(policy, 'last_decision', None))
                queue.popleft()
                s['waiting_ms'] += now - s['queue_enter']
                if self.scheduler=='switch':
                    delay_avg[node]=.75*delay_avg[node]+.25*(now-s['queue_enter'])
                    last_service[node]=now
                    self.modes[discipline]=self.modes.get(discipline,0)+1
                s['status'] = 'inflight'
                s['attempts'] += 1
                if s['hop_attempts'] > 0:
                    s['retries'] += 1
                s['hop_attempts'] += 1
                duration = float(quality.delay + env._transmission_delay_ms(quality, p.size_bits))
                if not np.isfinite(duration) or duration <= 0:
                    raise ValueError('Nonpositive or nonfinite service duration')
                deadline = p.creation_time_ms + p.deadline_ms
                end = min(now + duration, deadline)
                loss = bool(env.config['sample_link_loss'] and (np.random.random() if draws is None else draws[p.packet_id].random()) < quality.packet_loss)
                row = dict(packet_id=p.packet_id, sender=node, receiver=target, start_ms=now,
                           end_ms=end, intended_duration_ms=duration, result=None,
                           link_attempt_index=s['hop_attempts'],
                           decision=copy.deepcopy(s['route_decision']))
                services.append(row)
                s['trace'].append(row)
                busy[node] = busy[target] = p.packet_id
                busy_until[node] = busy_until[target] = end
                push(end, 0, 'complete', p.packet_id,
                     (node, target, now + duration > deadline, loss, row))
            if self.collect_diagnostics:
                # A send may remove the old head during this pump. Classify
                # the new head from the final queue/busy state, not its former
                # FIFO position; no additional routing decisions are made.
                for node, queue in enumerate(queues):
                    waiting = [states[pid] for pid in queue if states[pid]['status'] == 'queued']
                    for index, state in enumerate(waiting):
                        if index > 0:
                            state['wait_cause'] = 'fifo_predecessor'
                        elif node in busy:
                            state['wait_cause'] = 'sender_busy'
                        elif state['wait_cause'] == 'fifo_predecessor':
                            state['wait_cause'] = 'dispatch_defer'
            if any(any(states[pid]['status'] == 'queued' for pid in q) for q in queues) and wake_at is None:
                wake_at = now + max(env.no_neighbor_wait_ms, .001)
                push(wake_at, 3, 'wake')

        for p in packets:
            # Keep creation and expiry fixed. Holding time counts as source waiting.
            hold = 15.0 if self.scheduler == 'paced' and p.priority == 0 else 0.0
            push(min(p.creation_time_ms+hold, p.creation_time_ms+p.deadline_ms),
                 1, 'arrival', p.packet_id)
            push(p.creation_time_ms + p.deadline_ms, 2, 'expiry', p.packet_id)

        previous_event_time = env.simulation_time_ms
        while events:
            now, _, _, kind, pid, payload = heapq.heappop(events)
            if self.collect_diagnostics:
                for state in states.values():
                    if state['status'] == 'queued':
                        cause = state['wait_cause']
                        state['wait_breakdown'][cause] = state['wait_breakdown'].get(cause, 0.) + now-previous_event_time
            previous_event_time = now
            env.source, env.destination = pinned_source, pinned_destination
            env.current_packet = None
            env._advance_simulation_time(now - env.simulation_time_ms)
            if kind == 'wake':
                wake_at = None
            else:
                s = states[pid]
                if kind == 'arrival':
                    fid = s['packet'].flow_id
                    arrivals[fid] = arrivals.get(fid,0)+1
                    s['status'] = 'queued'
                    queues[s['node']].append(pid)
                elif kind == 'expiry':
                    if s['status'] in ('queued', 'inflight'):
                        finish(s, 'timeout', now)
                elif kind == 'retry_ready':
                    pass
                elif kind == 'complete':
                    source, target, truncated, loss, row = payload
                    for endpoint in (source, target):
                        if busy.get(endpoint) == pid:
                            del busy[endpoint]
                            busy_until.pop(endpoint, None)
                    common_fault = any(a < now and b > row['start_ms'] and
                                       (source in nodes or target in nodes) for a, b, nodes in self.outages)
                    link_broken = env._get_distance(source, target) > env.comm_range
                    if self.collect_diagnostics:
                        row['failure_details'] = dict(sampled_loss=loss, link_broken=bool(link_broken),
                                                      common_fault=common_fault, truncated=truncated)
                    if truncated:
                        row['result'] = 'timeout'
                        finish(s, 'timeout', now)
                    elif common_fault or loss or link_broken:
                        reason = 'correlated_fault' if common_fault else 'link_loss'
                        row['result'] = reason
                        if s['hop_attempts'] < self.max_link_attempts and now < s['packet'].creation_time_ms + s['packet'].deadline_ms:
                            s['status'] = 'queued'
                            s['retry_target'] = target
                            s['queue_enter'] = now
                            s['ready_ms'] = now + self.retry_backoff_ms
                            queues[source].appendleft(pid)
                            push(s['ready_ms'], 1, 'retry_ready', pid)
                        else:
                            finish(s, reason, now)
                    else:
                        row['result'] = 'forwarded'
                        s['hops'] += 1
                        s['hop_attempts'], s['retry_target'], s['ready_ms'] = 0, None, now
                        s['node'] = target
                        s['path'].append(target)
                        s['visits'][target] = s['hops']
                        s['packet'].forward_to(target)
                        if target == s['packet'].destination:
                            finish(s, 'success', now)
                        else:
                            s['status'] = 'queued'
                            s['queue_enter'] = now
                            queues[target].append(pid)
            pump(now)
            if all(s['status'] not in ('pending', 'queued', 'inflight') for s in states.values()):
                break
        records = []
        for p in packets:
            s = states[p.packet_id]
            records.append(dict(packet_id=p.packet_id, flow_id=p.flow_id, creation_time_ms=p.creation_time_ms,
                                deadline_ms=p.deadline_ms, reason=s['status'], on_time=s['status'] == 'success',
                                total_delay_ms=s['end_time_ms'] - p.creation_time_ms,
                                waiting_ms=s['waiting_ms'], hop_count=s['hops'], transmission_attempts=s['attempts'],
                                retry_attempts=s['retries'],
                                path=s['path'], trace=s['trace']))
            if self.collect_diagnostics:
                records[-1]['wait_breakdown_ms'] = s['wait_breakdown']
        return dict(packets=records, services=services, final_time_ms=env.simulation_time_ms,
                    model=f'orthogonal_links_half_duplex_nodes_{self.scheduler}_v2',
                    max_link_attempts=self.max_link_attempts, retry_backoff_ms=self.retry_backoff_ms,
                    limitations=['no hidden terminal/interference model', 'abstract fixed-backoff bounded link retries', 'no background proxy queues'])

def choose_mode(ages,avg):
    if len(ages)<2:
        return 'fifo'
    if len(ages)>=3 or avg>=7 or max(ages)>=15:
        return 'quota'
    return 'soft' if avg>=2 or max(ages)>=4 else 'fifo'
