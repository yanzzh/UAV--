"""Local progress-speed controls; not complete SPEED/MMSPEED protocols.

Uses only the candidate set and local graph available to the learning agent.
No full-topology path search, future fault knowledge, or learned calibration.
"""
import numpy as np


def choose_budget_action(env, obs, method, diagnostics=None):
    valid = [int(a) for a in np.flatnonzero(obs['candidate_mask'])]
    if not valid:
        return 0
    budget = max(env.deadline - env.accumulated_delay, 1e-6)
    distance = env._get_distance(env.current_node, env.destination)
    required_speed = distance / budget
    paths = []
    def selected(path, mode):
        progress, cost = path['progress'], path['cost']
        eta = cost * distance / progress if progress > 1e-6 else None
        survival = float(np.exp(-path['risk'] * distance / progress)) if progress > 1e-6 else None
        if diagnostics is not None:
            diagnostics.update(method=method, mode=mode, remaining_ms=float(budget),
                               forecast_cost_ms=float(cost), forecast_progress_m=float(progress),
                               forecast_hops=path['hops'], estimated_remaining_ms=None if eta is None else float(eta),
                               survival_proxy=survival,
                               on_time_proxy=survival if eta is not None and eta <= budget else 0.,
                               assumptions='local constant progress-speed and similar independent future link risks')
        return path['action']
    raw_costs = [
        float(env._cached_action_neighbors[a][1].delay + env._transmission_delay_ms(env._cached_action_neighbors[a][1]))
        for a in valid
    ]
    local_service_unit = float(np.median(raw_costs)) if raw_costs else 8.0
    for action in valid:
        node, link = env._cached_action_neighbors[action]
        cost = link.delay + env._transmission_delay_ms(link)
        if method == 'load_aware_deadline':
            rx_busy = float(env.node_busy_remaining_ms[node]) if env.node_busy_remaining_ms is not None else 0.0
            rx_queue = float(env.node_queue[node]) if env.node_queue is not None else 0.0
            cost = cost + rx_busy + rx_queue * local_service_unit
        risk = -np.log(max(1. - link.packet_loss, 1e-6))
        remaining = env._get_distance(node, env.destination)
        progress = distance - remaining
        paths.append(dict(action=action, cost=cost, risk=risk, progress=progress,
                          goal=node == env.destination, hops=1))
        if method != 'twohop_budget':
            continue
        local = int(obs['candidate_node_indices'][action])
        if local < 0:
            continue
        for target in np.flatnonzero(obs['edge_mask'][local]):
            if target == 0 or target == local or not obs['node_mask'][target]:
                continue
            edge = obs['edge_features'][local, target]
            second_cost = float(edge[1]) * env.deadline
            second_risk = -np.log(max(float(edge[2]), 1e-6))
            remaining_two = float(obs['node_features'][target, 5]) * env.area_size * np.sqrt(2.)
            paths.append(dict(action=action, cost=cost + second_cost, risk=risk + second_risk,
                              progress=distance - remaining_two,
                              goal=bool(obs['node_features'][target, 8]), hops=2))
    # A local minimum needs a detour. Preserve the shared candidate/mask and
    # use geographic fallback rather than pretending every case is feasible.
    forward = [p for p in paths if p['progress'] > 1e-6 and p['cost'] > 0]
    if not forward:
        action = min(valid, key=lambda a: (env._get_distance(env._cached_action_neighbors[a][0], env.destination), a))
        return selected(next(p for p in paths if p['action'] == action and p['hops'] == 1), 'local_minimum_fallback')
    fast = lambda p: (p['progress'] / p['cost'], p['progress'], -p['action'])
    if method == 'speed_max':
        return selected(max(forward, key=fast), 'fastest')
    goals = [p for p in forward if p['goal'] and p['cost'] <= budget]
    if goals:
        return selected(min(goals, key=lambda p: (p['risk'], p['cost'], p['action'])), 'goal_within_budget')
    feasible = [p for p in forward if p['progress'] / p['cost'] >= required_speed]
    if feasible:
        return selected(min(feasible, key=lambda p: (p['risk'] / p['progress'],
                                                    -p['progress'] / p['cost'], p['action'])), 'forecast_within_budget')
    return selected(max(forward, key=fast), 'fastest_fallback')
