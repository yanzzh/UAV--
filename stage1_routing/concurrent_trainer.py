"""Concurrent offered-load training and evaluation helpers for Stage 1 routing.

Aligns training and evaluation under the same half-duplex shared-resource
discrete-event engine (ConcurrentPacketSimulator) so the TS-GNN/DDQN agent
directly observes real queue buildup and 1-hop busy states during training.
"""
import random
from collections import Counter

import numpy as np
import torch

from common.packet import Packet
from stage1_routing.concurrent_simulator import ConcurrentPacketSimulator
from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv
from stage1_routing.experiment_protocol import LocalBaseline
from stage1_routing.ts_gnn_router import local_deadline_action


class LocalTeacherPolicy:
    """Exploration/comparison teacher using only the agent's local graph obs."""

    def select_action(self, obs, training=False):
        return local_deadline_action(obs)


def risk_shaped_step_reward(src_dist, dst_dist, elapsed_ms, deadline_ms, link_loss, env):
    """Risk- and time-aligned step reward reducing long-risky-hop bias."""
    progress = float(np.clip((src_dist - dst_dist) / max(env.comm_range, 1e-6), -1.0, 1.0))
    risk = float(-np.log(max(1.0 - float(link_loss), 1e-6)))
    return float(6.0 * progress - 40.0 * risk - 6.0 * elapsed_ms / max(deadline_ms, 1e-6) - 0.2)


def train_concurrent_episode(
    env_profile,
    agent,
    deadlines_ms=(150.0, 200.0, 350.0),
    periods_ms=(50.0, 100.0, 200.0),
    packets_per_episode=6,
    packet_size_bits=12000,
    optimize_interval=4,
    target_update_per_step=True,
    step_reward_fn=None,
    training_mode='standard',
    rb_time_penalty=False,
    step_counter=None,
):
    """Run one multi-packet concurrent episode and optimize the DDQN agent.

    training_mode:
        - 'standard': default deadline shaping + terminal +100/-100
        - 'risk_shaped': adds -log(1-p_loss) risk cost & lowers fixed hop penalty
        - 'rb_survival': Rao-Blackwellized survival probability DDQN (Q in [0, 100]);
          analytically weights Bellman targets by p_surv = 1 - link_loss and skips
          redundant Bernoulli link_loss failure samples. With rb_time_penalty=True,
          transitions whose remaining budget is already exhausted get an explicit
          -100 target (relaxed Bellman lower bound) instead of implicit propagation.
    """
    if training_mode not in ('standard', 'risk_shaped', 'rb_survival'):
        raise ValueError(f'Unknown training_mode: {training_mode}')
    if training_mode == 'rb_survival' and not agent.config.get('rb_survival', False):
        raise ValueError("training_mode='rb_survival' requires agent.config['rb_survival']=True")
    if rb_time_penalty and training_mode != 'rb_survival':
        raise ValueError("rb_time_penalty requires training_mode='rb_survival'")

    profile = dict(env_profile, explicit_queue_events=True, enable_queue_dynamics=False)
    env = EnhancedRoutingEnv(profile)
    env.reset()
    if profile.get('require_connected_topology', True) and not env._is_connected():
        raise RuntimeError('Connectivity generation exhausted during concurrent training')

    deadline = float(random.choice(deadlines_ms))
    period = float(random.choice(periods_ms))
    packets = [
        Packet(
            f'train-{k}',
            1,
            env.source,
            env.destination,
            packet_size_bits,
            deadline,
            creation_time_ms=k * period,
        )
        for k in range(packets_per_episode)
    ]

    effective_step_reward = step_reward_fn
    if effective_step_reward is None and training_mode == 'risk_shaped':
        effective_step_reward = risk_shaped_step_reward

    losses = []
    transitions_count = 0
    counter = step_counter if step_counter is not None else [0]

    def on_transition(obs, action, next_obs, reward, info):
        nonlocal transitions_count
        if training_mode == 'rb_survival':
            kind = info.get('kind', '')
            reason = info.get('reason', '')
            surv = float(info.get('survival_prob', 1.0))
            if kind == 'hop_terminal':
                if reason == 'link_loss':
                    # Analytical expectation already accounts for (1 - p_surv) * 0 on surviving hops.
                    return
                rb_reward = 100.0 if reason == 'success' else 0.0
                agent.store_transition(obs, action, None, rb_reward, discount_steps=1, survival_prob=surv)
            elif kind == 'busy_defer_terminal':
                agent.store_transition(obs, action, None, 0.0, discount_steps=1, survival_prob=1.0)
            elif kind == 'busy_defer_resolved':
                # Pure survival probability: waiting consumes remaining budget reflected in next_obs.
                # Optional rb_time_penalty marks already-doomed waits with an explicit negative target.
                step_r = -100.0 if (rb_time_penalty and info.get('budget_exhausted', False)) else 0.0
                agent.store_transition(obs, action, next_obs, step_r, discount_steps=1, survival_prob=1.0)
            else:
                step_r = -100.0 if (rb_time_penalty and info.get('budget_exhausted', False)) else 0.0
                agent.store_transition(obs, action, next_obs, step_r, discount_steps=1, survival_prob=surv)
        else:
            agent.store_transition(obs, action, next_obs, reward)
        transitions_count += 1
        counter[0] += 1
        if optimize_interval > 0 and counter[0] % optimize_interval == 0:
            loss = agent.optimize_model()
            if loss is not None:
                losses.append(loss)
                if target_update_per_step:
                    agent.update_target_network()

    result = ConcurrentPacketSimulator(
        env,
        lambda e: agent,
        training=True,
        transition_callback=on_transition,
        step_reward_fn=effective_step_reward,
    ).run(packets)

    if not target_update_per_step and losses:
        agent.update_target_network()

    pkt_rows = result['packets']
    return dict(
        deadline_ms=deadline,
        period_ms=period,
        packets=len(pkt_rows),
        on_time_count=int(sum(r['on_time'] for r in pkt_rows)),
        on_time_rate=float(np.mean([r['on_time'] for r in pkt_rows])) if pkt_rows else 0.0,
        mean_waiting_ms=float(np.mean([r['waiting_ms'] for r in pkt_rows])) if pkt_rows else 0.0,
        transitions=transitions_count,
        updates=len(losses),
        mean_loss=float(np.mean(losses)) if losses else None,
        reason_counts=dict(Counter(r['reason'] for r in pkt_rows)),
    )


def evaluate_concurrent_scenarios(
    env_profile,
    policy_or_name,
    scenario_seeds,
    periods_ms=(50.0, 200.0),
    deadlines_ms=(200.0, 350.0),
    packets_per_case=6,
    packet_size_bits=12000,
    audit_fn=None,
):
    """Evaluate a frozen policy or baseline on paired concurrent-load scenarios."""
    states = random.getstate(), np.random.get_state(), torch.get_rng_state()
    profile = dict(env_profile, explicit_queue_events=True, enable_queue_dynamics=False)
    cases = []
    try:
        for seed in scenario_seeds:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            initial = EnhancedRoutingEnv(profile)
            initial.reset()
            if profile.get('require_connected_topology', True) and not initial._is_connected():
                raise RuntimeError(f'Initial generation exhausted for seed {seed}')
            snapshot = initial.get_snapshot()
            for period in periods_ms:
                for deadline in deadlines_ms:
                    env = EnhancedRoutingEnv(profile)
                    env.load_snapshot(snapshot)
                    if isinstance(policy_or_name, str):
                        if policy_or_name == 'local_teacher':
                            policy = LocalTeacherPolicy()
                        else:
                            policy = LocalBaseline(env, policy_or_name)
                    else:
                        policy = policy_or_name
                    packets = [
                        Packet(
                            str(k),
                            1,
                            env.source,
                            env.destination,
                            packet_size_bits,
                            float(deadline),
                            creation_time_ms=k * float(period),
                        )
                        for k in range(packets_per_case)
                    ]
                    res = ConcurrentPacketSimulator(env, lambda e: policy, training=False).run(packets)
                    if audit_fn is not None:
                        audit_fn(res)
                    cases.append(dict(seed=seed, period_ms=float(period), deadline_ms=float(deadline), **res))
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])

    all_packets = [p for c in cases for p in c['packets']]
    delivered = [p for p in all_packets if p['on_time']]
    metrics = dict(
        cases=len(cases),
        packets=len(all_packets),
        on_time_rate=float(np.mean([p['on_time'] for p in all_packets])) if all_packets else 0.0,
        delivered_delay_ms=float(np.mean([p['total_delay_ms'] for p in delivered])) if delivered else None,
        mean_lifetime_ms=float(np.mean([p['total_delay_ms'] for p in all_packets])) if all_packets else 0.0,
        attempts_per_packet=float(np.mean([p['transmission_attempts'] for p in all_packets])) if all_packets else 0.0,
        mean_waiting_ms=float(np.mean([p['waiting_ms'] for p in all_packets])) if all_packets else 0.0,
        repeated_node_rate=float(np.mean([len(p['path']) > len(set(p['path'])) for p in all_packets])) if all_packets else 0.0,
        reason_counts=dict(Counter(p['reason'] for p in all_packets)),
    )
    return dict(metrics=metrics, cases=cases)
