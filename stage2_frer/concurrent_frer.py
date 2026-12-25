"""Fixed-routing source replication on the shared-resource event engine.

Destination elimination only: no instantaneous acknowledgements or cancellation
of other copies. All copies retain the original creation time and deadline.
The policy factory receives a copy index, allowing a frozen branch rule without
training or feedback into routing. Copy index zero is the primary.
"""
import copy

import numpy as np

from stage1_routing.concurrent_simulator import ConcurrentPacketSimulator


class ConcurrentFRERSimulator:
    def __init__(self, env, policy_factory, copies=2, outage_windows=()):
        if not isinstance(copies, (int, np.integer)) or not 1 <= copies <= 4:
            raise ValueError('copies must be an integer in [1,4]')
        self.env, self.policy_factory = env, policy_factory
        self.copies, self.outage_windows = copies, outage_windows

    def run(self, packets):
        originals = copy.deepcopy(list(packets))
        if len({p.packet_id for p in originals}) != len(originals):
            raise ValueError('Original packet IDs must be unique')
        expanded, identities = [], {}
        for original_index, packet in enumerate(originals):
            for index in range(self.copies):
                item = copy.deepcopy(packet)
                item.packet_id = f'original-{original_index}-copy-{index}'
                identities[item.packet_id] = (packet.packet_id, index)
                expanded.append(item)
        env, factory = self.env, self.policy_factory

        class Dispatch:
            def __init__(self):
                # A policy per copy avoids cross-packet mutable selector state.
                self.policies = {pid: factory(env, index) for pid, (_, index) in identities.items()}

            def select_action(self, obs, training=False):
                policy = self.policies[env.current_packet_id]
                action = policy.select_action(obs, training=training)
                self.last_decision = copy.deepcopy(getattr(policy, 'last_decision', None))
                return action

        raw = ConcurrentPacketSimulator(env, lambda e: Dispatch(), self.outage_windows).run(expanded)
        groups = {p.packet_id: [] for p in originals}
        for row in raw['packets']:
            root, index = identities[row['packet_id']]
            row.update(original_packet_id=root, copy_index=index, destination_action='NOT_ARRIVED')
            groups[root].append(row)
        records = []
        for packet in originals:
            rows = groups[packet.packet_id]
            successful = sorted((r for r in rows if r['on_time']),
                                key=lambda r: (r['total_delay_ms'], r['copy_index']))
            for index, row in enumerate(successful):
                row['destination_action'] = 'ACCEPT' if index == 0 else 'DROP_DUPLICATE'
            records.append(dict(packet_id=packet.packet_id, creation_time_ms=packet.creation_time_ms,
                deadline_ms=packet.deadline_ms, on_time=bool(successful),
                first_arrival_delay_ms=successful[0]['total_delay_ms'] if successful else None,
                accepted_packets=int(bool(successful)), duplicate_packets=max(len(successful)-1, 0),
                generated_copies=len(rows), transmission_attempts=sum(r['transmission_attempts'] for r in rows),
                retry_attempts=sum(r['retry_attempts'] for r in rows),
                service_time_ms=sum(s['end_ms']-s['start_ms'] for r in rows for s in r['trace'])))
        return dict(original_packets=records, copy_simulation=raw,
                    copies_per_original=self.copies, elimination='destination_only_no_cancellation',
                    routing_frozen=True)


class SourceBranchPolicy:
    """Fixed local first-hop diversity control; not disjoint end-to-end paths.

    Primary follows the frozen policy. Backup uses the second closest candidate
    to the destination on its first decision, then follows that same policy.
    No global path or future outcome is available to this rule.
    """
    def __init__(self, env, base_policy, copy_index):
        self.env, self.base_policy, self.copy_index = env, base_policy, copy_index

    def select_action(self, obs, training=False):
        action = self.base_policy.select_action(obs, training=training)
        if self.env.hop_count == 0 and self.copy_index > 0:
            valid = np.flatnonzero(obs['candidate_mask'])
            # Preserve the primary's first choice and rank alternatives locally.
            alternatives = sorted((int(a) for a in valid if a != action), key=lambda a:
                (self.env._get_distance(self.env._cached_action_neighbors[a][0], self.env.destination), a))
            if alternatives:
                action = alternatives[min(self.copy_index-1, len(alternatives)-1)]
        self.last_decision = dict(copy_index=self.copy_index, action=int(action),
                                  rule='fixed_source_first_hop_diversity')
        return action
