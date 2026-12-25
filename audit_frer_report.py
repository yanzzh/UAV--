"""Independent destination-elimination and all-copy resource accounting audit."""
from audit_concurrent_report import audit_case


def audit_frer(report):
    raw = report['copy_simulation']
    audit_case(raw)
    originals = report['original_packets']
    if len({r['packet_id'] for r in originals}) != len(originals):
        raise AssertionError('Duplicate original records')
    grouped = {r['packet_id']: [] for r in originals}
    for row in raw['packets']:
        grouped[row['original_packet_id']].append(row)
    for original in originals:
        copies = grouped[original['packet_id']]
        arrived = sorted((c for c in copies if c['on_time']),
                         key=lambda c: (c['total_delay_ms'], c['copy_index']))
        if len(copies) != original['generated_copies'] or len(copies) != report['copies_per_original']:
            raise AssertionError('Missing copies')
        for c in copies:
            if c['creation_time_ms'] != original['creation_time_ms'] or c['deadline_ms'] != original['deadline_ms']:
                raise AssertionError('Copy restarted deadline')
            expected = 'NOT_ARRIVED' if not c['on_time'] else ('ACCEPT' if c is arrived[0] else 'DROP_DUPLICATE')
            if c['destination_action'] != expected:
                raise AssertionError('Invalid destination elimination')
        if original['on_time'] != bool(arrived) or original['accepted_packets'] != int(bool(arrived)) or original['duplicate_packets'] != max(len(arrived)-1, 0):
            raise AssertionError('Original success or duplicate count inconsistent')
        first = arrived[0]['total_delay_ms'] if arrived else None
        if original['first_arrival_delay_ms'] != first:
            raise AssertionError('Wrong first arrival')
        for field in ('transmission_attempts', 'retry_attempts'):
            if original[field] != sum(c[field] for c in copies):
                raise AssertionError('Uncounted copy transmission cost')
        duration = sum(s['end_ms']-s['start_ms'] for c in copies for s in c['trace'])
        if abs(original['service_time_ms']-duration) > 1e-8:
            raise AssertionError('Uncounted copy service cost')
