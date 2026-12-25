"""Static diagnostic references, never provided to local routing policies."""
import networkx as nx


def diagnose_scenario(env, deadline_ms, packet_size_bits=12000):
    graph = nx.from_numpy_array(env._connectivity_mask, create_using=nx.DiGraph)
    for u, v in graph.edges:
        dist = env._get_distance(u, v)
        quality = env._estimate_link_quality_deterministic(u, v)
        graph[u][v]['nominal'] = quality.delay + env._transmission_delay_ms(quality, packet_size_bits)
        # Optimistic *static* edge cost: max bandwidth, min processing, no queues.
        max_bandwidth = max(10. * (1. - dist / env.comm_range), 1e-6)
        graph[u][v]['optimistic'] = dist / 300000. + 1. + packet_size_bits / (max_bandwidth * 1000.)
    reachable = nx.has_path(graph, env.source, env.destination)
    result = dict(initially_reachable=reachable, minimum_static_hops=None,
                  nominal_static_delay_ms=None, optimistic_static_delay_ms=None,
                  diagnostic_label='initially_unreachable', reference='full_topology_static_not_dynamic_oracle')
    if reachable:
        nominal = nx.shortest_path_length(graph, env.source, env.destination, weight='nominal')
        optimistic = nx.shortest_path_length(graph, env.source, env.destination, weight='optimistic')
        result.update(minimum_static_hops=nx.shortest_path_length(graph, env.source, env.destination),
                      nominal_static_delay_ms=float(nominal), optimistic_static_delay_ms=float(optimistic),
                      diagnostic_label=('static_optimistic_exceeds_budget' if optimistic > deadline_ms
                                        else 'static_nominal_exceeds_budget' if nominal > deadline_ms
                                        else 'static_nominal_within_budget'))
    return result
