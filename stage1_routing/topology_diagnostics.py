"""Static s-t redundancy diagnostics; never used as a routing observation."""
import itertools

import networkx as nx


def path_structure(graph, source, destination, extra_hops=2, candidate_cap=50):
    if source == destination or candidate_cap < 1 or extra_hops < 0:
        raise ValueError('Require distinct endpoints and positive candidate cap')
    if not nx.has_path(graph, source, destination):
        raise ValueError('Initial source-destination path required')
    hops = nx.shortest_path_length(graph, source, destination)
    mandatory_nodes = []
    for node in nx.articulation_points(graph):
        if node in (source, destination):
            continue
        reduced = graph.copy()
        reduced.remove_node(node)
        if not nx.has_path(reduced, source, destination):
            mandatory_nodes.append(int(node))
    mandatory_edges = []
    for u, v in nx.bridges(graph):
        reduced = graph.copy()
        reduced.remove_edge(u, v)
        if not nx.has_path(reduced, source, destination):
            mandatory_edges.append(sorted([int(u), int(v)]))
    # At most cap+1 paths: this is a bounded count, not exhaustive enumeration.
    candidates = []
    truncated = False
    for path in itertools.islice(nx.shortest_simple_paths(graph, source, destination), candidate_cap+1):
        if len(path)-1 > hops+extra_hops:
            break
        if len(candidates) == candidate_cap:
            truncated = True
            break
        candidates.append([int(n) for n in path])
    return dict(shortest_hops=int(hops), source_degree=int(graph.degree(source)),
                destination_degree=int(graph.degree(destination)),
                node_disjoint_paths=len(list(nx.node_disjoint_paths(graph, source, destination))),
                edge_disjoint_paths=len(list(nx.edge_disjoint_paths(graph, source, destination))),
                mandatory_relay_nodes=sorted(mandatory_nodes), mandatory_edges=sorted(mandatory_edges),
                candidate_extra_hops=extra_hops, candidate_cap=candidate_cap,
                bounded_candidate_count=len(candidates), candidate_count_truncated=truncated,
                candidate_paths=candidates)
