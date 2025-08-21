import networkx as nx
import itertools

def create_fat_tree(k=4):
    """Creates a k-ary Fat-Tree topology."""
    if k % 2 != 0:
        raise ValueError("k must be an even number.")

    num_pods = k
    num_core_switches = (k // 2) ** 2
    num_agg_switches_per_pod = k // 2
    num_edge_switches_per_pod = k // 2
    num_hosts_per_edge_switch = k // 2

    G = nx.Graph()

    # Add core switches
    core_switches = [f"core_{i}" for i in range(num_core_switches)]
    G.add_nodes_from(core_switches, type='core_switch')

    for pod in range(num_pods):
        # Add aggregation switches
        agg_switches = [f"p{pod}_agg_{i}" for i in range(num_agg_switches_per_pod)]
        G.add_nodes_from(agg_switches, type='agg_switch')

        # Add edge switches
        edge_switches = [f"p{pod}_edge_{i}" for i in range(num_edge_switches_per_pod)]
        G.add_nodes_from(edge_switches, type='edge_switch')

        # Connect aggregation to edge switches in the same pod
        for agg_switch in agg_switches:
            for edge_switch in edge_switches:
                G.add_edge(agg_switch, edge_switch, bandwidth=100) # 100 Gbps

        # Connect edge switches to hosts (GPUs)
        for i, edge_switch in enumerate(edge_switches):
            hosts = [f"p{pod}_e{i}_gpu_{j}" for j in range(num_hosts_per_edge_switch)]
            G.add_nodes_from(hosts, type='gpu')
            for host in hosts:
                G.add_edge(edge_switch, host, bandwidth=100)

        # Connect core to aggregation switches
        for i, agg_switch in enumerate(agg_switches):
            for j in range(k // 2):
                core_switch_index = (i * (k // 2) + j) % num_core_switches
                G.add_edge(agg_switch, core_switches[core_switch_index], bandwidth=400) # 400 Gbps

    # Add latency to edges
    for u, v, d in G.edges(data=True):
        d['latency'] = 0.1 # Simplified latency in ms

    return G

def get_gpus_from_graph(G):
    return [node for node, attr in G.nodes(data=True) if attr['type'] == 'gpu']