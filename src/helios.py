import pulp
import networkx as nx
from .utils import GPU, Expert

def get_network_cost(G, u, v):
    """Calculates the effective latency between two nodes."""
    path = nx.shortest_path(G, source=u, target=v)
    total_latency = 0
    for i in range(len(path) - 1):
        edge_data = G.get_edge_data(path[i], path[i+1])
        base_latency = edge_data.get('latency', 0.1)
        bandwidth = edge_data.get('bandwidth', 100)
        # Equation from paper: latency = base_latency + alpha / bandwidth
        # We'll use a simplified version where higher bandwidth has lower "cost"
        total_latency += base_latency + 10 / bandwidth
    return total_latency

def initial_placement_helios(model, gpus, G, expert_activation_freq):
    """
    Computes the initial placement of experts on GPUs using an ILP.
    """
    print("Starting Helios Initial Placement (ILP)...")
    prob = pulp.LpProblem("MoE_Expert_Placement", pulp.LpMinimize)

    experts = model.get_all_experts()
    gpu_ids = [gpu.id for gpu in gpus]
    expert_ids = [expert.id for expert in experts]
    
    # Decision variables
    x = pulp.LpVariable.dicts("placement", (expert_ids, gpu_ids), cat='Binary')

    # Pre-compute costs
    costs = {}
    for expert in experts:
        for gpu in gpus:
            # Assuming dispatcher and collector are on a fixed gateway or all-to-all
            # For simplicity, we model cost from a hypothetical 'entry_point'
            entry_point = list(G.nodes())[0] 
            cost = get_network_cost(G, entry_point, gpu.id)
            costs[(expert.id, gpu.id)] = cost * expert_activation_freq.get(expert.id, 0)

    # Objective function
    prob += pulp.lpSum(costs[(e_id, g_id)] * x[e_id][g_id] for e_id in expert_ids for g_id in gpu_ids)

    # Constraints
    # 1. Unique Placement Constraint
    for e_id in expert_ids:
        prob += pulp.lpSum(x[e_id][g_id] for g_id in gpu_ids) == 1

    # 2. VRAM Capacity Constraint
    expert_dict = {e.id: e for e in experts}
    gpu_dict = {g.id: g for g in gpus}
    for g_id in gpu_ids:
        prob += pulp.lpSum(expert_dict[e_id].size * x[e_id][g_id] for e_id in expert_ids) <= gpu_dict[g_id].vram_capacity

    # 3. Layer Diversity Constraint
    Clayer = 8 # Max experts from one layer on one GPU
    for l in range(model.num_layers):
        for g_id in gpu_ids:
            layer_experts_ids = [e.id for e in model.experts[l]]
            prob += pulp.lpSum(x[e_id][g_id] for e_id in layer_experts_ids) <= Clayer
            
    prob.solve(pulp.PULP_CBC_CMD(msg=0))

    placement = {}
    if pulp.LpStatus[prob.status] == 'Optimal':
        print("Optimal solution found.")
        for e_id in expert_ids:
            for g_id in gpu_ids:
                if pulp.value(x[e_id][g_id]) == 1:
                    placement[e_id] = g_id
    else:
        print("Could not find optimal solution. Falling back to greedy.")
        return initial_placement_greedy(model, gpus, G, expert_activation_freq)

    return placement

def initial_placement_greedy(model, gpus, G, expert_activation_freq):
    print("Starting Greedy Initial Placement...")
    placement = {}
    sorted_experts = sorted(model.get_all_experts(), key=lambda e: expert_activation_freq.get(e.id, 0), reverse=True)
    
    gpu_loads = {g.id: 0 for g in gpus}

    for expert in sorted_experts:
        # Find GPU with least load that can host the expert
        best_gpu = None
        min_load = float('inf')
        
        sorted_gpus = sorted(gpus, key=lambda g: gpu_loads[g.id])

        for gpu in sorted_gpus:
            if gpu.can_host(expert.size) and gpu_loads[gpu.id] < min_load:
                best_gpu = gpu
                min_load = gpu_loads[gpu.id]
        
        if best_gpu:
            placement[expert.id] = best_gpu.id
            gpu_loads[best_gpu.id] += expert_activation_freq.get(expert.id, 0)
            best_gpu.add_expert(expert) # Simplified for capacity check in this func

    return placement

def initial_placement_round_robin(model, gpus):
    print("Starting Round Robin Initial Placement...")
    placement = {}
    experts = model.get_all_experts()
    gpu_cycler = itertools.cycle(gpus)
    for expert in experts:
        placed = False
        # Cycle through GPUs until one with enough VRAM is found
        for _ in range(len(gpus)):
            gpu = next(gpu_cycler)
            if gpu.can_host(expert.size):
                placement[expert.id] = gpu.id
                gpu.add_expert(expert)
                placed = True
                break
        if not placed:
            raise Exception(f"Could not place expert {expert.id}, not enough VRAM in any single GPU.")
    return placement


class RuntimeAdaptationEngine:
    def __init__(self, G, gpus, placement, thot=0.1, tcongestion=0.5):
        self.G = G
        self.gpus = {gpu.id: gpu for gpu in gpus}
        self.placement = placement
        self.thot = thot
        self.tcongestion = tcongestion

    def check_for_hotspots(self, expert_activations, link_utilization):
        hotspots = []
        total_activations = sum(expert_activations.values())
        if total_activations == 0:
            return []

        for expert_id, count in expert_activations.items():
            activation_freq = count / total_activations
            
            if activation_freq > self.thot:
                # Simplified congestion check
                # A real implementation would check the path
                current_gpu_id = self.placement[expert_id][0] # Assuming list of placements
                # Check links connected to the switch of the GPU
                # This is a simplification
                if self._is_path_congested(current_gpu_id, link_utilization):
                    hotspots.append(expert_id)
        return hotspots

    def _is_path_congested(self, gpu_id, link_utilization):
        # Simplified: Check congestion on the link from the GPU to its edge switch
        try:
            edge_switch = next(self.G.neighbors(gpu_id))
            link = tuple(sorted((gpu_id, edge_switch)))
            if link_utilization.get(link, 0) > self.tcongestion:
                return True
        except StopIteration:
            pass
        return False

    def find_replica_location(self, expert_to_replicate):
        """Implements Algorithm 1: Greedy Replica Placement"""
        candidate_gpus = []
        for gpu in self.gpus.values():
            # Check if GPU already hosts this expert and has resources
            if expert_to_replicate.id not in [p.split('_replica_')[0] for p in gpu.experts_hosted] \
               and gpu.can_host(expert_to_replicate.size) \
               and gpu.compute_utilization < 0.8: # t_compute
                candidate_gpus.append(gpu)
        
        if not candidate_gpus:
            return None

        # Find candidate that minimizes communication cost
        entry_point = list(self.G.nodes())[0] 
        best_gpu = min(candidate_gpus, key=lambda g: get_network_cost(self.G, entry_point, g.id))
        
        return best_gpu.id