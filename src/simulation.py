import simpy
import random
import numpy as np
import networkx as nx
from collections import defaultdict
from .utils import MoEModel, GPU
from .helios import RuntimeAdaptationEngine

class Cluster:
    """Manages the cluster state, including GPUs, network, and expert placements."""
    def __init__(self, G, gpus, model):
        self.G = G
        self.gpus = {gpu.id: gpu for gpu in gpus}
        self.model = model
        self.placement = {} # expert_id -> [gpu_id_1, gpu_id_2, ...]
        self.link_utilization = defaultdict(float)
        self.expert_activations = defaultdict(int)

    def apply_placement(self, initial_placement):
        for expert_id, gpu_id in initial_placement.items():
            self.placement[expert_id] = [gpu_id]
            self.gpus[gpu_id].add_expert(self.model.get_all_experts()[0]) # Simplified expert object

    def get_expert_location(self, expert_id):
        locations = self.placement[expert_id]
        # Simple load balancing: pick a random replica
        return random.choice(locations)

class Workload:
    """Generates token requests."""
    def __init__(self, model, stationary=True):
        self.model = model
        self.stationary = stationary
        # Create a skewed distribution of expert popularity
        self.expert_probs = self._generate_expert_probs()

    def _generate_expert_probs(self):
        all_experts = self.model.get_all_experts()
        probs = np.random.zipf(a=1.5, size=len(all_experts))
        probs /= np.sum(probs)
        return {expert.id: p for expert, p in zip(all_experts, probs)}

    def generate_request(self, current_time):
        if not self.stationary and current_time > 2000: # Shift workload
            if not hasattr(self, 'shifted'):
                self.expert_probs = self._generate_expert_probs()
                self.shifted = True

        # For each layer, select an expert based on probability
        experts_to_activate = []
        for l in range(self.model.num_layers):
            layer_experts = self.model.experts[l]
            layer_probs = [self.expert_probs[e.id] for e in layer_experts]
            layer_probs_sum = sum(layer_probs)
            normalized_probs = [p/layer_probs_sum for p in layer_probs]
            
            chosen_expert = random.choices(layer_experts, weights=normalized_probs, k=1)[0]
            experts_to_activate.append(chosen_expert)
        
        return experts_to_activate

class Simulation:
    def __init__(self, G, gpus, model, placement_strategy, workload_type='stationary'):
        self.env = simpy.Environment()
        self.cluster = Cluster(G, gpus, model)
        self.workload = Workload(model, stationary=(workload_type == 'stationary'))
        self.placement_strategy_name = placement_strategy['name']
        self.placement_strategy_func = placement_strategy['func']

        self.latencies = []
        self.tokens_processed = 0
        
        # Helios dynamic components
        self.is_dynamic = "Dynamic" in self.placement_strategy_name
        if self.is_dynamic:
            self.runtime_engine = RuntimeAdaptationEngine(self.cluster.G, list(self.cluster.gpus.values()), self.cluster.placement)

    def run(self, until=5000):
        initial_placement = self.placement_strategy_func(
            self.cluster.model, 
            list(self.cluster.gpus.values()),
            self.cluster.G,
            self.workload.expert_probs
        )
        self.cluster.apply_placement(initial_placement)

        self.env.process(self.request_generator())
        if self.is_dynamic:
            self.env.process(self.adaptation_loop())
        
        self.env.run(until=until)

        # Print results
        p99_latency = np.percentile(self.latencies, 99) if self.latencies else 0
        goodput = self.tokens_processed / until
        max_congestion = max(self.cluster.link_utilization.values()) if self.cluster.link_utilization else 0
        
        print(f"Strategy: {self.placement_strategy_name}, P99 Latency: {p99_latency:.1f} ms, "
              f"Goodput: {goodput * 100:.1f} tokens/sec, Max Link Congestion: {max_congestion*100:.1f}%")


    def request_generator(self):
        while True:
            yield self.env.timeout(random.expovariate(1.0)) # Arrival rate
            activated_experts = self.workload.generate_request(self.env.now)
            self.env.process(self.process_token(activated_experts))

    def process_token(self, experts):
        start_time = self.env.now
        
        # Simulate all-to-all communication for each layer
        max_layer_latency = 0
        for expert in experts:
            self.cluster.expert_activations[expert.id] += 1
            gpu_id = self.cluster.get_expert_location(expert.id)
            
            # Simplified latency model
            entry_point = list(self.cluster.G.nodes())[0] 
            path = nx.shortest_path(self.cluster.G, source=entry_point, target=gpu_id)
            latency = 0
            for i in range(len(path)-1):
                u, v = path[i], path[i+1]
                edge_data = self.cluster.G.get_edge_data(u,v)
                latency += edge_data['latency']
                # Update link utilization
                link = tuple(sorted((u, v)))
                self.cluster.link_utilization[link] += 0.01 # Simplified load
            
            # Add compute delay
            latency += 0.5 
            max_layer_latency = max(max_layer_latency, latency)

        yield self.env.timeout(max_layer_latency)
        
        end_time = self.env.now
        self.latencies.append(end_time - start_time)
        self.tokens_processed += 1
    
    def adaptation_loop(self):
        while True:
            yield self.env.timeout(100) # Check for hotspots every 100ms
            
            hotspots = self.runtime_engine.check_for_hotspots(
                self.cluster.expert_activations, self.cluster.link_utilization
            )
            
            if hotspots:
                expert_to_replicate_id = hotspots[0]
                expert_obj = next(e for e in self.cluster.model.get_all_experts() if e.id == expert_to_replicate_id)
                
                replica_gpu_id = self.runtime_engine.find_replica_location(expert_obj)
                
                if replica_gpu_id:
                    print(f"[{self.env.now:.1f}] Hotspot detected! Replicating {expert_to_replicate_id} to {replica_gpu_id}")
                    self.cluster.placement[expert_to_replicate_id].append(replica_gpu_id)
                    # Reset stats to see adaptation effect
                    self.cluster.expert_activations.clear()
                    self.cluster.link_utilization.clear()