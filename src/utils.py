import networkx as nx

class GPU:
    """Represents a GPU with its resources."""
    def __init__(self, id, vram_capacity=80, compute_power=1.0):
        self.id = id
        self.vram_capacity = vram_capacity
        self.compute_power = compute_power
        self.vram_used = 0
        self.experts_hosted = set()
        self.compute_utilization = 0.0

    def can_host(self, expert_size):
        return self.vram_used + expert_size <= self.vram_capacity

    def add_expert(self, expert):
        self.experts_hosted.add(expert.id)
        self.vram_used += expert.size

    def __repr__(self):
        return f"GPU({self.id})"

class Expert:
    """Represents a single expert in an MoE model."""
    def __init__(self, layer_id, expert_id_in_layer, size=4): # Size in GB
        self.layer_id = layer_id
        self.expert_id_in_layer = expert_id_in_layer
        self.id = f"L{layer_id}_E{expert_id_in_layer}"
        self.size = size

    def __repr__(self):
        return self.id

class MoEModel:
    """Represents a Mixture-of-Experts model."""
    def __init__(self, num_layers=4, experts_per_layer=64):
        self.num_layers = num_layers
        self.experts_per_layer = experts_per_layer
        self.experts = {
            l: [Expert(l, e) for e in range(experts_per_layer)]
            for l in range(num_layers)
        }

    def get_all_experts(self):
        return [expert for layer_experts in self.experts.values() for expert in layer_experts]