import networkx as nx
from src.utils import MoEModel, GPU
from src.network import create_fat_tree, get_gpus_from_graph
from src.simulation import Simulation
from src.helios import initial_placement_helios, initial_placement_greedy, initial_placement_round_robin

def main():
    # 1. Setup Cluster
    print("Setting up cluster...")
    k = 8
    G = create_fat_tree(k)
    gpu_nodes = get_gpus_from_graph(G)
    gpus = [GPU(id=gpu_id) for gpu_id in gpu_nodes]
    
    # 2. Setup Model
    model = MoEModel(num_layers=4, experts_per_layer=64)

    # 3. Define Placement Strategies
    strategies = {
        "RoundRobin": {"name": "RoundRobin", "func": lambda m, g, G, eaf: initial_placement_round_robin(m, g)},
        "Greedy": {"name": "Greedy", "func": initial_placement_greedy},
        "Helios-Static": {"name": "Helios-Static", "func": initial_placement_helios},
        "Helios-Dynamic": {"name": "Helios-Dynamic", "func": initial_placement_helios}
    }

    # 4. Run Experiments
    
    # Experiment 1: Compare initial placement on a stationary workload
    print("\n--- Initial Placement Performance (Stationary Workload) on Fat-Tree ---")
    for name in ["RoundRobin", "Greedy", "Helios-Static"]:
        sim = Simulation(G, gpus, model, strategies[name], workload_type='stationary')
        sim.run()

    # Experiment 2: Impact of dynamic adaptation on a non-stationary workload
    print("\n--- Dynamic Adaptation Performance (Non-Stationary Workload) on Fat-Tree ---")
    for name in ["Helios-Static", "Helios-Dynamic"]:
        sim = Simulation(G, gpus, model, strategies[name], workload_type='non-stationary')
        sim.run()

if __name__ == "__main__":
    main()