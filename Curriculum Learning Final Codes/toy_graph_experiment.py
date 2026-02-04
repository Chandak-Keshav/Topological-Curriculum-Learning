import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_networkx
import os
from tqdm import tqdm

# Import the topological feature functions from the main script
from graph_viz_topo import (
    graph_topology_features, 
    compute_difficulty, 
    visualize_graph_difficulty, 
    visualize_curriculum_progression,
    seed_everything
)

def create_toy_graphs():
    """
    Create 30 toy graphs with varying topological properties:
    1-20: Original graphs
    21-30: Additional diverse graphs
    """
    graphs = []
    
    # Original 20 graphs
    # 1. Small tree (4 nodes)
    g1 = nx.path_graph(4)  # Linear path: 0-1-2-3
    graphs.append(("Small Tree", g1))
    
    # 2. Small cycle (4 nodes)
    g2 = nx.cycle_graph(4)  # Cycle: 0-1-2-3-0
    graphs.append(("Small Cycle", g2))
    
    # 3. Complete graph K4 (4 nodes, all connected)
    g3 = nx.complete_graph(4)
    graphs.append(("Complete K4", g3))
    
    # 4. Disconnected components (two separate edges)
    g4 = nx.Graph()
    g4.add_edges_from([(0,1), (2,3)])  # Two disconnected edges
    graphs.append(("Disconnected Edges", g4))
    
    # 5. Large tree (8 nodes)
    g5 = nx.balanced_tree(2, 2)  # Binary tree with height 2
    graphs.append(("Large Tree", g5))
    
    # 6. Figure-8 (two cycles sharing a vertex)
    g6 = nx.Graph()
    g6.add_edges_from([(0,1), (1,2), (2,0), (1,3), (3,4), (4,1)])  # Two triangles sharing vertex 1
    graphs.append(("Figure-8", g6))
    
    # 7. Random graph with cycles (6 nodes)
    g7 = nx.erdos_renyi_graph(6, 0.6, seed=42)  # Random graph with 60% edge probability
    graphs.append(("Random with Cycles", g7))
    
    # 8. Star graph (5 nodes: center + 4 leaves)
    g8 = nx.star_graph(4)  # Center connected to 4 leaves
    graphs.append(("Star Graph", g8))
    
    # 9. Grid graph (2x3 grid = 6 nodes)
    g9 = nx.grid_2d_graph(2, 3)
    graphs.append(("Grid 2x3", g9))
    
    # 10. Random disconnected graph (8 nodes, two components)
    g10 = nx.Graph()
    # Component 1: triangle
    g10.add_edges_from([(0,1), (1,2), (2,0)])
    # Component 2: path of 5 nodes
    g10.add_edges_from([(3,4), (4,5), (5,6), (6,7)])
    graphs.append(("Random Disconnected", g10))
    
    # Additional 10 graphs
    # 11. Empty graph (isolated nodes)
    g11 = nx.empty_graph(5)  # 5 isolated nodes
    graphs.append(("Empty Graph", g11))
    
    # 12. Single edge
    g12 = nx.Graph()
    g12.add_edge(0, 1)
    graphs.append(("Single Edge", g12))
    
    # 13. Triangle (3-cycle)
    g13 = nx.cycle_graph(3)
    graphs.append(("Triangle", g13))
    
    # 14. Square with diagonal (chordal cycle)
    g14 = nx.Graph()
    g14.add_edges_from([(0,1), (1,2), (2,3), (3,0), (0,2)])  # Square with one diagonal
    graphs.append(("Square with Diagonal", g14))
    
    # 15. Petersen graph (complex, many cycles)
    g15 = nx.petersen_graph()
    graphs.append(("Petersen Graph", g15))
    
    # 16. Wheel graph (hub with cycle)
    g16 = nx.wheel_graph(6)  # Center + 5-cycle
    graphs.append(("Wheel Graph", g16))
    
    # 17. Complete bipartite K_{3,3}
    g17 = nx.complete_bipartite_graph(3, 3)
    graphs.append(("Complete Bipartite K33", g17))
    
    # 18. Barbell graph (two cliques connected by path)
    g18 = nx.barbell_graph(3, 2)  # Two K3 cliques connected by P2
    graphs.append(("Barbell Graph", g18))
    
    # 19. Ladder graph (two parallel paths connected)
    g19 = nx.ladder_graph(4)  # 4 rungs
    graphs.append(("Ladder Graph", g19))
    
    # 20. Random regular graph
    g20 = nx.random_regular_graph(3, 8, seed=42)  # 3-regular on 8 nodes
    graphs.append(("Random Regular 3-8", g20))
    
    # Even more diverse graphs (21-30)
    # 21. Complete graph K5
    g21 = nx.complete_graph(5)
    graphs.append(("Complete K5", g21))
    
    # 22. Hypercube graph (4-dimensional)
    g22 = nx.hypercube_graph(4)  # 16 nodes
    graphs.append(("Hypercube 4D", g22))
    
    # 23. Circulant graph (cycle with chords)
    g23 = nx.circulant_graph(8, [1, 2, 4])  # C8 with chords at distance 2 and 4
    graphs.append(("Circulant C8", g23))
    
    # 24. Heawood graph (cage graph)
    g24 = nx.Graph()  # Placeholder - Heawood graph is complex, use a simpler one
    # Create a simple cage-like graph
    g24.add_edges_from([(0,1), (0,5), (1,2), (1,6), (2,3), (2,7), (3,4), (3,8), (4,5), (4,9), (5,10), (6,10), (6,11), (7,11), (7,12), (8,12), (8,13), (9,13), (9,14), (10,14), (11,14), (12,14), (13,14)])
    graphs.append(("Cage Graph", g24))
    
    # 25. Torus grid (3x3)
    g25 = nx.grid_2d_graph(3, 3, periodic=True)
    graphs.append(("Torus 3x3", g25))
    
    # 26. Butterfly graph
    g26 = nx.Graph()
    # Simple butterfly-like structure
    g26.add_edges_from([(0,1), (0,2), (1,3), (1,4), (2,5), (2,6), (3,7), (4,7), (5,7), (6,7)])
    graphs.append(("Butterfly", g26))
    
    # 27. Diamond graph (two triangles sharing edge)
    g27 = nx.Graph()
    g27.add_edges_from([(0,1), (1,2), (2,0), (1,3), (3,4), (4,1)])  # Two triangles sharing edge 1-3
    graphs.append(("Diamond", g27))
    
    # 28. Gear graph (wheel with teeth)
    g28 = nx.Graph()
    # Outer cycle
    for i in range(8):
        g28.add_edge(i, (i+1)%8)
    # Spokes
    center = 8
    for i in range(8):
        g28.add_edge(center, i)
    graphs.append(("Gear", g28))
    
    # 29. Complete graph K6
    g29 = nx.complete_graph(6)
    graphs.append(("Complete K6", g29))
    
    # 30. Random geometric graph
    g30 = nx.random_geometric_graph(10, 0.3, seed=42)
    graphs.append(("Random Geometric", g30))
    
    return graphs

def convert_to_pyg_data(graphs):
    """
    Convert NetworkX graphs to PyTorch Geometric Data objects.
    Add basic node features (degree-based).
    """
    dataset = []
    
    for name, g in graphs:
        # Get nodes and create mapping to integers
        nodes = list(g.nodes())
        node_map = {node: i for i, node in enumerate(nodes)}
        
        # Convert to PyTorch Geometric format
        # Add node features: degree, normalized degree
        degrees = np.array([d for _, d in g.degree()], dtype=float)
        max_deg = max(1.0, degrees.max())
        deg_norm = degrees / max_deg
        
        # Stack features
        x = torch.tensor(np.vstack([degrees, deg_norm]).T, dtype=torch.float)
        
        # Get edge list and remap to integers
        edge_list = [(node_map[u], node_map[v]) for u, v in g.edges()]
        if edge_list:
            edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
        
        # Dummy label (not used for difficulty)
        y = torch.tensor([0], dtype=torch.long)
        
        data = Data(x=x, edge_index=edge_index, y=y)
        data.graph_name = name  # Store name for reference
        dataset.append(data)
    
    return dataset

def main():
    """Main experiment with toy dataset."""
    print("Creating toy dataset with 30 graphs...")
    graphs = create_toy_graphs()
    
    # Print graph properties
    print("\nGraph Properties:")
    print("-" * 60)
    for i, (name, g) in enumerate(graphs, 1):
        n_nodes = g.number_of_nodes()
        n_edges = g.number_of_edges()
        n_components = nx.number_connected_components(g)
        has_cycles = len(list(nx.cycle_basis(g))) > 0 if n_components == 1 else "N/A (disconnected)"
        print(f"{i:2d}. {name:<25} | Nodes: {n_nodes:2d} | Edges: {n_edges:2d} | Components: {n_components} | Cycles: {has_cycles}")
    
    # Convert to PyTorch Geometric
    dataset = convert_to_pyg_data(graphs)
    
    print(f"\nConverted to {len(dataset)} PyTorch Geometric Data objects.")
    
    # Compute difficulties
    print("\nComputing topological difficulties...")
    difficulties, features_df, features_list = compute_difficulty(
        dataset, 
        diffusion_time=2, 
        ripser_thresh=None, 
        normalization='minmax'
    )
    
    # Print difficulties
    print("\nComputed Difficulties:")
    print("-" * 60)
    for i, (name, _) in enumerate(graphs):
        diff = difficulties[i]
        print(".4f")
    
    # Create visualization directory
    viz_dir = 'toy_graph_visualizations'
    os.makedirs(viz_dir, exist_ok=True)
    
    # Visualize some examples (at percentiles like in main script)
    print(f"\nGenerating individual graph visualizations at percentiles...")
    graph_viz_folder = os.path.join(viz_dir, 'graph_visualizations_with_features')
    os.makedirs(graph_viz_folder, exist_ok=True)
    difficulty_order = np.argsort(difficulties)
    percentiles = [10, 30, 50, 70, 90]
    for p in percentiles:
        try:
            idx = difficulty_order[int(p / 100 * len(difficulty_order))]
            g_nx = to_networkx(dataset[idx], to_undirected=True)
            save_path = os.path.join(graph_viz_folder, f'graph_{idx+1:02d}_percentile_{p}.png')
            visualize_graph_difficulty(g_nx, difficulties[idx], features_df, idx, save_path=save_path)
        except Exception as e:
            print(f"    Warning: Failed to visualize graph at percentile {p}: {str(e)[:60]}")
            continue  # Skip this visualization instead of failing completely
    
    print(f"    [OK] Graph visualizations with features saved to: {graph_viz_folder}")
    
    # Visualize curriculum progression with enhanced analytics
    print("\nGenerating curriculum progression visualizations...")
    visualize_curriculum_progression(
        dataset, 
        difficulties,
        features_df=features_df,
        save_dir=os.path.join(viz_dir, 'curriculum_progression')
    )
    
    # Save difficulty rankings
    difficulty_ranking = pd.DataFrame({
        'graph_id': range(len(graphs)),
        'graph_name': [name for name, _ in graphs],
        'difficulty': difficulties,
        'n_nodes': [g.number_of_nodes() for _, g in graphs],
        'n_edges': [g.number_of_edges() for _, g in graphs],
        'n_components': [nx.number_connected_components(g) for _, g in graphs]
    }).sort_values('difficulty', ascending=False)
    
    ranking_csv = os.path.join(viz_dir, 'difficulty_ranking.csv')
    difficulty_ranking.to_csv(ranking_csv, index=False)
    print(f"    [OK] Saved difficulty ranking to: {ranking_csv}")
    
    # Save all topological features
    features_csv = os.path.join(viz_dir, 'all_topological_features.csv')
    features_df.to_csv(features_csv, index=False)
    print(f"    [OK] Saved all topological features to: {features_csv}")
    
    # Print summary
    print("\n" + "="*70)
    print("TOY GRAPH EXPERIMENT SUMMARY")
    print("="*70)
    print(f"Total graphs: {len(graphs)}")
    print(".4f")
    print(".4f")
    print(".4f")
    print(f"Results saved to: {viz_dir}")
    print("="*70)
    
    # Show top 5 easiest and hardest
    print("\nTop 5 Easiest Graphs:")
    for _, row in difficulty_ranking.tail(5).iloc[::-1].iterrows():
        print(".4f")
    
    print("\nTop 5 Hardest Graphs:")
    for _, row in difficulty_ranking.head(5).iterrows():
        print(".4f")

if __name__ == '__main__':
    seed_everything(42)
    main()