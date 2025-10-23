import pandas as pd
import numpy as np
from collections import defaultdict
from tqdm import tqdm

# Load enhanced edge list
edges = pd.read_csv("graph_edges_enhanced.csv")

# Step 1: Build Graph Data Structure
class Graph:
    def __init__(self, edges):
        self.edges = edges  # Edge list
        self.nodes = set(edges["source"]).union(set(edges["target"]))  # Set of nodes
        self.adj_list = defaultdict(dict)  # Adjacency list

        # Build adjacency list
        for _, row in edges.iterrows():
            u, v, w = row["source"], row["target"], row["weight"]
            self.adj_list[u][v] = w
            self.adj_list[v][u] = w  # Undirected graph

        # Compute total weight in graph
        self.total_weight = sum(edges["weight"])

    def modularity(self, communities):
        """Compute modularity score based on current community assignments."""
        m = self.total_weight
        Q = 0
        for comm in communities.values():
            if len(comm) == 1:
                continue
            sum_in = sum(self.adj_list[u].get(v, 0) for u in comm for v in comm)  # Internal edges
            sum_tot = sum(sum(self.adj_list[u].values()) for u in comm)  # Total weight in community
            Q += (sum_in / (2 * m)) - (sum_tot / (2 * m))**2
        return Q

# Step 2: Louvain Algorithm Implementation
class Louvain:
    def __init__(self, graph):
        self.graph = graph
        self.communities = {node: {node} for node in graph.nodes}  # Each node starts in its own community
        self.node_community = {node: node for node in graph.nodes}  # Node to community mapping

    def phase_1(self):
        """Modularity optimization by moving nodes to the best community."""
        improved = True
        while improved:
            improved = False
            for node in tqdm(self.graph.nodes, desc="Phase 1 - Moving Nodes"):
                best_community = self.node_community[node]
                best_modularity_gain = 0
                
                # Compute original modularity
                original_modularity = self.graph.modularity(self.communities)
                
                # Try moving to each neighbor's community
                for neighbor in self.graph.adj_list[node]:
                    new_community = self.node_community[neighbor]
                    if new_community == best_community:
                        continue
                    
                    # Temporarily move node
                    self.communities[best_community].remove(node)
                    self.communities[new_community].add(node)
                    self.node_community[node] = new_community
                    
                    # Compute new modularity
                    new_modularity = self.graph.modularity(self.communities)
                    modularity_gain = new_modularity - original_modularity
                    
                    # Keep move if it improves modularity
                    if modularity_gain > best_modularity_gain:
                        best_modularity_gain = modularity_gain
                        best_community = new_community
                    
                    # Revert move
                    self.communities[new_community].remove(node)
                    self.communities[best_community].add(node)
                    self.node_community[node] = best_community
                
                # Apply best move
                if best_community != self.node_community[node]:
                    self.communities[self.node_community[node]].remove(node)
                    self.communities[best_community].add(node)
                    self.node_community[node] = best_community
                    improved = True

    def phase_2(self):
        """Merge communities into super-nodes and create a new graph."""
        new_edges = defaultdict(float)
        new_nodes = set()
        community_map = {}

        for comm, nodes in self.communities.items():
            super_node = min(nodes)  # Assign a representative ID
            new_nodes.add(super_node)
            for node in nodes:
                community_map[node] = super_node
        
        for u, v, w in self.graph.edges.itertuples(index=False):
            new_u, new_v = community_map[u], community_map[v]
            if new_u != new_v:
                new_edges[(new_u, new_v)] += w

        new_edge_list = pd.DataFrame([(u, v, w) for (u, v), w in new_edges.items()], columns=["source", "target", "weight"])
        return Graph(new_edge_list)

    def run(self):
        """Full Louvain execution."""
        iteration = 1
        while True:
            print(f"Running Louvain Iteration {iteration}...")
            self.phase_1()
            new_graph = self.phase_2()

            # Stop if communities remain unchanged
            if len(new_graph.nodes) == len(self.communities):
                break

            self.graph = new_graph  # Update graph
            iteration += 1
        
        return self.communities

# Run Louvain Clustering
print("Starting Louvain Clustering...")
graph = Graph(edges)
louvain = Louvain(graph)
final_communities = louvain.run()

# Save Clustering Results
with open("louvain_clusters_optimized.txt", "w") as f:
    for comm, nodes in final_communities.items():
        f.write(f"Community {comm}: {list(nodes)}\n")

print("Louvain Clustering Completed Successfully!")
