import pandas as pd
import networkx as nx
import numpy as np
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import normalize

# Load preprocessed data
df = pd.read_csv("preprocessed_immune_data.csv")

# Extract k-mer features
kmer_features = df.iloc[:, 6:].values  # Assuming k-mer features start at column 6

# Normalize k-mer feature vectors for better similarity computation
kmer_features = normalize(kmer_features, norm='l1')

# Create Graph
G = nx.Graph()

# Add Nodes (Each row is a node, indexed by row index)
for i, row in df.iterrows():
    G.add_node(i,  # Use row index as node ID instead of ep_name
               ep_name=row['ep_name'],  # Store ep_name as an attribute
               immunogenicity=row['immunogenicity'], 
               clearance=row['clearance'], 
               mutations=row['mutations'])

# Compute Jaccard Similarity for k-mer embeddings
jaccard_sim = 1 - pairwise_distances(kmer_features, metric='jaccard')

# Compute Cosine Similarity for Immunogenicity & Clearance
immune_clearance_features = df[['immunogenicity', 'clearance']].values
cosine_sim = 1 - pairwise_distances(immune_clearance_features, metric='cosine')

# Create Edges Based on Similarities
threshold = 0.1  # Lower threshold to allow more edges
for i in range(len(df)):
    for j in range(i + 1, len(df)):  # Avoid self-loops and redundant comparisons
        weight = (jaccard_sim[i, j] + cosine_sim[i, j]) / 2  # Combined similarity
        if weight > threshold:
            G.add_edge(i, j, weight=weight)

# Export Edge List for GNN
edge_list = nx.to_pandas_edgelist(G)
edge_list.to_csv("graph_edges.csv", index=False)

# Export Adjacency Matrix for Clustering
adj_matrix = nx.to_numpy_array(G)
pd.DataFrame(adj_matrix).to_csv("graph_adj_matrix.csv", index=False)

print(f"Graph constructed with {len(G.nodes())} nodes and {len(G.edges())} edges.")