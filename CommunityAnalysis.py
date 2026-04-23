# importing necessary modules
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import os

os.makedirs("figures", exist_ok=True)
# building graph
df= pd.read_csv('Reviews.csv')
df= df[["UserId","ProductId","Score","Text"]].dropna()
df=df.head(900)

G = nx.Graph()
reviewers = df["UserId"].unique()
products  = df["ProductId"].unique()
G.add_nodes_from(reviewers, node_type="reviewer")
G.add_nodes_from(products,  node_type="product")
edges = [(row["UserId"], row["ProductId"], row["Score"]) for _, row in df.iterrows()]
G.add_weighted_edges_from(edges)

print("Graph rebuilt successfully.")
print(f"Nodes: {G.number_of_nodes()} | Edges: {G.number_of_edges()}\n")

# DEGREE CENTRALITY
degree_centrality= nx.degree_centrality(G)
top10_degree= sorted(degree_centrality.items(), key=lambda x: x[1], reverse=True)[:10]

print("── Top 10 by Degree Centrality (most connections) ──")
for node, score in top10_degree:
    node_type = G.nodes[node]["node_type"]
    print(f"  {node_type:>8} | {node[:30]:30} | score: {score:.4f}")


# PAGE RANK
pagerank= nx.pagerank(G,weight="weight")
top10_pagerank= sorted(pagerank.items(), key=lambda x: x[1], reverse=True)[:10]

print("\n── Top 10 by PageRank (most influential) ──")
for node, score in top10_pagerank:
    node_type = G.nodes[node]["node_type"]
    print(f"  {node_type:>8} | {node[:30]:30} | score: {score:.4f}")


# BETWEENESS CENTRALITY
print("\n── Computing Betweeness Centrality")
betweenness = nx.betweenness_centrality(G, normalized=True, weight="weight")

top10_between = sorted(betweenness.items(), key=lambda x: x[1], reverse=True)[:10]

print("\n── Top 10 by Betweenness Centrality (bridges between communities) ──")
for node, score in top10_between:
    node_type = G.nodes[node]["node_type"]
    print(f"  {node_type:>8} | {node[:30]:30} | score: {score:.4f}")


#DEGREE DISTRIBUTION
degrees = [d for _, d in G.degree()]

plt.figure(figsize=(10, 6))
plt.hist(degrees, bins=30, color="steelblue", edgecolor="white")
plt.xlabel("Degree (number of connections)", fontsize=13)
plt.ylabel("Number of nodes", fontsize=13)
plt.title("Degree Distribution of Review Network", fontsize=15)
plt.yscale("log")  # log scale reveals power-law shape
plt.tight_layout()
plt.savefig("figures/fig2_degree_distribution.png", dpi=150)
plt.show()
print("\nFigure 2 saved.")

# COMMUNITY DETECTION
try:
    import community as community_louvain
except ImportError:
    print("\nInstalling python-louvain...")
    os.system("pip install python-louvain")
    import community as community_louvain

partition= community_louvain.best_partition(G)
num_communities=len(set(partition.values()))

print(f"\nCommunities detected: {num_communities}")

# Assign community as node attribute
nx.set_node_attributes(G, partition, "community")

# Draw with community colours
pos = nx.spring_layout(G, seed=42, k=0.3)
cmap = cm.get_cmap("tab20", num_communities)
node_colors = [cmap(partition[n]) for n in G.nodes()]

plt.figure(figsize=(14, 10))
nx.draw(G, pos,
        node_color=node_colors,
        node_size=30,
        edge_color="gray",
        alpha=0.8,
        width=0.4,
        with_labels=False)
plt.title(f"Community Detection (Louvain) — {num_communities} communities", fontsize=15)
plt.tight_layout()
plt.savefig("figures/fig3_communities.png", dpi=150)
plt.show()
print("Figure 3 saved.")

# SHORTEST PATHS + SMALL WORLD 
# Work on the largest connected component only
largest_cc = max(nx.connected_components(G), key=len)
G_sub = G.subgraph(largest_cc).copy()

avg_shortest_path = nx.average_shortest_path_length(G_sub)
diameter = nx.diameter(G_sub)

print(f"\n── Small World Analysis (largest connected component) ──")
print(f"  Nodes in component : {G_sub.number_of_nodes()}")
print(f"  Avg shortest path  : {avg_shortest_path:.4f}")
print(f"  Diameter           : {diameter}")
print(f"  → A low avg path length on a large graph = small-world behaviour")

# CLUSTERING COEFFICIENT 
avg_clustering = nx.average_clustering(G)
print(f"\n── Clustering Coefficient ──")
print(f"  Average clustering coefficient: {avg_clustering:.4f}")