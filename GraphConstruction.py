# importing necessary modules
import os
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.patches import Patch

os.makedirs("figures", exist_ok=True)
#load and filter dataset
df= pd.read_csv("Reviews.csv")
df=df[["UserId","ProductId","Score","Text"]].dropna()
df= df.head(900)

# building the bipartite graph
G= nx.Graph()

# add reviewer nodes so that we can tell them apart
reviewers= df["UserId"].unique()
products= df["ProductId"].unique()
G.add_nodes_from(reviewers, node_type="reviewer")
G.add_nodes_from(products, node_type="products")

#add weighted edge-weight here is the score awarded
edges=[
    (row["UserId"],row["ProductId"],row["Score"])
    for _,row in df.iterrows()
]
G.add_weighted_edges_from(edges)

# printing necessary stats of our graph
print(f"\nGraph built!")
print(f"  Nodes     : {G.number_of_nodes()}")
print(f"  Edges     : {G.number_of_edges()}")
print(f"  Avg degree: {sum(dict(G.degree()).values()) / G.number_of_nodes():.2f}")
print(f"  Density   : {nx.density(G):.6f}")

#Visualising andsaving as figure
color_map = [
    "steelblue" if G.nodes[n]["node_type"] == "reviewer" else "orange"
    for n in G.nodes()
]

plt.figure(figsize=(14, 10))
pos = nx.spring_layout(G, seed=42, k=0.3)
nx.draw(G, pos,
        node_color=color_map,
        node_size=30,
        edge_color="gray",
        alpha=0.7,
        width=0.4,
        with_labels=False)

# Legend
plt.legend(handles=[
    Patch(color="steelblue", label="Reviewer"),
    Patch(color="orange",    label="Product")
], fontsize=12)

plt.title("Bipartite Graph: Reviewers & Products", fontsize=16)
plt.tight_layout()
plt.savefig("figures/fig1_bipartite_graph.png", dpi=150)
plt.show()
print("\nFigure 1 saved to figures/fig1_bipartite_graph.png")
