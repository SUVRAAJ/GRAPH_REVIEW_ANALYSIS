# importing necessary modules
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import os
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# MAKE GRAPH 
df = pd.read_csv("Reviews.csv")
df = df[["UserId", "ProductId", "Score", "Text"]].dropna()
df = df.head(900)

G = nx.Graph()
reviewers = df["UserId"].unique()
products  = df["ProductId"].unique()
G.add_nodes_from(reviewers, node_type="reviewer")
G.add_nodes_from(products,  node_type="product")
edges = [(row["UserId"], row["ProductId"], row["Score"]) for _, row in df.iterrows()]
G.add_weighted_edges_from(edges)

print("Graph built successfully.\n")

# SENTIMENT ANALYSIS ON EDGES
print("── Running VADER sentiment analysis on review texts ──")
analyzer = SentimentIntensityAnalyzer()

# Store sentiment scores per edge
sentiment_map = {}
for _, row in df.iterrows():
    score = analyzer.polarity_scores(str(row["Text"]))["compound"]
    sentiment_map[(row["UserId"], row["ProductId"])] = score

# Add sentiment as edge attribute
for (u, p), sentiment in sentiment_map.items():
    if G.has_edge(u, p):
        G[u][p]["sentiment"] = sentiment

print(f"Sentiment scores added to {len(sentiment_map)} edges.\n")

# VISUALISE SENTIMENT GRAPH 
print("── Drawing sentiment-coloured graph ──")

pos = nx.spring_layout(G, seed=42, k=0.3)

# Separate edges into positive and negative
positive_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("sentiment", 0) >= 0]
negative_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("sentiment", 0) < 0]

node_colors = [
    "steelblue" if G.nodes[n]["node_type"] == "reviewer" else "orange"
    for n in G.nodes()
]

plt.figure(figsize=(14, 10))
nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=30, alpha=0.8)
nx.draw_networkx_edges(G, pos, edgelist=positive_edges, edge_color="green", alpha=0.5, width=0.6)
nx.draw_networkx_edges(G, pos, edgelist=negative_edges, edge_color="red",   alpha=0.5, width=0.6)

from matplotlib.patches import Patch
plt.legend(handles=[
    Patch(color="steelblue", label="Reviewer"),
    Patch(color="orange",    label="Product"),
    Patch(color="green",     label="Positive review"),
    Patch(color="red",       label="Negative review"),
], fontsize=11)

plt.title("Review Network with Sentiment-Coloured Edges", fontsize=15)
plt.tight_layout()
plt.savefig("figures/fig4_sentiment_graph.png", dpi=150)
plt.show()
print("Figure 4 saved.\n")

# SENTIMENT vs CENTRALITY ANALYSIS 
print("── Sentiment vs Centrality ──")

degree_centrality = nx.degree_centrality(G)

# For each reviewer, get their average sentiment and degree centrality
reviewer_stats = []
for node in G.nodes():
    if G.nodes[node]["node_type"] != "reviewer":
        continue

    # Get all sentiments for edges from this reviewer
    sentiments = [
        G[node][nbr].get("sentiment", 0)
        for nbr in G.neighbors(node)
    ]
    if not sentiments:
        continue

    reviewer_stats.append({
        "reviewer": node,
        "avg_sentiment": sum(sentiments) / len(sentiments),
        "degree_centrality": degree_centrality[node],
        "num_reviews": len(sentiments)
    })

stats_df = pd.DataFrame(reviewer_stats)

# Plot sentiment vs centrality (Figure 5 — centrality bar chart of top 10)
top10 = stats_df.sort_values("degree_centrality", ascending=False).head(10)

plt.figure(figsize=(12, 6))
bars = plt.bar(range(len(top10)), top10["degree_centrality"], color="steelblue")

# Colour bars by sentiment
for i, (_, row) in enumerate(top10.iterrows()):
    bars[i].set_color("green" if row["avg_sentiment"] >= 0 else "red")

plt.xticks(range(len(top10)), [r[:15] for r in top10["reviewer"]], rotation=45, ha="right")
plt.ylabel("Degree Centrality", fontsize=12)
plt.title("Top 10 Reviewers by Degree Centrality (coloured by sentiment)", fontsize=13)
plt.tight_layout()
plt.savefig("figures/fig5_centrality_bar.png", dpi=150)
plt.show()
print("Figure 5 saved.\n")

# SUSPICIOUS REVIEWER DETECTION 
print("── Fake Reviewer Detection ──")

# A suspicious reviewer has:
#   - High degree (reviews many products)
#   - All or mostly 5-star ratings
#   - All positive sentiment

suspicious = []
for node in G.nodes():
    if G.nodes[node]["node_type"] != "reviewer":
        continue

    neighbors = list(G.neighbors(node))
    if len(neighbors) < 2:   # need at least 2 reviews to flag
        continue

    scores     = [G[node][nbr].get("weight", 0)    for nbr in neighbors]
    sentiments = [G[node][nbr].get("sentiment", 0)  for nbr in neighbors]

    avg_score     = sum(scores) / len(scores)
    avg_sentiment = sum(sentiments) / len(sentiments)
    all_five_star = all(s == 5 for s in scores)
    all_positive  = all(s > 0  for s in sentiments)

    if all_five_star and all_positive and len(neighbors) >= 2:
        suspicious.append({
            "reviewer":       node,
            "num_reviews":    len(neighbors),
            "avg_star_rating": avg_score,
            "avg_sentiment":  round(avg_sentiment, 4),
            "flag":           "⚠️ SUSPICIOUS"
        })

suspicious_df = pd.DataFrame(suspicious).sort_values("num_reviews", ascending=False)

print(f"\nSuspicious reviewers flagged: {len(suspicious_df)}")
print(suspicious_df.to_string(index=False))

# Save to CSV for your report
suspicious_df.to_csv("suspicious_reviewers.csv", index=False)
print("\nSuspicious reviewers saved to suspicious_reviewers.csv")

# CLUSTERING COEFFICIENT vs RANDOM GRAPH BASELINE 
print("\n── Clustering Coefficient vs Random Graph ──")

real_cc = nx.average_clustering(G)

# Generate a random graph with same number of nodes and edges
random_G  = nx.gnm_random_graph(G.number_of_nodes(), G.number_of_edges(), seed=42)
random_cc = nx.average_clustering(random_G)

print(f"  Real network clustering coefficient : {real_cc:.4f}")
print(f"  Random graph clustering coefficient : {random_cc:.4f}")
print(f"  → Our network is {'more' if real_cc > random_cc else 'equally/less'} clustered than random")


